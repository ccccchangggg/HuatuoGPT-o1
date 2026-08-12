"""GRPO + LoRA on Qwen3, rewarded by the medical verifier.

Unlike RL_stage2.py (PPO, HuatuoGPT-o1 format), this trains straight off the
instruct model and keeps Qwen3's native <think> reasoning: the final answer is
taken from whatever follows </think>, not from a '## Final Response' header.
That header never appears in an un-SFT'd Qwen3, so reusing the original gate
would score every sample 0 and silently kill the gradient.
"""
import argparse
import json
import os
import random
import re

import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

VERIFIER_PROMPT = """<Model Response>
{}
</Model Response>

<Reference Answer>
{}
</Reference Answer>

Your task is to evaluate the model response by comparing it to the reference answer. If the model response is correct and aligns with the reference answer, output "True" . If it is incorrect or fails to select the correct option (if options are provided), output "False" . {}"""


def patch_pynccl_device_index():
    """vLLM binds its NCCL communicator to the device object it is handed and
    later asserts tensor.device equals it. TRL passes accelerator.device, which
    is an index-less 'cuda' in a single-process run, so the assert fails against
    the 'cuda:0' tensor vLLM allocates itself.
    """
    from vllm.distributed.device_communicators import pynccl

    original = pynccl.PyNcclCommunicator.__init__

    def with_device_index(self, group, device, *args, **kwargs):
        if isinstance(device, torch.device) and device.type == 'cuda' and device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        return original(self, group, device, *args, **kwargs)

    pynccl.PyNcclCommunicator.__init__ = with_device_index


def extract_final_answer(text):
    """Qwen3 native format: everything after the closing think tag."""
    if '</think>' in text:
        return text.split('</think>')[-1].strip()
    # No think block: the model answered directly, take it as-is.
    return text.strip()


def load_problems(path, max_answer_len, seed):
    with open(path) as f:
        data = json.load(f)
    kept = []
    for da in data:
        q = da.get('Open-ended Verifiable Question', '')
        a = da.get('Ground-True Answer', '')
        # Long or empty ground truths make the verifier signal noisy.
        if not q or not a or len(a) > max_answer_len:
            continue
        kept.append({'prompt': [{'role': 'user', 'content': q}], 'answer': a})
    random.Random(seed).shuffle(kept)
    print(f'problems: {len(data)} -> {len(kept)} after filtering')
    return kept


def build_reward_fn(verifier, verifier_tok, format_bonus, max_len):
    device = next(verifier.parameters()).device

    def medical_correctness(completions, answer, **kwargs):
        texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
        finals = [extract_final_answer(t) for t in texts]
        batch = [
            VERIFIER_PROMPT.format(f if f else 'I do not know the answer.', gt, verifier_tok.eos_token)
            for f, gt in zip(finals, answer)
        ]
        enc = verifier_tok(
            batch, return_tensors='pt', add_special_tokens=False,
            max_length=max_len, padding=True, truncation=True,
        ).to(device)
        with torch.no_grad():
            probs = F.softmax(verifier(**enc).logits, dim=-1)[:, 1]

        rewards = []
        for i, (text, final) in enumerate(zip(texts, finals)):
            r = float(probs[i])
            # Reward well-formed reasoning instead of zeroing malformed output,
            # so there is still a gradient before the format stabilises.
            if '</think>' in text and final:
                r += format_bonus
            rewards.append(r)
        return rewards

    return medical_correctness


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True)
    p.add_argument('--verifier_path', required=True)
    p.add_argument('--data_path', required=True)
    p.add_argument('--output_dir', default='./ckpts/grpo')
    p.add_argument('--experiment_name', default='grpo_lora_p0')
    p.add_argument('--swanlab_project', default='HuatuoGPT-o1')
    # data
    p.add_argument('--n_train', default=100, type=int)
    p.add_argument('--n_eval', default=0, type=int, help='held-out problems reserved from training')
    p.add_argument('--max_answer_len', default=120, type=int)
    p.add_argument('--seed', default=42, type=int)
    # lora — smaller and far lower lr than the SFT stage; RL updates are noisy
    p.add_argument('--lora_r', default=16, type=int)
    p.add_argument('--lora_alpha', default=32, type=int)
    p.add_argument('--lora_target_modules', default='q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj')
    p.add_argument('--learning_rate', default=5e-6, type=float)
    # grpo
    p.add_argument('--num_generations', default=8, type=int)
    p.add_argument('--max_completion_length', default=2048, type=int)
    p.add_argument('--temperature', default=1.0, type=float)
    p.add_argument('--beta', default=0.02, type=float)
    p.add_argument('--per_device_train_batch_size', default=4, type=int)
    p.add_argument('--gradient_accumulation_steps', default=4, type=int)
    p.add_argument('--max_steps', default=20, type=int)
    p.add_argument('--save_steps', default=25, type=int, help='frequent enough that a crash costs one interval, not the run')
    p.add_argument('--save_total_limit', default=3, type=int)
    p.add_argument('--format_bonus', default=0.2, type=float)
    # Keep the verifier off the training GPU: the 151k-vocab logits in the loss
    # leave no room for another 6GB model beside the policy.
    p.add_argument('--verifier_device', default='cuda:1')
    p.add_argument('--model_dtype', default='bfloat16', help='policy dtype; fp32 doubles an already tight budget')
    p.add_argument('--use_vllm', action='store_true')
    # 'colocate' (the TRL default) starts a second vLLM inside the training
    # process, which the policy + verifier leave no room for on one card.
    p.add_argument('--vllm_mode', default='server')
    p.add_argument('--vllm_server_port', default=28036, type=int)
    args = p.parse_args()

    try:
        import swanlab
        swanlab.init(project=args.swanlab_project, experiment_name=args.experiment_name, config=vars(args))
        swanlab.sync_wandb()
        report_to = 'wandb'
    except Exception as e:
        print(f'swanlab unavailable, metrics stay local: {e}')
        report_to = 'none'

    problems = load_problems(args.data_path, args.max_answer_len, args.seed)
    held_out, problems = problems[:args.n_eval], problems[args.n_eval:]
    if held_out:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, 'held_out.json'), 'w') as f:
            json.dump(held_out, f, ensure_ascii=False)
        print(f'held out {len(held_out)} problems for eval')
    train_dataset = Dataset.from_list(problems[:args.n_train])

    print('loading verifier...')
    verifier = AutoModelForSequenceClassification.from_pretrained(
        args.verifier_path, num_labels=2, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
    ).eval().to(args.verifier_device)
    verifier_tok = AutoTokenizer.from_pretrained(args.verifier_path)
    if verifier_tok.pad_token is None:
        verifier_tok.pad_token = verifier_tok.eos_token
    if getattr(verifier.config, 'pad_token_id', None) is None:
        verifier.config.pad_token_id = verifier_tok.pad_token_id

    reward_fn = build_reward_fn(verifier, verifier_tok, args.format_bonus, max_len=4000)

    config = GRPOConfig(
        model_init_kwargs={'dtype': args.model_dtype},
        output_dir=os.path.join(args.output_dir, args.experiment_name),
        run_name=args.experiment_name,
        learning_rate=args.learning_rate,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        beta=args.beta,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        logging_steps=1,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=True,
        gradient_checkpointing=True,
        use_vllm=args.use_vllm,
        vllm_mode=args.vllm_mode,
        vllm_server_port=args.vllm_server_port,
        log_completions=True,
        report_to=report_to,
    )

    if args.use_vllm:
        patch_pynccl_device_index()

    trainer = GRPOTrainer(
        model=args.model_path,
        reward_funcs=[reward_fn],
        args=config,
        train_dataset=train_dataset,
        peft_config=LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,  # rollouts and updates must use the same policy
            target_modules=args.lora_target_modules.split(','),
            bias='none',
            task_type='CAUSAL_LM',
        ),
    )
    trainer.train()
    trainer.save_model(os.path.join(args.output_dir, args.experiment_name, 'final'))
    print('GRPO_DONE')


if __name__ == '__main__':
    main()
