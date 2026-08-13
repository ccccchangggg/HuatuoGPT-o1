"""在 Qwen3 上做 GRPO + LoRA 强化学习，奖励来自医学验证器。

【与原项目 RL_stage2.py 的区别】
RL_stage2.py 用的是 PPO，且假设模型已经过 SFT、会输出 '## Final Response' 格式。
本脚本直接在 instruct 模型上训练，保留 Qwen3 原生的 <think> 推理：最终答案取
</think> 之后的内容，而不是找 '## Final Response' 标题。
这一点至关重要——未经 SFT 的 Qwen3 永远不会输出那个标题，若沿用原来的格式门控，
每条采样都会被判 0 分，组内奖励毫无差异 → 优势全为 0 → 梯度消失，而日志上看起来
一切正常，可能白跑几小时才发现。

【GRPO 相比 PPO 的好处】
PPO 需要额外训练一个价值网络(critic)来估计基线；GRPO 改为对同一道题采样一组
(G 条)回答，用组内奖励的均值/标准差做标准化来充当基线，因此不需要价值网络。
在显存紧张的机器上这是决定性的优势——本项目 PPO 要同时放 4 个模型，GRPO 只需 2 个。

【整体流程】
一步训练 = 取若干道题 → vLLM 为每道题生成 G 条回答 → 验证器给每条打分 →
组内标准化得到优势 → 更新 LoRA 参数（同时用 KL 惩罚约束别偏离原模型太远）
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

# 官方 medical_o1_verifier_3B 的输入模板（与原项目 ppo_utils 中的写法保持一致）。
# 验证器是个二分类模型：把"模型回答"和"标准答案"填进这个模板，它输出两个 logit，
# 第 1 类的概率就代表"这个回答与标准答案一致"的置信度。
VERIFIER_PROMPT = """<Model Response>
{}
</Model Response>

<Reference Answer>
{}
</Reference Answer>

Your task is to evaluate the model response by comparing it to the reference answer. If the model response is correct and aligns with the reference answer, output "True" . If it is incorrect or fails to select the correct option (if options are provided), output "False" . {}"""


def patch_pynccl_device_index():
    """修复 TRL 与 vLLM 之间的一个设备索引 bug（不打这个补丁训练起不来）。

    训练进程和 vLLM 服务之间要建 NCCL 通信通道来同步权重。vLLM 会把收到的 device
    对象存下来，之后断言"自己分配的张量所在设备 == 这个对象"。而 TRL 传的是
    accelerator.device，单进程场景下它是不带索引的 'cuda'，vLLM 自己分配的张量却在
    'cuda:0' 上，两者不相等 → 断言失败 → 权重同步在第一步之前就崩溃。
    这里把无索引的 'cuda' 补成 'cuda:当前设备号' 即可。
    """
    from vllm.distributed.device_communicators import pynccl

    original = pynccl.PyNcclCommunicator.__init__

    def with_device_index(self, group, device, *args, **kwargs):
        if isinstance(device, torch.device) and device.type == 'cuda' and device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        return original(self, group, device, *args, **kwargs)

    pynccl.PyNcclCommunicator.__init__ = with_device_index


def extract_final_answer(text):
    """从模型输出里取出"最终答案"部分，交给验证器打分。

    Qwen3 原生格式是 <think>推理过程</think>最终回答，所以取闭合标签之后的内容。
    """
    if '</think>' in text:
        return text.split('</think>')[-1].strip()
    # 没有 think 块说明模型直接作答（或推理被长度上限截断），整段拿去评判。
    return text.strip()


# 近半数采样撞上长度上限后被截断打分，截断率与奖励的相关系数达 -0.543 —— 奖励里
# 混进了"有没有写完"的信号。除了放宽长度上限，也直接要求模型把推理写得紧凑些。
CONCISE_HINT = '\n\nKeep your reasoning focused and concise, then give your final answer.'


def load_problems(path, max_answer_len, seed, concise_hint=False):
    """读取 medical-o1-verifiable-problem，转成 TRL 要的数据格式。

    这份数据每条是 {开放式可验证问题, 标准答案}，标准答案是短实体
    （如 "Parvovirus B19 infection"），天然适合做"可验证奖励"。
    返回的每条数据里：
      prompt —— 对话格式，TRL 会自动套用 Qwen3 的 chat template
      answer —— 会作为关键字参数传给奖励函数（TRL 把数据集的额外列透传过去）
    """
    with open(path) as f:
        data = json.load(f)
    kept = []
    for da in data:
        q = da.get('Open-ended Verifiable Question', '')
        a = da.get('Ground-True Answer', '')
        # 标准答案过长或为空时，验证器的判断会变成噪声，这类样本直接丢弃。
        if not q or not a or len(a) > max_answer_len:
            continue
        if concise_hint:
            q = q + CONCISE_HINT
        kept.append({'prompt': [{'role': 'user', 'content': q}], 'answer': a})
    random.Random(seed).shuffle(kept)
    print(f'problems: {len(data)} -> {len(kept)} after filtering')
    return kept


def build_reward_fn(verifier, verifier_tok, format_bonus, max_len):
    """构造奖励函数——这是整个 RL 的核心，决定模型往哪个方向优化。

    奖励 = 正确性(验证器给的概率, 0~1) + 格式分(推理完整则 +format_bonus)
    """
    device = next(verifier.parameters()).device

    def medical_correctness(completions, answer, **kwargs):
        # TRL 传进来的 completions 是对话格式（每条是消息列表），取出纯文本。
        # answer 来自数据集的同名列，与 completions 一一对应。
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
            # 取第 1 类（"回答正确"）的概率作为连续奖励，比 0/1 硬判断的信号更平滑。
            probs = F.softmax(verifier(**enc).logits, dim=-1)[:, 1]

        rewards = []
        for i, (text, final) in enumerate(zip(texts, finals)):
            r = float(probs[i])
            # 格式不合规时给"少加分"而不是"清零"：训练早期格式尚未稳定，
            # 一律清零会让整组奖励都是 0，组内没有差异就没有梯度可学。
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
    # ---------- 数据 ----------
    p.add_argument('--n_train', default=100, type=int)
    # 留出一批训练中完全不用的题目。GRPO 很容易 reward hacking（学会骗验证器而非
    # 真的答对），必须靠这批题验证：训练奖励涨、留出集也涨才是真学到了。
    p.add_argument('--n_eval', default=0, type=int, help='held-out problems reserved from training')
    p.add_argument('--max_answer_len', default=120, type=int)
    p.add_argument('--seed', default=42, type=int)
    # ---------- LoRA ----------
    # 秩比 SFT 阶段（r=32）小：RL 的更新方向噪声大，容量太大更容易训崩、也更容易
    # 学会钻奖励模型的空子。
    p.add_argument('--lora_r', default=16, type=int)
    p.add_argument('--lora_alpha', default=32, type=int)
    p.add_argument('--lora_target_modules', default='q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj')
    # RL 学习率要比 SFT 低，但别低过头：首轮 5e-6 跑完 200 步，裁剪触发率 8.6e-5、
    # KL 仅 6e-4、熵与生成长度纹丝不动 —— 策略等于被冻住，奖励曲线自然是平的。
    # 2e-5 是在"离不稳定还有裕度"的前提下把步子迈开；仍远低于 SFT 的 1e-4。
    p.add_argument('--learning_rate', default=2e-5, type=float)
    # 首轮第 29 步出现过 grad_norm 24620 / KL 6559 的单步爆炸，加裁剪兜底。
    p.add_argument('--max_grad_norm', default=1.0, type=float)
    p.add_argument('--concise_hint', action='store_true', help='要求模型紧凑推理，降低截断率')
    # ---------- GRPO ----------
    # 每道题采样几条。GRPO 用组内奖励的差异算优势，太小（<4）优势估计噪声大。
    p.add_argument('--num_generations', default=8, type=int)
    p.add_argument('--max_completion_length', default=2048, type=int)
    # 温度必须够高：组内 G 条回答如果几乎一样，奖励标准差为 0，优势全为 0，学不到东西。
    # 训练日志里的 frac_reward_zero_std 就是监控这件事的指标，应当接近 0。
    p.add_argument('--temperature', default=1.0, type=float)
    # KL 惩罚系数，约束新策略别偏离原始 Qwen3 太远。调低给探索空间，但要盯着 KL 曲线，
    # 一旦发散说明策略在崩坏。
    p.add_argument('--beta', default=0.02, type=float)
    p.add_argument('--per_device_train_batch_size', default=4, type=int)
    p.add_argument('--gradient_accumulation_steps', default=4, type=int)
    p.add_argument('--max_steps', default=20, type=int)
    p.add_argument('--save_steps', default=25, type=int, help='frequent enough that a crash costs one interval, not the run')
    p.add_argument('--save_total_limit', default=3, type=int)
    p.add_argument('--format_bonus', default=0.2, type=float)
    # 验证器要放在训练卡之外：损失计算里 151k 词表的 logits 张量极占显存，
    # 同卡再塞一个 6GB 模型会在 entropy 计算处 OOM。
    p.add_argument('--verifier_device', default='cuda:1')
    # 不显式指定的话策略可能被加载成 fp32，光权重就吃 32GB。
    p.add_argument('--model_dtype', default='bfloat16', help='policy dtype; fp32 doubles an already tight budget')
    p.add_argument('--use_vllm', action='store_true')
    # TRL 默认是 'colocate'，会在训练进程内部再起一个 vLLM 抢显存；
    # 'server' 模式则连接外部独立启动的 vLLM 服务（本项目跑在另一张卡上）。
    p.add_argument('--vllm_mode', default='server')
    p.add_argument('--vllm_server_port', default=28036, type=int)
    args = p.parse_args()

    # SwanLab 通过劫持 wandb 的日志调用来转发指标，所以环境里必须装 wandb，
    # 否则实验页面能建出来但一个数值都收不到。
    try:
        import swanlab
        swanlab.init(project=args.swanlab_project, experiment_name=args.experiment_name, config=vars(args))
        swanlab.sync_wandb()
        report_to = 'wandb'
    except Exception as e:
        print(f'swanlab unavailable, metrics stay local: {e}')
        report_to = 'none'

    problems = load_problems(args.data_path, args.max_answer_len, args.seed, args.concise_hint)
    # 先切走留出集，再从剩下的取训练集，确保两者绝不重叠。
    held_out, problems = problems[:args.n_eval], problems[args.n_eval:]
    if held_out:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, 'held_out.json'), 'w') as f:
            json.dump(held_out, f, ensure_ascii=False)
        print(f'held out {len(held_out)} problems for eval')
    train_dataset = Dataset.from_list(problems[:args.n_train])

    print('loading verifier...')
    # num_labels=2 —— 验证器是"正确/错误"二分类模型，不是生成模型。
    verifier = AutoModelForSequenceClassification.from_pretrained(
        args.verifier_path, num_labels=2, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
    ).eval().to(args.verifier_device)
    verifier_tok = AutoTokenizer.from_pretrained(args.verifier_path)
    # 验证器要按 batch 推理，必须有 pad token 才能对齐长度。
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
        max_grad_norm=args.max_grad_norm,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        beta=args.beta,
        # 注意：per_device_train_batch_size × gradient_accumulation_steps 必须能被
        # num_generations 整除，否则一组采样会被拆散到不同的优化步里。
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        logging_steps=1,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=True,
        gradient_checkpointing=True,  # 用重算换显存，8B 模型在 48G 卡上必开
        use_vllm=args.use_vllm,
        vllm_mode=args.vllm_mode,
        vllm_server_port=args.vllm_server_port,
        log_completions=True,  # 把生成内容存成 parquet，便于事后检查是否 reward hacking
        report_to=report_to,
    )

    if args.use_vllm:
        patch_pynccl_device_index()

    # 【LoRA 在 RL 里的额外好处：参考模型是免费的】
    # GRPO 算 KL 惩罚需要一个冻结的参考策略。全参数训练要额外常驻一份 16GB 的模型
    # 副本；用 LoRA 只需临时关掉适配器前向一次，就得到原始策略的输出，零额外显存。
    # 在这台 48GB×2 的机器上，这基本是能否跑起来的分水岭。
    trainer = GRPOTrainer(
        model=args.model_path,
        reward_funcs=[reward_fn],
        args=config,
        train_dataset=train_dataset,
        peft_config=LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            # RL 必须关掉 dropout：采样时和更新时如果用的不是同一个策略，
            # 重要性采样比就失真了。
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
