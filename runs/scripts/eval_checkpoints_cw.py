"""在 held-out 题上逐个评估所有训练检查点，画出"准确率 vs 训练步数"。

【为什么必须逐个评，而不是只评最终存档】
Tina（LoRA+GRPO 的系统性消融）观察到最佳检查点出现在"相变点"之前、
落在训练轮次的 19%~57%，只评最终检查点会直接错过峰值。v3 因此改成每 10 步存一次。

【为什么快】
不再为每个检查点合并出一份 16GB 权重（12 个检查点就是 12 次合并 + 12 次装载），
改成让 vLLM 用 --enable-lora 一次装载基座、把每个检查点注册成一个 adapter 名字，
评测时按 model 名切换。基座只装一次，切 adapter 是毫秒级。

打分口径与训练时的奖励完全一致（同一个验证器、同一个阈值），所以可以直接和
训练曲线上的 rewards/answer_correctness 对照着看。
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from jinja2 import Template
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from prefilter_difficulty import generate_shard, score_batch  # noqa: E402
from GRPO_stage_rl import split_think  # noqa: E402


def evaluate(model_name, prompts, problems, urls, args):
    bounds = [round(i * len(prompts) / len(urls)) for i in range(len(urls) + 1)]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=len(urls)) as ex:
        futures = [ex.submit(generate_shard, urls[i], prompts[bounds[i]:bounds[i + 1]],
                             f'{model_name}/gpu{i}', model=model_name, n=1,
                             max_tokens=args.max_tokens, temperature=args.temperature,
                             top_p=args.top_p, chunk=args.chunk)
                   for i in range(len(urls))]
        outs = [t for f in futures for t in f.result()]

    finals = [split_think(o)[1] or 'I do not know the answer.' for o in outs]
    gts = [p['answer'] for p in problems]
    probs = []
    for s in range(0, len(finals), 256):
        probs.extend(score_batch(args.verifier_url, finals[s:s + 256], gts[s:s + 256]))

    n = len(probs)
    return {
        'model': model_name,
        'n': n,
        'mean_score': sum(probs) / n,
        'judged_correct_rate': sum(1 for p in probs if p > args.correct_threshold) / n,
        'think_complete_rate': sum(1 for o in outs if '</think>' in o) / len(outs),
        'mean_chars': sum(len(o) for o in outs) // len(outs),
        'minutes': (time.time() - t0) / 60,
    }, outs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True, help='基座，用来取 chat template')
    p.add_argument('--held_out', required=True)
    p.add_argument('--base_urls', required=True)
    p.add_argument('--verifier_url', required=True)
    # 逗号分隔；'default' 是基座本身，其余是 vLLM 里注册的 LoRA adapter 名
    p.add_argument('--models', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--max_tokens', default=2048, type=int)
    # 与既有 heldout_eval.py 保持同一套采样参数，历史结果才可比
    p.add_argument('--temperature', default=0.5, type=float)
    p.add_argument('--top_p', default=0.9, type=float)
    p.add_argument('--correct_threshold', default=0.5, type=float)
    p.add_argument('--chunk', default=64, type=int)
    args = p.parse_args()

    problems = json.load(open(args.held_out))
    tok = AutoTokenizer.from_pretrained(args.model_path)
    tmpl = Template(tok.chat_template)
    prompts = [tmpl.render(messages=q['prompt'], bos_token=tok.bos_token, add_generation_prompt=True)
               for q in problems]
    urls = [u.strip() for u in args.base_urls.split(',') if u.strip()]
    models = [m.strip() for m in args.models.split(',') if m.strip()]
    os.makedirs(args.out_dir, exist_ok=True)
    print(f'held-out {len(problems)} 题 x {len(models)} 个模型，{len(urls)} 个生成端点')

    rows = []
    for m in models:
        row, outs = evaluate(m, prompts, problems, urls, args)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        with open(os.path.join(args.out_dir, f'outputs_{m}.json'), 'w') as f:
            json.dump(outs, f, ensure_ascii=False)
        with open(os.path.join(args.out_dir, 'heldout_curve.json'), 'w') as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)

    print('\n| 模型 | 验证器均分 | 判定正确率 | 推理完整率 | 平均字符 |')
    print('|---|---|---|---|---|')
    for r in rows:
        print(f"| {r['model']} | {r['mean_score']:.3f} | {r['judged_correct_rate'] * 100:.1f}% "
              f"| {r['think_complete_rate'] * 100:.1f}% | {r['mean_chars']} |")
    print('\nEVAL_CKPT_DONE')


if __name__ == '__main__':
    main()
