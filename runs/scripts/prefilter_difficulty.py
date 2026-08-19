"""离线难度预筛：先用基座模型把"全对/全错"的题挑掉，再拿去做 GRPO。

【为什么值得单独跑一遍】
v2 对 2880 条生成的逐条统计显示：35.6% 的组 8 次采样全错、25.0% 全对，
两者的组内奖励方差都是 0，优势恒为 0 —— 61% 的算力没有产生任何学习信号，
而且这个比例随训练上升（模型把简单题做得更稳 -> 更多组变成全对），是自限性的。
动态采样只能在事后把这些组丢掉（算力已经花掉了），预筛则是在事前就不让它们进题池。

【做法】
对候选题各采样 k 条，用与训练完全相同的验证器口径打分，只保留 0 < 答对数 < k 的题。
必须与训练用同一个 --data_path / --seed / --max_answer_len / --concise_hint，
并跳过前 n_eval 道 held-out —— 这里直接复用 GRPO_stage_rl.load_problems 保证口径一致。

产物：runs/scripts/run_v3_cw.sh 会自动把它当训练题池（--train_pool_path）。
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import openai
from jinja2 import Template
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from GRPO_stage_rl import load_problems, split_think  # noqa: E402

_print_lock = threading.Lock()


def score_batch(url, responses, answers, timeout=900):
    payload = json.dumps({'responses': responses, 'answers': answers}).encode()
    req = urllib.request.Request(url, data=payload, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())['probs']


def generate_shard(base_url, prompts, tag, model='default', n=1, max_tokens=2560,
                   temperature=1.0, top_p=1.0, chunk=32):
    """一个 vLLM 副本负责一片题。整片按 chunk 条一批发出去，让副本内部凑满并发。

    eval_checkpoints_cw.py 也用这个函数，区别只在 model 传的是 LoRA adapter 的名字。
    """
    client = openai.Client(base_url=base_url, api_key='EMPTY')
    out = []
    t0 = time.time()
    for s in range(0, len(prompts), chunk):
        batch = prompts[s:s + chunk]
        for attempt in range(3):
            try:
                r = client.completions.create(model=model, prompt=batch, n=n,
                                              temperature=temperature, top_p=top_p,
                                              max_tokens=max_tokens)
                break
            except Exception as e:
                if attempt == 2:
                    raise
                with _print_lock:
                    print(f'  [{tag}] 重试 ({type(e).__name__})', flush=True)
                time.sleep(10)
        texts = [c.text for c in r.choices]
        # vLLM 的 OpenAI 接口按 prompt 顺序依次追加每个 prompt 的 n 条输出
        if len(texts) != len(batch) * n:
            raise RuntimeError(f'expected {len(batch) * n} choices, got {len(texts)}')
        out.extend(texts)
        with _print_lock:
            print(f'  [{tag}] {s + len(batch)}/{len(prompts)} 题，{time.time() - t0:.0f}s', flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True)
    p.add_argument('--data_path', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--base_urls', required=True, help='逗号分隔的 vLLM 端点，如 http://127.0.0.1:29000/v1,...')
    p.add_argument('--verifier_url', required=True)
    # 下面四个必须与训练脚本一致，否则 held-out 切分对不上、题面也对不上
    p.add_argument('--seed', default=42, type=int)
    p.add_argument('--n_eval', default=500, type=int)
    p.add_argument('--max_answer_len', default=120, type=int)
    p.add_argument('--concise_hint', action='store_true')
    p.add_argument('--n_candidates', default=3000, type=int)
    # k=4 是能区分难度的下限：k=2 只能分出 0/1/2，噪声太大
    p.add_argument('--k', default=4, type=int)
    # 这三项必须与训练时的采样口径一致，否则量到的难度不是训练时会遇到的难度：
    # max_tokens 对齐 run_v3_cw.sh 的 --max_completion_length，top_p 对齐 TRL 的默认 1.0
    # （本函数原先硬编码 0.95，比训练时的分布更窄，会把题目量得偏易）。
    p.add_argument('--max_tokens', default=2560, type=int)
    p.add_argument('--temperature', default=1.0, type=float)
    p.add_argument('--top_p', default=1.0, type=float)
    p.add_argument('--correct_threshold', default=0.5, type=float)
    p.add_argument('--chunk', default=32, type=int)
    args = p.parse_args()

    problems = load_problems(args.data_path, args.max_answer_len, args.seed, args.concise_hint)
    problems = problems[args.n_eval:][:args.n_candidates]   # 跳过 held-out
    print(f'候选题 {len(problems)} 道，每题采样 {args.k} 条')

    tok = AutoTokenizer.from_pretrained(args.model_path)
    tmpl = Template(tok.chat_template)
    prompts = [tmpl.render(messages=q['prompt'], bos_token=tok.bos_token, add_generation_prompt=True)
               for q in problems]

    urls = [u.strip() for u in args.base_urls.split(',') if u.strip()]
    # 按副本数均分。切片是连续的，最后回收时按同样的切法拼回去。
    bounds = [round(i * len(prompts) / len(urls)) for i in range(len(urls) + 1)]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=len(urls)) as ex:
        futures = [ex.submit(generate_shard, urls[i], prompts[bounds[i]:bounds[i + 1]], f'gpu{i}',
                             n=args.k, max_tokens=args.max_tokens,
                             temperature=args.temperature, top_p=args.top_p,
                             chunk=args.chunk)
                   for i in range(len(urls))]
        shards = [f.result() for f in futures]
    texts = [t for shard in shards for t in shard]
    print(f'生成完毕 {len(texts)} 条，用时 {(time.time() - t0) / 60:.1f} 分钟')

    finals = [split_think(t)[1] or 'I do not know the answer.' for t in texts]
    gts = [q['answer'] for q in problems for _ in range(args.k)]
    probs = []
    for s in range(0, len(finals), 256):
        probs.extend(score_batch(args.verifier_url, finals[s:s + 256], gts[s:s + 256]))
        print(f'  打分 {len(probs)}/{len(finals)}', flush=True)

    kept, hist = [], [0] * (args.k + 1)
    for i, q in enumerate(problems):
        n_correct = sum(1 for pr in probs[i * args.k:(i + 1) * args.k] if pr > args.correct_threshold)
        hist[n_correct] += 1
        if 0 < n_correct < args.k:
            kept.append({'prompt': q['prompt'], 'answer': q['answer'],
                         'n_correct': n_correct, 'k': args.k})

    print('\n答对数分布（0 和 k 这两档在 GRPO 里贡献不了梯度）：')
    for n, c in enumerate(hist):
        mark = '  <- 无梯度' if n in (0, args.k) else ''
        print(f'  {n}/{args.k}: {c:5d} ({c / len(problems) * 100:5.1f}%){mark}')
    print(f'\n保留 {len(kept)}/{len(problems)} 题 ({len(kept) / len(problems) * 100:.1f}%) -> {args.out}')

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(kept, f, ensure_ascii=False)
    with open(args.out + '.meta.json', 'w') as f:
        json.dump({'config': vars(args), 'histogram': hist, 'n_candidates': len(problems),
                   'n_kept': len(kept)}, f, ensure_ascii=False, indent=2)
    print('PREFILTER_DONE')


if __name__ == '__main__':
    main()
