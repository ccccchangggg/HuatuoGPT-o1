"""在训练中完全没用过的 500 道题上，对比基座模型与 GRPO 训练后的模型。
两者用同一个验证器打分，分数口径与训练时的奖励一致（不含格式分）。
"""
import json, sys, torch, openai
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from jinja2 import Template

MODEL_TAG = sys.argv[1]          # 'base' 或 'grpo'
BASE = '/data/liuchang25/learn2026/HuatuoGPT-o1/models/Qwen3-8B'
VER = '/data/liuchang25/learn2026/HuatuoGPT-o1/models/medical_o1_verifier_3B'
HELD = '/data/liuchang25/learn2026/HuatuoGPT-o1/ckpts/grpo/held_out.json'

TMPL = """<Model Response>
{}
</Model Response>

<Reference Answer>
{}
</Reference Answer>

Your task is to evaluate the model response by comparing it to the reference answer. If the model response is correct and aligns with the reference answer, output "True" . If it is incorrect or fails to select the correct option (if options are provided), output "False" . {}"""

problems = json.load(open(HELD))
tok = AutoTokenizer.from_pretrained(BASE)
t = Template(tok.chat_template)
prompts = [t.render(messages=p['prompt'], bos_token=tok.bos_token, add_generation_prompt=True) for p in problems]

client = openai.Client(base_url='http://127.0.0.1:28037/v1', api_key='EMPTY')
outs = []
B = 100
for i in range(0, len(prompts), B):
    r = client.completions.create(model='default', prompt=prompts[i:i+B],
                                  temperature=0.5, top_p=0.9, max_tokens=2048)
    outs.extend([c.text for c in r.choices])
    print(f'  生成 {len(outs)}/{len(prompts)}', flush=True)

def final_of(x):
    return x.split('</think>')[-1].strip() if '</think>' in x else x.strip()

ver = AutoModelForSequenceClassification.from_pretrained(
    VER, num_labels=2, torch_dtype=torch.bfloat16, attn_implementation='sdpa').eval().cuda()
vtok = AutoTokenizer.from_pretrained(VER)
if vtok.pad_token is None:
    vtok.pad_token = vtok.eos_token
if getattr(ver.config, 'pad_token_id', None) is None:
    ver.config.pad_token_id = vtok.pad_token_id

scores, has_think, lens = [], 0, []
for i in range(0, len(outs), 16):
    chunk = outs[i:i+16]
    gts = [p['answer'] for p in problems[i:i+16]]
    batch = [TMPL.format(final_of(o) or 'I do not know the answer.', g, vtok.eos_token)
             for o, g in zip(chunk, gts)]
    enc = vtok(batch, return_tensors='pt', add_special_tokens=False,
               max_length=4000, padding=True, truncation=True).to('cuda')
    with torch.no_grad():
        scores.extend(F.softmax(ver(**enc).logits, -1)[:, 1].float().tolist())
for o in outs:
    if '</think>' in o:
        has_think += 1
    lens.append(len(o))

n = len(scores)
res = {'model': MODEL_TAG, 'n': n,
       'mean_score': sum(scores)/n,
       'judged_correct_rate': sum(1 for s in scores if s > 0.5)/n,
       'think_complete_rate': has_think/len(outs),
       'mean_chars': sum(lens)//len(lens)}
print(json.dumps(res, ensure_ascii=False, indent=2))
json.dump(res, open(f'/data/liuchang25/heldout_{MODEL_TAG}.json', 'w'))
json.dump(outs, open(f'/data/liuchang25/heldout_{MODEL_TAG}_outputs.json', 'w'), ensure_ascii=False)
