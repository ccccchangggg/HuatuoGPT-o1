import ast, re, subprocess, time, swanlab

LOG = '/data/liuchang25/v2.log'
PAT = re.compile(r"\{'loss'.*?\}")

def read_steps():
    raw = open(LOG, 'r', errors='ignore').read()
    out = []
    for m in PAT.findall(raw):
        try:
            d = ast.literal_eval(m)
        except Exception:
            continue
        clean = {}
        for k, v in d.items():
            try:
                clean[k] = float(v)
            except (TypeError, ValueError):
                pass
        if clean:
            out.append(clean)
    return out

swanlab.init(project='HuatuoGPT-o1', experiment_name="grpo_lora_v2",
             config={'model': 'Qwen3-8B', 'method': 'GRPO+LoRA', 'lora_r': 16, 'lora_alpha': 32,
                     'lr': 5e-6, 'num_generations': 8, 'max_completion_length': 2048,
                     'temperature': 1.0, 'beta': 0.02, 'global_batch': 32, 'max_steps': 200,
                     'reward': 'medical_o1_verifier_3B + format bonus', 'n_train': 2000, 'n_eval': 500,
                     'note': '指标由旁路脚本从训练日志转发'})
sent = 0
while True:
    steps = read_steps()
    for i in range(sent, len(steps)):
        swanlab.log(steps[i], step=i + 1)
    if len(steps) > sent:
        print(f'已推送 {len(steps)} 步', flush=True)
        sent = len(steps)
    alive = subprocess.run(['pgrep', '-f', '[G]RPO_stage_rl.py'], capture_output=True).returncode == 0
    if not alive and sent >= len(read_steps()):
        print('训练结束，推送完毕', flush=True)
        break
    time.sleep(60)
swanlab.finish()
