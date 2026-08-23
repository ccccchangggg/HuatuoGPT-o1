set -e
E2=/data/liuchang25/miniforge3/envs/grpo2
R=/data/liuchang25/learn2026/HuatuoGPT-o1
cd $R

tmux kill-session -t p1_vllm 2>/dev/null || true
tmux kill-session -t swanstream 2>/dev/null || true
sleep 10

echo "===== 合并 GRPO adapter ====="
export LD_LIBRARY_PATH=$E2/lib
$E2/bin/python - <<'P'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
B='/data/liuchang25/learn2026/HuatuoGPT-o1/models/Qwen3-8B'
A='/data/liuchang25/learn2026/HuatuoGPT-o1/ckpts/grpo/grpo_lora_p1/final'
O='/data/liuchang25/learn2026/HuatuoGPT-o1/models/Qwen3-8B-grpo-p1'
m=AutoModelForCausalLM.from_pretrained(B,dtype=torch.bfloat16,device_map='cpu')
m=PeftModel.from_pretrained(m,A); m=m.merge_and_unload()
m.save_pretrained(O,safe_serialization=True); AutoTokenizer.from_pretrained(B).save_pretrained(O)
print('MERGED')
P

serve_and_eval () {
  TAG=$1; MODEL=$2
  echo "===== 评测 $TAG ====="
  tmux kill-session -t ho_vllm 2>/dev/null || true
  sleep 8
  tmux new-session -d -s ho_vllm "export LD_LIBRARY_PATH=$E2/lib && export CUDA_VISIBLE_DEVICES=1 && $E2/bin/vllm serve $MODEL --served-model-name default --port 28037 --gpu-memory-utilization 0.85 --max-model-len 8192 > /data/liuchang25/ho_vllm_$TAG.log 2>&1"
  for i in $(seq 1 90); do
    curl -s -o /dev/null -w "%{http_code}" --max-time 5 http://127.0.0.1:28037/v1/models | grep -q 200 && break
    tmux has-session -t ho_vllm 2>/dev/null || { echo "!! $TAG 服务启动失败"; tail -8 /data/liuchang25/ho_vllm_$TAG.log; return 1; }
    sleep 10
  done
  export CUDA_VISIBLE_DEVICES=0
  $E2/bin/python /data/liuchang25/heldout_eval.py $TAG
  unset CUDA_VISIBLE_DEVICES
  tmux kill-session -t ho_vllm 2>/dev/null || true
  sleep 8
}

serve_and_eval base $R/models/Qwen3-8B
serve_and_eval grpo $R/models/Qwen3-8B-grpo-p1
echo "===== HELDOUT_DONE ====="
