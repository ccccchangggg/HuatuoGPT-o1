set -e
E2=/data/liuchang25/miniforge3/envs/grpo2
cd /data/liuchang25/learn2026/HuatuoGPT-o1

tmux kill-session -t ho_vllm 2>/dev/null || true
tmux kill-session -t v2_vllm 2>/dev/null || true
tmux kill-session -t p1_vllm 2>/dev/null || true
pkill -f "[G]RPO_stage_rl.py" 2>/dev/null || true
sleep 15

echo "=== 启动 vllm 生成服务 (GPU1) ==="
tmux new-session -d -s v2_vllm "cd /data/liuchang25/learn2026/HuatuoGPT-o1 && export LD_LIBRARY_PATH=$E2/lib && export CUDA_VISIBLE_DEVICES=1 && $E2/bin/trl vllm-serve --model models/Qwen3-8B --port 28036 --gpu_memory_utilization 0.80 --max_model_len 8192 > /data/liuchang25/v2_vllm.log 2>&1"
for i in $(seq 1 90); do
  curl -s -o /dev/null -w "%{http_code}" --max-time 5 http://127.0.0.1:28036/health/ | grep -q 200 && { echo "服务就绪 (${i}x5秒)"; break; }
  tmux has-session -t v2_vllm 2>/dev/null || { echo "!! 服务失败"; tail -8 /data/liuchang25/v2_vllm.log; exit 1; }
  sleep 5
done
curl -s -o /dev/null -w "%{http_code}" --max-time 5 http://127.0.0.1:28036/health/ | grep -q 200 || { echo "!! 超时"; exit 1; }

echo "=== 启动 P2 训练 (lr 2e-5, 长度2560, 简洁提示, 每步6题) ==="
export LD_LIBRARY_PATH=$E2/lib
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=offline
export HF_ENDPOINT=https://hf-mirror.com HF_HOME=/data/liuchang25/.cache/huggingface
$E2/bin/python GRPO_stage_rl.py \
  --model_path models/Qwen3-8B \
  --verifier_path models/medical_o1_verifier_3B \
  --verifier_device cuda:0 \
  --data_path datasets/medical-o1-verifiable-problem/medical_o1_verifiable_problem.json \
  --experiment_name grpo_lora_v2 \
  --n_train 2000 --n_eval 500 \
  --num_generations 8 --max_completion_length 2560 --concise_hint \
  --temperature 1.0 --beta 0.02 --learning_rate 2e-5 --max_grad_norm 1.0 \
  --per_device_train_batch_size 2 --gradient_accumulation_steps 24 \
  --max_steps 60 --save_steps 15 --save_total_limit 3 \
  --use_vllm --vllm_mode server --vllm_server_port 28036
echo "=== P2_DONE ==="
