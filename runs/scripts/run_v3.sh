#!/usr/bin/env bash
# GRPO v3 —— DAPO 动态采样 + Clip-Higher + 自适应 beta + 分层奖励
#
# 设计依据见 EXPERIMENTS.md 的 v3 小节。两处关键取舍：
#   1. 存档密集（每 10 步）且全程保留：Tina 论文观察到最佳检查点出现在
#      "相变点"之前、约训练轮次的 19%~57% 处，只评最终检查点会错过峰值。
#   2. 100 步 × 8 题/步 = 800 题，占 1500 题训练集的 53%，正好覆盖该区间。
set -e

E2=/data/liuchang25/miniforge3/envs/grpo2
R=/data/liuchang25/learn2026/HuatuoGPT-o1
PORT=28036
cd $R

tmux kill-session -t v3_vllm 2>/dev/null || true
pkill -f "[G]RPO_stage_rl.py" 2>/dev/null || true
sleep 15

echo "=== 启动 vllm 生成服务 (独占 GPU1) ==="
# 注意 vllm 需要环境自身的 lib 目录（conda ICU 与系统 libstdc++ 冲突）
tmux new-session -d -s v3_vllm \
  "cd $R && export LD_LIBRARY_PATH=$E2/lib && export CUDA_VISIBLE_DEVICES=1 && \
   $E2/bin/trl vllm-serve --model models/Qwen3-8B --port $PORT \
   --gpu_memory_utilization 0.80 --max_model_len 8192 > /data/liuchang25/v3_vllm.log 2>&1"

for i in $(seq 1 90); do
  curl -s -o /dev/null -w "%{http_code}" --max-time 5 http://127.0.0.1:$PORT/health/ | grep -q 200 && {
    echo "生成服务就绪 (${i}x5 秒)"; break; }
  tmux has-session -t v3_vllm 2>/dev/null || { echo "!! 服务启动失败"; tail -10 /data/liuchang25/v3_vllm.log; exit 1; }
  sleep 5
done
curl -s -o /dev/null -w "%{http_code}" --max-time 5 http://127.0.0.1:$PORT/health/ | grep -q 200 || {
  echo "!! 服务超时"; exit 1; }

# 训练进程只可见 GPU0：多卡可见会让 accelerate 跨卡切分并溢出到 CPU，
# 且在 vllm 那张卡上建上下文会导致权重同步的 NCCL 挂死。
echo "=== 启动 v3 训练 (独占 GPU0) ==="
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
  --experiment_name grpo_lora_v3 \
  --n_train 1500 --n_eval 500 \
  --num_generations 6 --max_completion_length 2560 --concise_hint \
  --temperature 1.0 \
  --learning_rate 5e-6 --warmup_ratio 0.08 --min_lr 1e-7 --max_grad_norm 1.0 \
  --epsilon 0.15 --epsilon_high 0.25 \
  --std_threshold 0.01 \
  --adaptive_beta --beta 0.02 --kl_high 0.5 --beta_high 0.05 --kl_low 0.1 --beta_low 0.01 \
  --w_correct 10 --w_complete 1.5 --w_format 1 --w_length 0.5 \
  --correct_threshold 0.5 --length_budget_tokens 1600 \
  --per_device_train_batch_size 2 --gradient_accumulation_steps 24 \
  --max_steps 100 --save_steps 10 --save_total_limit 12 \
  --use_vllm --vllm_mode server --vllm_server_port $PORT

echo "=== V3_DONE ==="
