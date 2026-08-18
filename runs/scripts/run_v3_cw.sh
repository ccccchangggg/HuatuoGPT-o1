#!/usr/bin/env bash
# GRPO v3_cw —— v3 的配方（分层奖励 + DAPO 动态采样 + Clip-Higher + 自适应 beta）
#                 + 4 卡数据并行训练 + 多卡 vLLM 生成 + 独立验证器服务。
#
# 相对 v3（单卡）的三处实质变化，依据见 EXPERIMENTS.md 的 v3_cw 小节：
#   1. 每步 8 题 x G6 = 48 条  ->  16 题 x G8 = 128 条。v2 的深挖结论是六成的组
#      因为全对/全错而没有梯度，靠"每步更多组"和"预筛掉极端难度"两头一起补。
#   2. 生成端 TP=2：24GB 卡单卡跑 8B 只剩约 4GB 给 KV，只能并发 10 条，
#      生成会退化成串行；TP=2 后 KV 合计约 26GB，并发 64+。
#   3. 验证器拆成服务：4 个 rank 各加载一份 3B 模型会把 24GB 卡撑爆。
#
# 用法：bash runs/scripts/run_v3_cw.sh
# 常用覆盖：MAX_STEPS=5 EXP=grpo_v3cw_smoke bash runs/scripts/run_v3_cw.sh   # 冒烟
set -e
source "$(cd "$(dirname "$0")" && pwd)/env_cw.sh"
cd "$ROOT"

EXP="${EXP:-grpo_lora_v3_cw}"
MAX_STEPS="${MAX_STEPS:-100}"
G="${G:-8}"
PROMPTS_PER_STEP="${PROMPTS_PER_STEP:-16}"
# per-device 保持 1：24GB 卡上策略权重 16.4GB，每多一条序列，logits(seq x 151936)
# 的 fp32 中间量就多约 2.5GB。全局 batch 靠 4 个进程放大，不靠单卡堆。
PER_DEV="${PER_DEV:-1}"

TOTAL=$(( PROMPTS_PER_STEP * G ))
if [ $(( TOTAL % (TRAIN_NPROC * PER_DEV) )) -ne 0 ]; then
  echo "!! 每步 $TOTAL 条无法被 (进程数 $TRAIN_NPROC x per_device $PER_DEV) 整除"; exit 1
fi
GRAD_ACC=$(( TOTAL / (TRAIN_NPROC * PER_DEV) ))
N_TRAIN=$(( PROMPTS_PER_STEP * MAX_STEPS ))

echo "=== v3_cw 配置 ==="
echo "  训练卡 $TRAIN_GPUS（$TRAIN_NPROC 进程，NUMA$TRAIN_NUMA） | 生成卡 $VLLM_GPUS（TP=$VLLM_TP DP=$VLLM_DP） | 验证器卡 $VERIFIER_GPU"
echo "  每步 $PROMPTS_PER_STEP 题 x G$G = $TOTAL 条 = ${TRAIN_NPROC}进程 x ${PER_DEV} x ${GRAD_ACC}累积"
echo "  $MAX_STEPS 步，共 $N_TRAIN 题"

kill_sessions v3cw_vllm v3cw_verifier ho_vllm
pkill -f "[G]RPO_stage_rl.py" 2>/dev/null || true
sleep 12

# ---------- 1. 验证器服务 ----------
echo "=== 启动验证器服务 (GPU $VERIFIER_GPU) ==="
tmux new-session -d -s v3cw_verifier \
  "cd $ROOT && export CUDA_VISIBLE_DEVICES=$VERIFIER_GPU && \
   $PY runs/scripts/verifier_server.py --verifier_path $VERIFIER --port $VERIFIER_PORT \
   > $LOGDIR/v3cw_verifier.log 2>&1"
wait_health "http://127.0.0.1:$VERIFIER_PORT/health" v3cw_verifier 60

# ---------- 2. 生成服务 ----------
# vllm 需要 conda 环境自己的 lib（ICU 与系统 libstdc++ 冲突）
VS="$ENVDIR/bin/trl vllm-serve"
VARGS="--model $MODEL --port $VLLM_PORT --gpu_memory_utilization 0.90 --max_model_len 4096"
VARGS="$VARGS --tensor_parallel_size $VLLM_TP"
# 下面几个开关不是所有 TRL 版本都有，先探测再传，免得一启动就因未知参数退出。
# 注意要写成 if：在 set -e 下，`a && b` 整体为假会直接终止脚本。
if [ "$VLLM_DP" != "1" ] && supports_flag "$VS" "--data_parallel_size"; then
  VARGS="$VARGS --data_parallel_size $VLLM_DP"
fi
if [ "$KV_DTYPE" != "auto" ] && supports_flag "$VS" "--kv_cache_dtype"; then
  VARGS="$VARGS --kv_cache_dtype $KV_DTYPE"
fi
if supports_flag "$VS" "--enable_prefix_caching"; then
  VARGS="$VARGS --enable_prefix_caching True"
fi

echo "=== 启动 vLLM 生成服务 (GPU $VLLM_GPUS) ==="
echo "    $VARGS"
tmux new-session -d -s v3cw_vllm \
  "cd $ROOT && export LD_LIBRARY_PATH=$ENVDIR/lib && export CUDA_VISIBLE_DEVICES=$VLLM_GPUS && \
   export NCCL_P2P_LEVEL=$NCCL_P2P_LEVEL NCCL_IB_DISABLE=$NCCL_IB_DISABLE && \
   $VS $VARGS > $LOGDIR/v3cw_vllm.log 2>&1"
wait_health "http://127.0.0.1:$VLLM_PORT/health/" v3cw_vllm 180
# 生成端的实际 KV 容量决定并发上限，出问题时第一个要看的就是这行
grep -iE "GPU KV cache size|maximum concurrency" "$LOGDIR/v3cw_vllm.log" | tail -3 || true

# ---------- 3. 训练 ----------
POOL_ARG=""
if [ -f "$POOL" ]; then
  POOL_ARG="--train_pool_path $POOL"
  echo "=== 使用难度预筛题池 $POOL ==="
else
  echo "!! 未找到预筛题池 $POOL，退回随机题池（先跑 runs/scripts/run_prefilter_cw.sh 效果更好）"
fi

export LD_LIBRARY_PATH="$ENVDIR/lib"
export CUDA_VISIBLE_DEVICES="$TRAIN_GPUS"

echo "=== 启动 $TRAIN_NPROC 卡训练 ==="
$(numa_prefix) "$ENVDIR/bin/accelerate" launch \
  --config_file configs/accelerate_multi_gpu.yaml \
  --num_processes "$TRAIN_NPROC" \
  GRPO_stage_rl.py \
  --model_path "$MODEL" \
  --verifier_path "$VERIFIER" \
  --verifier_url "$VERIFIER_URL" \
  --data_path "$DATA" $POOL_ARG \
  --experiment_name "$EXP" \
  --n_train "$N_TRAIN" --n_eval 500 \
  --num_generations "$G" --max_completion_length 2560 --concise_hint \
  --temperature 1.0 \
  --learning_rate "${LR:-5e-6}" --warmup_ratio 0.08 --min_lr 1e-7 --max_grad_norm 1.0 \
  --epsilon 0.15 --epsilon_high 0.25 \
  --std_threshold 0.01 \
  --adaptive_beta --beta 0.02 --kl_high 0.5 --beta_high 0.05 --kl_low 0.1 --beta_low 0.01 \
  --w_correct 10 --w_complete 1.5 --w_format 1 --w_length 0.5 \
  --correct_threshold 0.5 --length_budget_tokens 1600 \
  --per_device_train_batch_size "$PER_DEV" --gradient_accumulation_steps "$GRAD_ACC" \
  --dataloader_num_workers 2 \
  --max_steps "$MAX_STEPS" --save_steps "${SAVE_STEPS:-10}" --save_total_limit 12 \
  --use_vllm --vllm_mode server --vllm_server_port "$VLLM_PORT"

echo "=== V3CW_DONE ==="
# 训练结束后生成服务和验证器还占着卡，接着跑评测的话不用重启；否则：
#   tmux kill-session -t v3cw_vllm; tmux kill-session -t v3cw_verifier
#
# 【踩坑备忘】
# · 若 TRL 报 "global_batch_size must be divisible by num_generations"，说明这个版本
#   的检查是按 per_device x 进程数 算的：改成 PER_DEV=2（脚本会自动把累积步减半），
#   同时把 max_completion_length 降到 2048，否则 24GB 卡会 OOM。
# · 若训练卡 OOM：先降 --max_completion_length，再考虑把训练搬到 48GB 卡。
# · 若 vLLM 日志里的 maximum concurrency 低于 32：把 KV_DTYPE=fp8 打开，或提高 TP。
