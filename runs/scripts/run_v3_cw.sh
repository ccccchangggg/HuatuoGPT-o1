#!/usr/bin/env bash
# GRPO v3_cw —— v3 的配方（分层奖励 + DAPO 动态采样 + Clip-Higher + 自适应 beta）
#                 + 4 卡数据并行训练 + 多卡 vLLM 生成 + 独立验证器服务。
#
# 【v4 修订，2026-08-19】第一轮 v3_cw（run 66xq0y33，100 步 / 5.01h）跑完的结论是：
# 策略根本没有移动。正确率回归斜率 -1.4e-4/步（t=-0.51，95% CI 跨零），KL 6.7e-4、
# 裁剪触发率恒为 0、熵与生成长度五项指标全部平直，与"完全没训练"无法区分。
# 根因是学习率而不是奖励设计：Σlr 仅 2.5e-4，权重相对位移上界约 0.1%。
# 本版的改动按影响排序：
#   P0  lr 5e-6 -> 3e-5，min_lr 1e-7 -> 1e-5，100 -> 300 步（Σlr 约 5e-3，×20）
#   P0  开启 --mask_truncated_completions，切断 clipped_ratio↔reward = -0.54 的污染
#   P1  长度层重配：w_length 0.5->0.15，预算 1600->2200，cap 6->2，think 6000->12000
#   P1  --beta 0：实测 KL 比阈值低两三个数量级，自适应机制第 2 步起就被钉死，
#       且 beta>0 每步要多跑一遍参考模型前向（步时 170s 里训练侧占 117s）
#   P2  --num_iterations 2：激活已配好的 Clip-Higher（1 时重要性比恒为 1，永不触发）
#   ——  --logging_steps 5：修 SwanLab 横坐标疏密不均（见 GRPO_stage_rl.py 内注释）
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

EXP="${EXP:-grpo_lora_v4_r2}"
# 300 步：16 题/步 x 300 = 4800 次抽题。100 步在 RL 里本来就偏小，而且 cosine
# 需要足够长度才不会一上来就衰减掉。
MAX_STEPS="${MAX_STEPS:-300}"
G="${G:-8}"
PROMPTS_PER_STEP="${PROMPTS_PER_STEP:-16}"
# 同一批 rollout 复用几次。>1 时 max_steps 是优化步数，生成批次只有它的 1/NUM_ITER，
# 真正消耗的题数要按这个折算——下面的题池检查用的是折算后的数。
NUM_ITER="${NUM_ITER:-2}"
# per-device 保持 1：24GB 卡上策略权重 16.4GB，每多一条序列，logits(seq x 151936)
# 的 fp32 中间量就多约 2.5GB。全局 batch 靠 4 个进程放大，不靠单卡堆。
PER_DEV="${PER_DEV:-1}"

TOTAL=$(( PROMPTS_PER_STEP * G ))
if [ $(( TOTAL % (TRAIN_NPROC * PER_DEV) )) -ne 0 ]; then
  echo "!! 每步 $TOTAL 条无法被 (进程数 $TRAIN_NPROC x per_device $PER_DEV) 整除"; exit 1
fi
GRAD_ACC=$(( TOTAL / (TRAIN_NPROC * PER_DEV) ))
# n_train 是训练集上界（GRPO_stage_rl.py 里 problems[:n_train]），给足即可；
# N_UNIQUE 才是这一轮实际会抽到的不同题数。
N_TRAIN=$(( PROMPTS_PER_STEP * MAX_STEPS ))
N_UNIQUE=$(( PROMPTS_PER_STEP * MAX_STEPS / NUM_ITER ))

echo "=== v3_cw 配置 ==="
echo "  训练卡 $TRAIN_GPUS（$TRAIN_NPROC 进程，NUMA$TRAIN_NUMA） | 生成卡 $VLLM_GPUS（TP=$VLLM_TP DP=$VLLM_DP） | 验证器卡 $VERIFIER_GPU"
echo "  每步 $PROMPTS_PER_STEP 题 x G$G = $TOTAL 条 = ${TRAIN_NPROC}进程 x ${PER_DEV} x ${GRAD_ACC}累积"
echo "  $MAX_STEPS 优化步 x num_iterations=$NUM_ITER -> $(( MAX_STEPS / NUM_ITER )) 个生成批次，实际用到 $N_UNIQUE 道不同的题"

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
VARGS="--model $MODEL --port $VLLM_PORT --gpu_memory_utilization 0.75 --max_model_len 4096"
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
  "cd $ROOT && export LD_LIBRARY_PATH=$ENVDIR/lib && export CUDA_VISIBLE_DEVICES=$VLLM_GPUS && export VLLM_HOST_IP=127.0.0.1 && \
   export NCCL_P2P_LEVEL=$NCCL_P2P_LEVEL NCCL_IB_DISABLE=$NCCL_IB_DISABLE && \
   $VS $VARGS > $LOGDIR/v3cw_vllm.log 2>&1"
wait_health "http://127.0.0.1:$VLLM_PORT/health/" v3cw_vllm 180
# 生成端的实际 KV 容量决定并发上限，出问题时第一个要看的就是这行
grep -iE "GPU KV cache size|maximum concurrency" "$LOGDIR/v3cw_vllm.log" | tail -3 || true

# ---------- 3. 训练 ----------
POOL_ARG=""
if [ -f "$POOL" ]; then
  POOL_ARG="--train_pool_path $POOL"
  # v3_cw 第一轮的题池只有 858 题，而 n_train=1600，实际在 858 题上跑了 1.9 个 epoch。
  POOL_N=$($PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$POOL" 2>/dev/null || echo 0)
  echo "=== 使用难度预筛题池 $POOL（$POOL_N 题）==="
  if [ "$POOL_N" -gt 0 ] && [ "$POOL_N" -lt "$N_UNIQUE" ]; then
    echo "!! 题池 $POOL_N 题 < 本轮需要的 $N_UNIQUE 题，会重复约 $(( N_UNIQUE / POOL_N + 1 )) 个 epoch。"
    echo "   建议先跑：N_CANDIDATES=12000 bash runs/scripts/run_prefilter_cw.sh"
  fi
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
  --learning_rate "${LR:-3e-5}" --warmup_ratio 0.08 --min_lr "${MIN_LR:-1e-5}" --max_grad_norm 1.0 \
  --epsilon 0.15 --epsilon_high 0.25 --num_iterations "$NUM_ITER" \
  --std_threshold 0.01 --mask_truncated_completions \
  --beta "${BETA:-0}" \
  --w_correct 10 --w_complete 1.5 --w_format 1 --w_length "${W_LENGTH:-0.15}" \
  --correct_threshold 0.5 \
  --length_budget_tokens 2200 --length_cap_units 2 --max_think_chars 12000 \
  --logging_steps 5 \
  --per_device_train_batch_size "$PER_DEV" --gradient_accumulation_steps "$GRAD_ACC" \
  --dataloader_num_workers 2 \
  --max_steps "$MAX_STEPS" --save_steps "${SAVE_STEPS:-25}" --save_total_limit 12 \
  --use_vllm --vllm_mode server --vllm_server_port "$VLLM_PORT"

echo "=== V3CW_DONE ==="
# 训练结束后生成服务和验证器还占着卡，接着跑评测的话不用重启；否则：
#   tmux kill-session -t v3cw_vllm; tmux kill-session -t v3cw_verifier
#
# 【这一轮要盯的四件事】把学习率抬了 20 倍，风险从"学不动"换成了"可能学崩"。
#   1. 熵：若跌破 0.35（v3_cw 全程约 0.52）立刻停——熵坍缩后模型只会复读。
#   2. 生成长度：若比起点掉超 30%，说明在靠"少写"骗长度分，停。
#   3. KL：目标是进入 5e-3 ~ 5e-2。仍停在 1e-3 量级说明 lr 还是不够。
#   4. clipped_ratio(裁剪触发率)：应当 > 0。恒为 0 说明 num_iterations 没生效。
#   前两条是熔断，后两条是"药到底有没有起效"的读数。
#
# 验收判据不要再用"格式相变"：Qwen3-8B 的 format_compliance 第 1 步就是 0.945，
# 已接近天花板，不会出现 v1 设想的那种相变。改用固定探针集上的 held-out 正确率：
#   bash runs/scripts/run_eval_cw.sh
#
# 【踩坑备忘】
# · 若 TRL 报 "global_batch_size must be divisible by num_generations"，说明这个版本
#   的检查是按 per_device x 进程数 算的：改成 PER_DEV=2（脚本会自动把累积步减半），
#   同时把 max_completion_length 降到 2048，否则 24GB 卡会 OOM。
# · 若训练卡 OOM：先降 --max_completion_length，再考虑把训练搬到 48GB 卡。
# · 若 vLLM 日志里的 maximum concurrency 低于 32：把 KV_DTYPE=fp8 打开，或提高 TP。
