#!/usr/bin/env bash
# 一次性的离线难度预筛：把除验证器卡以外的空闲卡全部拿来生成。
# 产物 $POOL 被 run_v3_cw.sh 自动使用，之后所有实验复用，不用重跑。
#
# 用法：bash runs/scripts/run_prefilter_cw.sh
# 先小规模看分布：N_CANDIDATES=800 bash runs/scripts/run_prefilter_cw.sh
set -e
source "$(cd "$(dirname "$0")" && pwd)/env_cw.sh"
cd "$ROOT"

# 3000 候选只筛出 858 道可用题（0/4 全错占 42.5%、4/4 全对占 28.9%，两档在 GRPO 里
# 优势恒为 0，留存率 28.6%）。v4 跑 300 优化步、num_iterations=2，即 150 个生成批次
# x 16 题 = 2400 道不同的题；12000 候选约出 3400 题，够跑完且不必重复。约 2.2 小时。
N_CANDIDATES="${N_CANDIDATES:-12000}"
K="${K:-4}"
IFS=',' read -r -a GPUS <<< "$GEN_GPUS"

echo "=== 预筛：$N_CANDIDATES 题 x k=$K，用 ${#GPUS[@]} 张卡生成（$GEN_GPUS），验证器在 GPU $VERIFIER_GPU ==="

SESS="pf_verifier"
for i in "${!GPUS[@]}"; do SESS="$SESS pf_gen$i"; done
kill_sessions $SESS
sleep 8

# ---------- 验证器 ----------
tmux new-session -d -s pf_verifier \
  "cd $ROOT && export CUDA_VISIBLE_DEVICES=$VERIFIER_GPU && \
   $PY runs/scripts/verifier_server.py --verifier_path $VERIFIER --port $VERIFIER_PORT \
   > $LOGDIR/pf_verifier.log 2>&1"
wait_health "http://127.0.0.1:$VERIFIER_PORT/health" pf_verifier 60

# ---------- 每张卡一个 vLLM 副本 ----------
# 预筛是纯离线批量生成，副本之间互不通信，DP 比 TP 划算（没有 all-reduce 开销）。
KVARG=""
if [ "$KV_DTYPE" != "auto" ]; then KVARG="--kv-cache-dtype $KV_DTYPE"; fi
URLS=""
for i in "${!GPUS[@]}"; do
  PORT=$(( EVAL_PORT + 100 + i ))
  tmux new-session -d -s "pf_gen$i" \
    "cd $ROOT && export LD_LIBRARY_PATH=$ENVDIR/lib && export CUDA_VISIBLE_DEVICES=${GPUS[$i]} && \
     $ENVDIR/bin/vllm serve $MODEL --served-model-name default --port $PORT \
     --gpu-memory-utilization 0.90 --max-model-len 4096 $KVARG \
     > $LOGDIR/pf_gen$i.log 2>&1"
  URLS="$URLS,http://127.0.0.1:$PORT/v1"
done
URLS="${URLS#,}"
for i in "${!GPUS[@]}"; do
  wait_health "http://127.0.0.1:$(( EVAL_PORT + 100 + i ))/v1/models" "pf_gen$i" 180
done

# ---------- 采样 + 打分 ----------
# 这四个参数必须与 run_v3_cw.sh 里的训练完全一致，否则 held-out 切分和题面都会错位
$PY runs/scripts/prefilter_difficulty.py \
  --model_path "$MODEL" \
  --data_path "$DATA" \
  --out "$POOL" \
  --base_urls "$URLS" \
  --verifier_url "$VERIFIER_URL" \
  --seed 42 --n_eval 500 --max_answer_len 120 --concise_hint \
  --n_candidates "$N_CANDIDATES" --k "$K" \
  --max_tokens 2560 --temperature 1.0 --top_p 1.0 --correct_threshold 0.5

kill_sessions $SESS
echo "=== PREFILTER_CW_DONE ==="
