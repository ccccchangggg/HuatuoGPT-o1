#!/usr/bin/env bash
# 多卡评测全部检查点：基座 + 每个 checkpoint-N + final，在 held-out 500 题上一次跑完。
# 关键在于不合并权重 —— vLLM 用 --enable-lora 一次装载基座，每个检查点注册成一个
# adapter 名字，评测时按名字切换。12 个检查点从"12 次合并+12 次装载"变成一次装载。
#
# 用法：EXP=grpo_lora_v3_cw bash runs/scripts/run_eval_cw.sh
set -e
source "$(cd "$(dirname "$0")" && pwd)/env_cw.sh"
cd "$ROOT"

EXP="${EXP:-grpo_lora_v3_cw}"
CKPT_DIR="${CKPT_DIR:-$ROOT/ckpts/grpo/$EXP}"
HELD_OUT="${HELD_OUT:-$ROOT/ckpts/grpo/held_out.json}"
OUT_DIR="${OUT_DIR:-$ROOT/eval_results/$EXP}"
IFS=',' read -r -a GPUS <<< "$GEN_GPUS"

[ -f "$HELD_OUT" ] || { echo "!! 找不到 $HELD_OUT（训练时由 --n_eval 生成）"; exit 1; }

# ---------- 收集检查点 ----------
LORA_ARGS=""
MODELS="default"     # default = 基座，作为对照
for d in $(ls -d "$CKPT_DIR"/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do
  [ -f "$d/adapter_config.json" ] || continue
  NAME="step$(basename "$d" | sed 's/checkpoint-//')"
  LORA_ARGS="$LORA_ARGS $NAME=$d"
  MODELS="$MODELS,$NAME"
done
if [ -f "$CKPT_DIR/final/adapter_config.json" ]; then
  LORA_ARGS="$LORA_ARGS final=$CKPT_DIR/final"
  MODELS="$MODELS,final"
fi
[ -n "$LORA_ARGS" ] || { echo "!! $CKPT_DIR 下没有找到任何 adapter"; exit 1; }
echo "=== 待评模型：$MODELS ==="

SESS="ev_verifier"
for i in "${!GPUS[@]}"; do SESS="$SESS ev_gen$i"; done
kill_sessions $SESS
sleep 8

# ---------- 验证器 ----------
tmux new-session -d -s ev_verifier \
  "cd $ROOT && export CUDA_VISIBLE_DEVICES=$VERIFIER_GPU && \
   $PY runs/scripts/verifier_server.py --verifier_path $VERIFIER --port $VERIFIER_PORT \
   > $LOGDIR/ev_verifier.log 2>&1"
wait_health "http://127.0.0.1:$VERIFIER_PORT/health" ev_verifier 60

# ---------- 每张卡一个副本，都注册全部 adapter ----------
KVARG=""
if [ "$KV_DTYPE" != "auto" ]; then KVARG="--kv-cache-dtype $KV_DTYPE"; fi
N_LORA=$(echo "$MODELS" | tr ',' '\n' | grep -c .)
URLS=""
for i in "${!GPUS[@]}"; do
  PORT=$(( EVAL_PORT + 200 + i ))
  tmux new-session -d -s "ev_gen$i" \
    "cd $ROOT && export LD_LIBRARY_PATH=$ENVDIR/lib && export CUDA_VISIBLE_DEVICES=${GPUS[$i]} && \
     $ENVDIR/bin/vllm serve $MODEL --served-model-name default --port $PORT \
     --gpu-memory-utilization 0.90 --max-model-len 4096 $KVARG \
     --enable-lora --max-lora-rank 16 --max-loras 1 --max-cpu-loras $N_LORA \
     --lora-modules$LORA_ARGS > $LOGDIR/ev_gen$i.log 2>&1"
  URLS="$URLS,http://127.0.0.1:$PORT/v1"
done
URLS="${URLS#,}"
for i in "${!GPUS[@]}"; do
  wait_health "http://127.0.0.1:$(( EVAL_PORT + 200 + i ))/v1/models" "ev_gen$i" 180
done

$PY runs/scripts/eval_checkpoints_cw.py \
  --model_path "$MODEL" \
  --held_out "$HELD_OUT" \
  --base_urls "$URLS" \
  --verifier_url "$VERIFIER_URL" \
  --models "$MODELS" \
  --out_dir "$OUT_DIR"

kill_sessions $SESS
echo "=== EVAL_CW_DONE，曲线数据在 $OUT_DIR/heldout_curve.json ==="
# 若这个 vLLM 版本不支持该模型的 LoRA（日志里报 unsupported lora / rank），
# 退回老办法：用 runs/scripts/run_heldout.sh 里的 merge_and_unload 片段逐个合并后再评。
