#!/usr/bin/env bash
# 5 个 benchmark 共 8381 题的主评测，多卡版。evaluation/eval.py 一行没改（历史结果才可比），
# 变的只是它连的那个端点：单卡 -> 多卡 data-parallel 的 vLLM。
#
# 评基座：            bash runs/scripts/run_bench_cw.sh
# 评某个 LoRA 检查点： TAG=v3cw_step40 MERGE_FROM=$ROOT/ckpts/grpo/grpo_lora_v3_cw/checkpoint-40 \
#                     bash runs/scripts/run_bench_cw.sh
# （主评测走 model="default" 这个写死的名字，没法用 adapter 热插，所以要先合并权重；
#   held-out 上的逐检查点评测用 run_eval_cw.sh，那条路不需要合并。）
set -e
source "$(cd "$(dirname "$0")" && pwd)/env_cw.sh"
cd "$ROOT"

TAG="${TAG:-base}"
MERGE_FROM="${MERGE_FROM:-}"
SERVE_MODEL="${SERVE_MODEL:-$MODEL}"
IFS=',' read -r -a GPUS <<< "$GEN_GPUS"
NGPU=${#GPUS[@]}

kill_sessions bench_vllm
sleep 5

if [ -n "$MERGE_FROM" ]; then
  SERVE_MODEL="$ROOT/models/Qwen3-8B-$TAG"
  if [ -d "$SERVE_MODEL" ]; then
    echo "=== 已存在合并权重 $SERVE_MODEL，跳过合并 ==="
  else
    echo "=== 合并 LoRA: $MERGE_FROM -> $SERVE_MODEL ==="
    export LD_LIBRARY_PATH="$ENVDIR/lib"
    ADAPTER="$MERGE_FROM" BASE="$MODEL" OUT="$SERVE_MODEL" $PY - <<'PYX'
import os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
B, A, O = os.environ['BASE'], os.environ['ADAPTER'], os.environ['OUT']
m = AutoModelForCausalLM.from_pretrained(B, dtype=torch.bfloat16, device_map='cpu')
m = PeftModel.from_pretrained(m, A).merge_and_unload()
m.save_pretrained(O, safe_serialization=True)
AutoTokenizer.from_pretrained(B).save_pretrained(O)
print('MERGED', O)
PYX
  fi
fi

# 优先 data-parallel：8B 模型在单卡就放得下，DP 是纯吞吐叠加，没有 TP 的逐层 all-reduce
# 开销（这台机器无 NVLink，TP 的通信代价尤其明显）。
VARGS="--served-model-name default --port $EVAL_PORT --gpu-memory-utilization 0.90 --max-model-len 8192"
if [ "$KV_DTYPE" != "auto" ]; then VARGS="$VARGS --kv-cache-dtype $KV_DTYPE"; fi
if supports_flag "$ENVDIR/bin/vllm serve" "--data-parallel-size"; then
  VARGS="$VARGS --data-parallel-size $NGPU"
  USE_GPUS="$GEN_GPUS"
else
  # 退路：TP 必须整除 KV 头数(8)，只能取 1/2/4/8，所以这里只用前 TP_FALLBACK 张卡
  TP="${TP_FALLBACK:-2}"
  VARGS="$VARGS --tensor-parallel-size $TP"
  USE_GPUS=$(printf '%s,' "${GPUS[@]:0:$TP}"); USE_GPUS="${USE_GPUS%,}"
  echo "!! 该 vLLM 不支持 --data-parallel-size，退回 TP=$TP（只用 $USE_GPUS）"
fi

echo "=== 启动评测服务：$SERVE_MODEL on GPU $USE_GPUS ==="
tmux new-session -d -s bench_vllm \
  "cd $ROOT && export LD_LIBRARY_PATH=$ENVDIR/lib && export CUDA_VISIBLE_DEVICES=$USE_GPUS && \
   export NCCL_P2P_LEVEL=$NCCL_P2P_LEVEL NCCL_IB_DISABLE=$NCCL_IB_DISABLE && \
   $ENVDIR/bin/vllm serve $SERVE_MODEL $VARGS > $LOGDIR/bench_vllm.log 2>&1"
wait_health "http://127.0.0.1:$EVAL_PORT/v1/models" bench_vllm 240

OUT_DIR="$ROOT/eval_results/bench_$TAG"
mkdir -p "$OUT_DIR"
cd "$OUT_DIR"   # eval.py 把结果 json 写在当前目录
$PY "$ROOT/evaluation/eval.py" \
  --model_name "$SERVE_MODEL" \
  --eval_file "$ROOT/evaluation/data/eval_data.json" \
  --port "$EVAL_PORT" \
  --strict_prompt \
  --max_new_tokens "${MAX_NEW_TOKENS:-4096}" \
  --batch_size "${BATCH_SIZE:-2048}"

kill_sessions bench_vllm
echo "=== BENCH_CW_DONE，结果在 $OUT_DIR ==="
