# v3_cw 的机器相关配置：换机器只改这一个文件。
# 用法：其余脚本开头都会 `source "$(dirname "$0")/env_cw.sh"`。
#
# 目标机型（2026-08 起使用）：
#   2x Xeon Silver 4510（24 物理核 / 48 线程，双路 NUMA），251GiB 内存
#   8x RTX 4090：GPU 2/3 为 48GB，其余 6 张 24GB；驱动 550.144.03 / CUDA 12.4
#   无 NVLink，PCIe Gen4 x16；GPU 0-3 挂 NUMA0，GPU 4-7 挂 NUMA1（跨 NUMA 走 UPI，慢）
#
# 默认按"7 卡布局"分工，GPU2 留给别人的任务：
#   训练 DP x4      -> GPU 4,5,6,7（同 NUMA1，24GB 同构）
#   vLLM 生成 TP=2  -> GPU 0,1
#   验证器服务      -> GPU 3（48GB）
# 为什么生成端必须 TP=2：Qwen3-8B bf16 权重 16.4GB，24GB 卡在 util 0.85 下只剩约
# 4GB 给 KV；而 Qwen3-8B 每 token 的 KV 是 36层 x 8头 x 128 x 2(K/V) x 2B ≈ 147KB，
# 4GB 只够 27k token —— 按 2.7k 长度算只能并发 10 条，生成会退化成串行。
# TP=2 后权重每卡 8.2GB，两卡 KV 合计约 26GB ≈ 180k token ≈ 并发 64+。

# ---------- 路径（换机器时改这里）----------
export ROOT="${ROOT:-/data4/DATA/chengwei/lc/HuatuoGPT-o1}"
export ENVDIR="${ENVDIR:-/data4/DATA/chengwei/lc/envs/grpo2}"
export LOGDIR="${LOGDIR:-/data4/DATA/chengwei/lc/logs}"
export PY="$ENVDIR/bin/python"
export MODEL="${MODEL:-$ROOT/models/Qwen3-8B}"
export VERIFIER="${VERIFIER:-$ROOT/models/medical_o1_verifier_3B}"
export DATA="${DATA:-$ROOT/datasets/medical-o1-verifiable-problem/medical_o1_verifiable_problem.json}"
export POOL="${POOL:-$ROOT/datasets/medical-o1-verifiable-problem/prefiltered_pool.json}"

# ---------- 卡的分工 ----------
export TRAIN_GPUS="${TRAIN_GPUS:-4,5,6,7}"
export VLLM_GPUS="${VLLM_GPUS:-0,1}"
export VERIFIER_GPU="${VERIFIER_GPU:-3}"
# 预筛/评测阶段没有训练进程，可以把除验证器外的卡全部拿来生成
export GEN_GPUS="${GEN_GPUS:-0,1,4,5,6,7}"
# 训练卡所在的 NUMA 节点（GPU 0-3 -> 0，GPU 4-7 -> 1）。绑核能避免跨 NUMA 取内存。
export TRAIN_NUMA="${TRAIN_NUMA:-1}"
export TRAIN_NPROC="${TRAIN_NPROC:-$(echo "$TRAIN_GPUS" | tr ',' '\n' | grep -c .)}"
export VLLM_TP="${VLLM_TP:-$(echo "$VLLM_GPUS" | tr ',' '\n' | grep -c .)}"

# GPU2 让路之后的最优布局（两张 48GB 专做生成，训练放满 6 张）：
#   TRAIN_GPUS=0,1,4,5,6,7 VLLM_GPUS=2,3 VLLM_TP=1 VLLM_DP=2 VERIFIER_GPU=3 TRAIN_NUMA=
export VLLM_DP="${VLLM_DP:-1}"

# ---------- 端口 ----------
export VLLM_PORT="${VLLM_PORT:-28036}"       # 训练期 TRL 的生成服务
export VERIFIER_PORT="${VERIFIER_PORT:-28040}"
export EVAL_PORT="${EVAL_PORT:-28037}"        # 评测/预筛用的 vllm serve
export VERIFIER_URL="http://127.0.0.1:$VERIFIER_PORT/score"

# ---------- 运行期环境 ----------
# 无 NVLink + 双路 NUMA：允许到 PCIe host bridge 为止的 P2P，禁止 NCCL 走跨 NUMA 的
# 慢路径去做 P2P（那比经主机内存中转还慢）。单机不需要 IB。
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-PHB}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
# 48 线程 / 24 物理核，训练进程绑在单个 NUMA 节点上（12 物理核）：每 rank 给 4 个线程，
# 再多就是超线程之间互相抢。
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-$(dirname "$ROOT")/.cache/huggingface}"
# Ada 支持 fp8 KV，能让 24GB 卡的 KV 容量翻倍。若 vLLM 报不支持就设成 auto。
export VLLM_CACHE_ROOT="/data4/DATA/chengwei/lc/.cache/vllm"
export WANDB_DIR="/data4/DATA/chengwei/lc/wandb_home"
export XDG_CACHE_HOME="/data4/DATA/chengwei/lc/.cache/xdg"
export TORCHINDUCTOR_CACHE_DIR="/data4/DATA/chengwei/lc/.cache/torchinductor"
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-}"
export KV_DTYPE="${KV_DTYPE:-auto}"

mkdir -p "$LOGDIR"

# ---------- 公共函数 ----------

# vllm / trl 各版本的命令行参数差别很大（--data_parallel_size、--kv_cache_dtype 都是
# 后来才加的）。先探测再传，避免在新机器上一启动就因为未知参数退出。
supports_flag () {  # supports_flag "<命令>" "--flag"
  eval "$1 --help" 2>&1 | grep -q -- "$2"
}

wait_health () {  # wait_health <url> <tmux-session> <最多等几个 5 秒>
  local url="$1" sess="$2" tries="${3:-120}"
  for i in $(seq 1 "$tries"); do
    if curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$url" | grep -qE '200|404'; then
      echo "  就绪：$url （等了 $((i*5)) 秒）"; return 0
    fi
    if ! tmux has-session -t "$sess" 2>/dev/null; then
      echo "!! $sess 已退出，最后 15 行日志："; tail -15 "$LOGDIR/$sess.log"; return 1
    fi
    sleep 5
  done
  echo "!! $sess 启动超时"; tail -15 "$LOGDIR/$sess.log"; return 1
}

kill_sessions () {
  for s in "$@"; do tmux kill-session -t "$s" 2>/dev/null || true; done
}

# 训练进程绑到训练卡所在的 NUMA 节点；没装 numactl 就原样执行。
numa_prefix () {
  if [ -n "$TRAIN_NUMA" ] && command -v numactl >/dev/null 2>&1; then
    echo "numactl --cpunodebind=$TRAIN_NUMA --membind=$TRAIN_NUMA"
  fi
}
