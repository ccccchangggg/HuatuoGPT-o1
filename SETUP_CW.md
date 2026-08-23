# 新机器（8×RTX 4090）迁移与冒烟清单

配套 v3_cw 的一次性准备工作。脚本的机器相关配置全部集中在
[`runs/scripts/env_cw.sh`](runs/scripts/env_cw.sh)，迁移完只改那一个文件。

## 0. 这台机器的约束

| 项 | 配置 | 对我们的影响 |
|---|---|---|
| GPU | 8× RTX 4090，GPU 2/3 为 48G，其余 24G | 24G 卡放完 16.4G 权重只剩 7.6G，生成端必须 TP=2，训练端 per-device batch 只能是 1 |
| 驱动 | 550.144.03 / CUDA 12.4 | **仍然只能用 cu12x 的 wheel**；vllm ≥0.22 起转 CUDA 13、要求驱动 ≥580，所以版本组合与旧机完全相同 |
| 架构 | Ada Lovelace，SM 8.9 | 与旧机的 RTX 6000 Ada **同一个 SM 版本**，旧环境里编译好的算子/wheel 二进制兼容，可以直接搬 |
| 互联 | 无 NVLink，PCIe Gen4 x16 | NCCL 走 PCIe；TP 的逐层 all-reduce 代价明显，能用 DP 就不用 TP |
| NUMA | GPU 0–3 → NUMA0，GPU 4–7 → NUMA1 | 训练的 4 个进程放在同一 NUMA（默认 4,5,6,7）并用 numactl 绑核 |
| CPU | 24 物理核 / 48 线程 | 每 rank `OMP_NUM_THREADS=4` + `dataloader_num_workers=2`，避免超线程互抢 |
| GPU 2 | 被别人的 cohff 进程占用 | 默认布局绕开它；让路之后见 env_cw.sh 里的 8 卡布局注释 |

## 1. 环境搬迁

**首选：整目录 rsync，并保持绝对路径不变**（conda 环境里的 shebang 是绝对路径，换路径会大面积失效）。

```bash
# 在旧机上执行
rsync -a --info=progress2 /data/liuchang25/miniforge3/envs/grpo2/ \
  <新机>:/data/liuchang25/miniforge3/envs/grpo2/
```

**退路：重建**（版本必须钉死，这套组合是旧机上试出来的唯一可行解）

```bash
conda create -p /data/liuchang25/miniforge3/envs/grpo2 python=3.12 -y
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install vllm==0.19.1 trl==1.9.2 transformers==5.15.0 \
            peft accelerate datasets openai jinja2 swanlab wandb numactl
```

> `wandb` 必须在开跑前就装好 —— SwanLab 靠劫持 wandb 转发指标，缺了它实验页面建得出来但一个数值都收不到；而**训练途中再装会让 TRL 在存档时崩溃**。

## 2. 模型、数据、代码

```bash
# 模型与数据（.git/info/exclude 里排除了，不在仓库内）
rsync -a --info=progress2 /data/liuchang25/learn2026/HuatuoGPT-o1/models/ <新机>:$ROOT/models/
rsync -a --info=progress2 /data/liuchang25/learn2026/HuatuoGPT-o1/datasets/ <新机>:$ROOT/datasets/

# 代码
git clone -b feature/grpo-lora-v3cw https://github.com/ccccchangggg/HuatuoGPT-o1.git $ROOT
vim $ROOT/runs/scripts/env_cw.sh   # 只改最上面的路径段
```

## 3. 冒烟顺序（每步都有明确验收点，不要跳）

```bash
nvidia-smi topo -m          # 确认 0-3 与 4-7 分属两个 NUMA，跨组是 SYS
numactl --hardware          # 确认 node0/node1 的 CPU 划分与上表一致
$ENVDIR/bin/python -c "import torch;print(torch.__version__, torch.cuda.device_count())"
```

**① 验证器服务**

```bash
CUDA_VISIBLE_DEVICES=3 $ENVDIR/bin/python runs/scripts/verifier_server.py \
  --verifier_path $ROOT/models/medical_o1_verifier_3B --port 28040
# 另开一个终端
curl -s -X POST http://127.0.0.1:28040/score -H 'Content-Type: application/json' \
  -d '{"responses":["Parvovirus B19 infection"],"answers":["Parvovirus B19 infection"]}'
```
验收：返回的 `probs` 明显大于 0.5（同一答案原样回填应当接近 1）。

**② 5 步冒烟训练**

```bash
MAX_STEPS=5 SAVE_STEPS=5 EXP=grpo_v3cw_smoke bash runs/scripts/run_v3_cw.sh
```
验收四条，缺一条都不要往下跑：
- vLLM 日志里 `maximum concurrency` ≥ 32（低于这个值说明 KV 不够，打开 `KV_DTYPE=fp8` 或加 TP）
- 训练卡显存峰值 < 23G（`nvidia-smi -l 5` 看，超了就降 `--max_completion_length`）
- 每步日志里有 `dynamic_sampling/dropped_group_frac`，且**不恒为 0 或 1**
- `frac_reward_zero_std` 接近 0（说明组内有奖励差异，梯度信号存在）

**③ 小规模预筛**

```bash
N_CANDIDATES=800 bash runs/scripts/run_prefilter_cw.sh
```
验收：打印的答对数分布里 `0/4` + `4/4` 合计应在 50%~70%（与 v2 实测的 61% 同量级）。
若 `0/4` 超过 60%，说明题目整体偏难，把 `--max_tokens` 调大或降低 `--correct_threshold` 再看。

**④ 正式开跑**

```bash
bash runs/scripts/run_prefilter_cw.sh                     # 约 20~35 分钟，一次性
bash runs/scripts/run_v3_cw.sh                            # 100 步，约 4 小时
EXP=grpo_lora_v3_cw bash runs/scripts/run_eval_cw.sh      # 全检查点 held-out 曲线
TAG=v3cw_best MERGE_FROM=$ROOT/ckpts/grpo/grpo_lora_v3_cw/checkpoint-<最佳步> \
  bash runs/scripts/run_bench_cw.sh                       # 8381 题主评测
```

## 4. 故障对照

| 现象 | 原因 | 处理 |
|---|---|---|
| `libnvJitLink undefined symbol` | tmux 交互 shell 把系统 CUDA 注进了 `LD_LIBRARY_PATH` | 脚本里已统一 `export LD_LIBRARY_PATH=$ENVDIR/lib` 覆盖；手工跑时也照做 |
| 导入 vllm 报 ICU / libstdc++ 冲突 | conda 的 libstdc++ 与系统冲突 | 同上，指向环境自己的 lib |
| `global_batch_size must be divisible by num_generations` | 该 TRL 版本按 `per_device × 进程数` 检查 | `PER_DEV=2 bash runs/scripts/run_v3_cw.sh`（累积步会自动减半），并把 `--max_completion_length` 降到 2048 |
| 训练卡 OOM | 24G 卡上 logits 的 fp32 中间量 | 先降 `--max_completion_length`，再考虑把训练搬到 48G 卡 |
| 权重同步处 NCCL 断言失败 | TRL 传的 `accelerator.device` 无索引 | `patch_pynccl_device_index()` 已处理；确认它在主进程生效 |
| 生成极慢、`maximum concurrency` < 16 | KV 不够 | `KV_DTYPE=fp8`，或把生成端换到 48G 卡 |
| SwanLab 出现多条重复实验 | rank 门控失效 | 确认 `accelerate launch` 注入了 `RANK`，脚本按 `RANK==0` 建实验 |
