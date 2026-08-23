"""在 Qwen3 上做 GRPO + LoRA 强化学习，奖励来自医学验证器。

【与原项目 RL_stage2.py 的区别】
RL_stage2.py 用的是 PPO，且假设模型已经过 SFT、会输出 '## Final Response' 格式。
本脚本直接在 instruct 模型上训练，保留 Qwen3 原生的 <think> 推理：最终答案取
</think> 之后的内容，而不是找 '## Final Response' 标题。
这一点至关重要——未经 SFT 的 Qwen3 永远不会输出那个标题，若沿用原来的格式门控，
每条采样都会被判 0 分，组内奖励毫无差异 → 优势全为 0 → 梯度消失，而日志上看起来
一切正常，可能白跑几小时才发现。

【GRPO 相比 PPO 的好处】
PPO 需要额外训练一个价值网络(critic)来估计基线；GRPO 改为对同一道题采样一组
(G 条)回答，用组内奖励的均值/标准差做标准化来充当基线，因此不需要价值网络。
在显存紧张的机器上这是决定性的优势——本项目 PPO 要同时放 4 个模型，GRPO 只需 2 个。

【整体流程】
一步训练 = 取若干道题 → vLLM 为每道题生成 G 条回答 → 验证器给每条打分 →
组内标准化得到优势 → 更新 LoRA 参数（同时用 KL 惩罚约束别偏离原模型太远）

【单卡 / 多卡】
单卡跑法不变（直接 python 本脚本，验证器用 --verifier_device 放另一张卡）。
多卡走 accelerate launch，需要额外两件事，见 runs/scripts/run_v3_cw.sh：
  · --verifier_url 指向独立的验证器服务，避免每个 rank 各加载一份 3B 模型；
  · 动态采样的分组判定改在 gather 后的全局序上做（本地切片会把组切碎，见下面注释）。
"""
import argparse
import dataclasses
import json
import os
import random
import re

import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForSequenceClassification, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

# accelerate / torchrun 会给每个进程注入 RANK。多卡下"建实验、落盘、打印"这三件事
# 必须只做一次，否则 SwanLab 会多出 N-1 条重复实验、held_out.json 被并发覆写。
IS_MAIN = int(os.environ.get('RANK', '0')) == 0


def log_main(*a):
    if IS_MAIN:
        print(*a, flush=True)


_GRPO_FIELDS = {f.name for f in dataclasses.fields(GRPOConfig)}


def only_supported(**kw):
    """只把当前 TRL 版本认识的字段传给 GRPOConfig。

    各版本 GRPOConfig 的字段差别很大（mask_truncated_completions 是 0.18 才加的），
    传一个不认识的键会直接 TypeError。脚本里其余地方对 vllm/trl 的命令行参数也是
    先探测再传（见 env_cw.sh 的 supports_flag），这里沿用同一个思路——不能让一次
    五小时的训练卡在启动阶段的一个关键字上。
    """
    missing = sorted(k for k in kw if k not in _GRPO_FIELDS)
    if missing:
        log_main(f'[warn] 当前 TRL 的 GRPOConfig 不支持 {missing}，已跳过；'
                 f'请确认版本（本配方在 trl 1.9.2 上验证）')
    return {k: v for k, v in kw.items() if k in _GRPO_FIELDS}

# 官方 medical_o1_verifier_3B 的输入模板（与原项目 ppo_utils 中的写法保持一致）。
# 验证器是个二分类模型：把"模型回答"和"标准答案"填进这个模板，它输出两个 logit，
# 第 1 类的概率就代表"这个回答与标准答案一致"的置信度。
VERIFIER_PROMPT = """<Model Response>
{}
</Model Response>

<Reference Answer>
{}
</Reference Answer>

Your task is to evaluate the model response by comparing it to the reference answer. If the model response is correct and aligns with the reference answer, output "True" . If it is incorrect or fails to select the correct option (if options are provided), output "False" . {}"""


def patch_pynccl_device_index():
    """修复 TRL 与 vLLM 之间的一个设备索引 bug（不打这个补丁训练起不来）。

    训练进程和 vLLM 服务之间要建 NCCL 通信通道来同步权重。vLLM 会把收到的 device
    对象存下来，之后断言"自己分配的张量所在设备 == 这个对象"。而 TRL 传的是
    accelerator.device，单进程场景下它是不带索引的 'cuda'，vLLM 自己分配的张量却在
    'cuda:0' 上，两者不相等 → 断言失败 → 权重同步在第一步之前就崩溃。
    这里把无索引的 'cuda' 补成 'cuda:当前设备号' 即可。
    """
    from vllm.distributed.device_communicators import pynccl

    original = pynccl.PyNcclCommunicator.__init__

    def with_device_index(self, group, device, *args, **kwargs):
        if isinstance(device, torch.device) and device.type == 'cuda' and device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        return original(self, group, device, *args, **kwargs)

    pynccl.PyNcclCommunicator.__init__ = with_device_index


def extract_final_answer(text):
    """从模型输出里取出"最终答案"部分，交给验证器打分。

    Qwen3 原生格式是 <think>推理过程</think>最终回答，所以取闭合标签之后的内容。
    """
    if '</think>' in text:
        return text.split('</think>')[-1].strip()
    # 没有 think 块说明模型直接作答（或推理被长度上限截断），整段拿去评判。
    return text.strip()


# 近半数采样撞上长度上限后被截断打分，截断率与奖励的相关系数达 -0.543 —— 奖励里
# 混进了"有没有写完"的信号。除了放宽长度上限，也直接要求模型把推理写得紧凑些。
CONCISE_HINT = '\n\nKeep your reasoning focused and concise, then give your final answer.'


def load_problems(path, max_answer_len, seed, concise_hint=False):
    """读取 medical-o1-verifiable-problem，转成 TRL 要的数据格式。

    这份数据每条是 {开放式可验证问题, 标准答案}，标准答案是短实体
    （如 "Parvovirus B19 infection"），天然适合做"可验证奖励"。
    返回的每条数据里：
      prompt —— 对话格式，TRL 会自动套用 Qwen3 的 chat template
      answer —— 会作为关键字参数传给奖励函数（TRL 把数据集的额外列透传过去）
    """
    with open(path) as f:
        data = json.load(f)
    kept = []
    for da in data:
        q = da.get('Open-ended Verifiable Question', '')
        a = da.get('Ground-True Answer', '')
        # 标准答案过长或为空时，验证器的判断会变成噪声，这类样本直接丢弃。
        if not q or not a or len(a) > max_answer_len:
            continue
        if concise_hint:
            q = q + CONCISE_HINT
        kept.append({'prompt': [{'role': 'user', 'content': q}], 'answer': a})
    random.Random(seed).shuffle(kept)
    log_main(f'problems: {len(data)} -> {len(kept)} after filtering')
    return kept


def completion_texts(completions):
    """TRL 传入的是对话格式（每条为消息列表），取出纯文本。"""
    return [c[0]['content'] if isinstance(c, (list, tuple)) else c for c in completions]


def split_think(text):
    """拆成 (推理段, 最终答案)。没有闭合 think 标签时推理段为空。"""
    if '</think>' in text:
        head, _, tail = text.partition('</think>')
        return head.replace('<think>', '').strip(), tail.strip()
    return '', text.strip()


# 实测发现验证器对"正确的废话"很宽容：一条没点名病原体、只说"可能是某种病毒"
# 的回答拿到了 0.95 分。这些限定词用来度量答案的模糊程度，密度过高即扣分。
HEDGE_WORDS = ('possibly', 'perhaps', 'maybe', 'might be', 'could be', 'may be',
               'i am not sure', 'not certain', 'unclear', 'hard to say',
               'consult a', 'see a doctor', 'seek medical', 'it depends')


def build_correctness_fn(verifier, verifier_tok, threshold, max_len):
    """第一层：答案正确性。返回 0/1，实际分值由 reward_weights 决定。

    用阈值判定而非直接取概率：验证器输出高度饱和（实测 44.8% 落在 <0.25、
    41% 落在 >0.85，中间地带仅 14%），连续值并不比阈值细腻；
    而阈值调高一点可以挡掉部分"沾边但没答到点上"的回答。
    """
    device = next(verifier.parameters()).device

    def answer_correctness(completions, answer, **kwargs):
        finals = [split_think(t)[1] for t in completion_texts(completions)]
        batch = [
            VERIFIER_PROMPT.format(f if f else 'I do not know the answer.', gt, verifier_tok.eos_token)
            for f, gt in zip(finals, answer)
        ]
        enc = verifier_tok(
            batch, return_tensors='pt', add_special_tokens=False,
            max_length=max_len, padding=True, truncation=True,
        ).to(device)
        with torch.no_grad():
            probs = F.softmax(verifier(**enc).logits, dim=-1)[:, 1]
        return [1.0 if float(p) > threshold else 0.0 for p in probs]

    return answer_correctness


def build_remote_correctness_fn(url, threshold, timeout=900, retries=3):
    """同一层奖励，但打分交给独立的验证器服务（见 runs/scripts/verifier_server.py）。

    多卡训练时每个 rank 都会执行奖励函数，若在进程内加载验证器就是 N x 6GB —— 24GB
    的卡上放完 16.4GB 的策略权重后根本放不下第二个模型。做成服务还有两个附带好处：
    只占一张卡的显存、以及所有 rank 的请求能在服务端按长度排序凑大 batch。

    这里刻意让失败直接抛异常而不是返回 0 分：静默的全 0 奖励会让优势恒为 0、
    梯度消失，而日志上一切正常 —— 正是本项目 v1 踩过的那类坑。
    """
    import urllib.error
    import urllib.request

    def answer_correctness(completions, answer, **kwargs):
        finals = [split_think(t)[1] or 'I do not know the answer.'
                  for t in completion_texts(completions)]
        payload = json.dumps({'responses': finals, 'answers': list(answer)}).encode()
        last = None
        for _ in range(retries):
            try:
                req = urllib.request.Request(
                    url, data=payload, headers={'Content-Type': 'application/json'})
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    probs = json.loads(r.read().decode())['probs']
                return [1.0 if float(p) > threshold else 0.0 for p in probs]
            except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
                last = e
        raise RuntimeError(f'verifier service {url} unreachable: {last}')

    return answer_correctness


def build_completeness_fn(min_think_chars, max_think_chars):
    """第二层：推理质量，三个等权子项，返回 0~1。

    刻意避开"数步骤词/数句子"这类做法——任何可数的表面特征都会在几十步内
    退化成模板填充。这里三项都要么是结构事实，要么直接针对已知的 hack 路径。
    """

    def reasoning_completeness(completions, **kwargs):
        out = []
        for text in completion_texts(completions):
            think, final = split_think(text)
            score = 0.0
            # (1) 结构完整：推理有始有终，且后面确实给出了答案
            if think and final:
                score += 1 / 3
            # (2) 推理充分：长度落在合理区间。过短说明跳步，过长多是绕圈子
            if min_think_chars <= len(think) <= max_think_chars:
                score += 1 / 3
            # (3) 答案明确：模糊限定词不超过一个，避免"正确的废话"拿高分
            if final:
                low = final.lower()
                if sum(low.count(w) for w in HEDGE_WORDS) <= 1:
                    score += 1 / 3
            out.append(score)
        return out

    return reasoning_completeness


def format_compliance(completions, **kwargs):
    """第三层：格式规范。返回 0/1。"""
    out = []
    for text in completion_texts(completions):
        think, final = split_think(text)
        # 恰好一对 think 标签、推理非空、答案非空
        ok = text.count('</think>') == 1 and bool(think) and bool(final)
        out.append(1.0 if ok else 0.0)
    return out


def build_length_penalty_fn(tokenizer, budget_tokens, per_tokens, cap_units):
    """第四层：长度惩罚。超出预算后每 per_tokens 个 token 扣 1 个单位，负值。

    实际扣分 = 单位数 × 该项的 reward_weight。设上限是为了避免个别超长样本
    产生极端负值，把整组的标准化优势压垮。
    """

    def length_penalty(completions, **kwargs):
        out = []
        for text in completion_texts(completions):
            n = len(tokenizer.encode(text, add_special_tokens=False))
            over = max(0, n - budget_tokens)
            out.append(-min(over / per_tokens, cap_units))
        return out

    return length_penalty


class RewardTap:
    """在奖励函数外面套一层，把每层的原始打分记下来。

    TRL 的评分函数只返回标准化后的 advantages，拿不到原始奖励，
    而动态采样要按组内原始方差决定丢弃与否，所以必须自己截留一份。
    保留 __name__ 是因为 TRL 用它给指标命名（rewards/<函数名>/mean）。
    """

    def __init__(self):
        self.buffer = []

    def wrap(self, fn, weight):
        def wrapped(*args, **kwargs):
            scores = fn(*args, **kwargs)
            self.buffer.append((weight, list(scores)))
            return scores
        wrapped.__name__ = getattr(fn, '__name__', 'reward')
        return wrapped

    def pop_weighted_total(self):
        """取出本批次的加权总奖励，并清空缓冲。"""
        if not self.buffer:
            return None
        n = len(self.buffer[0][1])
        total = [0.0] * n
        for weight, scores in self.buffer:
            if len(scores) != n:
                self.buffer.clear()
                return None
            for i, v in enumerate(scores):
                total[i] += weight * v
        self.buffer.clear()
        return total


class DynamicSamplingGRPOTrainer(GRPOTrainer):
    """DAPO 的动态采样：组内奖励方差过小的组不参与回传。

    方差趋近 0 的组有两种：全对和全错。它们的优势恒为 0，白占算力
    （v2 实测占 60.6%）。更麻烦的是方差极小但非 0 的组——TRL 的优势要除以
    (std + 1e-4)，std 很小时会把噪声级的差异放大成巨大的优势，是有害信号。
    这里把这两类组的优势直接置零，等价于把它们排除出本次反向传播。
    """

    def __init__(self, *args, reward_tap=None, std_threshold=0.01, **kwargs):
        self._tap = reward_tap
        self._std_threshold = std_threshold
        self._dropped_frac = 0.0
        super().__init__(*args, **kwargs)

    def _generate_and_score_completions(self, inputs):
        output = super()._generate_and_score_completions(inputs)
        advantages = output.get('advantages')
        totals = self._tap.pop_weighted_total() if self._tap else None
        if advantages is None or totals is None:
            return output

        n_local = advantages.numel()
        if len(totals) != n_local:
            return output

        # 【多卡下这里必须先拼回全局序】TRL 的奖励函数只在本 rank 的切片上执行，
        # 而分组(每 G 条一组)定义在 gather 之后的全局序上。本地切片长度不是 G 的
        # 整数倍时（例如每步 48 条分给 4 个进程，每个 12 条而 G=8），组会跨 rank 断开，
        # 旧写法只能整段跳过 —— 动态采样静默失效，dropped_group_frac 恒为 0.00，
        # 看起来像"没有退化组"，实际是这个功能根本没跑。
        # 拼回全局还有个附带好处：dropped_group_frac 变成全局统计量，而不是各报各的。
        local = torch.tensor(totals, dtype=torch.float32, device=advantages.device)
        rewards = self.accelerator.gather(local) if self.accelerator.num_processes > 1 else local

        g = self.num_generations
        if rewards.numel() % g:
            return output

        drop = rewards.view(-1, g).std(dim=1, unbiased=False) < self._std_threshold
        self._dropped_frac = drop.float().mean().item()
        if drop.any():
            keep = (~drop).to(advantages.dtype).repeat_interleave(g)
            # gather 按 rank 顺序拼接，且各 rank 切片等长，所以按本 rank 的偏移切回去。
            start = self.accelerator.process_index * n_local
            output['advantages'] = advantages * keep[start:start + n_local].to(advantages.device)
        return output

    def log(self, logs, *args, **kwargs):
        logs['dynamic_sampling/dropped_group_frac'] = self._dropped_frac
        logs['dynamic_sampling/beta'] = float(self.beta)
        return super().log(logs, *args, **kwargs)


class AdaptiveBetaCallback(TrainerCallback):
    """按 KL 实测值调整惩罚系数：偏离过大就收紧，过小就放开探索空间。

    多卡下这个回调在每个 rank 上都会触发，但 logs['kl'] 是 TRL 用 gather_for_metrics
    归约过的，各 rank 数值一致 —— 所以 beta 会在所有 rank 上同步走到同一档，
    不需要额外的广播。若哪天 TRL 改成只在主进程填这个字段，这里就必须加广播。
    """

    def __init__(self, trainer, high_kl, high_beta, low_kl, low_beta):
        self.trainer = trainer
        self.high_kl, self.high_beta = high_kl, high_beta
        self.low_kl, self.low_beta = low_kl, low_beta

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or 'kl' not in logs:
            return
        try:
            kl = float(logs['kl'])
        except (TypeError, ValueError):
            return
        if kl > self.high_kl:
            target = self.high_beta
        elif kl < self.low_kl:
            target = self.low_beta
        else:
            return
        if target != self.trainer.beta:
            print('[adaptive beta] KL=%.4g -> beta %.4g => %.4g' % (kl, self.trainer.beta, target), flush=True)
            self.trainer.beta = target
            self.trainer.args.beta = target


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True)
    p.add_argument('--verifier_path', required=True)
    p.add_argument('--data_path', required=True)
    p.add_argument('--output_dir', default='./ckpts/grpo')
    p.add_argument('--experiment_name', default='grpo_lora_p0')
    p.add_argument('--swanlab_project', default='HuatuoGPT-o1-Qwen3')
    # ---------- 数据 ----------
    p.add_argument('--n_train', default=100, type=int)
    # 留出一批训练中完全不用的题目。GRPO 很容易 reward hacking（学会骗验证器而非
    # 真的答对），必须靠这批题验证：训练奖励涨、留出集也涨才是真学到了。
    p.add_argument('--n_eval', default=0, type=int, help='held-out problems reserved from training')
    # 难度预筛的产物（runs/scripts/prefilter_difficulty.py 生成）。给了它就用它当训练题池，
    # held-out 切分仍然按 --data_path + --seed 决定，两边口径必须一致才不会泄漏。
    p.add_argument('--train_pool_path', default='', help='pre-filtered training pool (json from prefilter_difficulty.py)')
    p.add_argument('--max_answer_len', default=120, type=int)
    p.add_argument('--seed', default=42, type=int)
    # ---------- LoRA ----------
    # 秩比 SFT 阶段（r=32）小：RL 的更新方向噪声大，容量太大更容易训崩、也更容易
    # 学会钻奖励模型的空子。
    p.add_argument('--lora_r', default=16, type=int)
    p.add_argument('--lora_alpha', default=32, type=int)
    p.add_argument('--lora_target_modules', default='q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj')
    # RL 学习率要比 SFT 低，但别低过头。v1(5e-6/200步) 与 v3_cw(5e-6 cosine→1e-7/100步)
    # 两轮都把策略冻住了：v3_cw 全程学习预算 Σlr 只有 2.5e-4，经 LoRA 的 ΔW=(α/r)·B·A
    # 折算，权重相对位移上界约 0.1%；实测 KL 6.7e-4、裁剪触发率恒为 0、熵与生成长度
    # 纹丝不动，正确率回归斜率 −1.4e-4/步 (t=−0.51)，与"完全没训练"无法区分。
    # 关键在于 5e-6 是全参数 RL 的量级，而 LoRA 只训练 0.5% 的参数——通行做法是取
    # 全参最优值的约 10 倍。3e-5 把 Σlr 提到约 5e-3(×20)，是能离开冻结区的量级。
    p.add_argument('--learning_rate', default=2e-5, type=float)
    # 首轮第 29 步出现过 grad_norm 24620 / KL 6559 的单步爆炸，加裁剪兜底。
    p.add_argument('--max_grad_norm', default=1.0, type=float)
    p.add_argument('--concise_hint', action='store_true', help='要求模型紧凑推理，降低截断率')
    # ---------- GRPO ----------
    # 每道题采样几条。GRPO 用组内奖励的差异算优势，太小（<4）优势估计噪声大。
    p.add_argument('--num_generations', default=8, type=int)
    p.add_argument('--max_completion_length', default=2048, type=int)
    # 温度必须够高：组内 G 条回答如果几乎一样，奖励标准差为 0，优势全为 0，学不到东西。
    # 训练日志里的 frac_reward_zero_std 就是监控这件事的指标，应当接近 0。
    p.add_argument('--temperature', default=1.0, type=float)
    # KL 惩罚系数初值，约束新策略别偏离原始 Qwen3 太远。开启自适应后会被动态调整。
    p.add_argument('--beta', default=0.02, type=float)
    # DAPO Clip-Higher：上下界解耦。上界放宽给低概率 token 更多上升空间（缓解熵坍缩），
    # 下界收紧限制单步下压幅度。注意这个裁剪作用于新旧策略的概率比，不是直接裁 KL。
    p.add_argument('--epsilon', default=0.15, type=float, help='负向(下界)裁剪')
    p.add_argument('--epsilon_high', default=0.25, type=float, help='正向(上界)裁剪')
    # 同一批 rollout 复用几次。必须 >1，Clip-Higher 才有意义：num_iterations=1 时
    # 采样策略与更新策略是同一个，重要性比恒等于 1，epsilon/epsilon_high 永远不触发
    # ——v3_cw 全程 clipped_ratio 恒为 0 就是这个原因。顺带摊薄生成开销。
    p.add_argument('--num_iterations', default=1, type=int)
    # DAPO Overlong Filtering：把因超长而被截断的样本排除出损失。
    # 不开启时，被截断的样本会同时丢掉正确性、格式、完整性并吃满长度罚，单条约 -13 分
    # 的摆动纯粹是"写没写完"的产物；v1/v3_cw 实测 clipped_ratio↔reward 相关 -0.54。
    p.add_argument('--mask_truncated_completions', action='store_true')
    # 动态采样：组内奖励方差低于此值的组不参与回传
    p.add_argument('--std_threshold', default=0.01, type=float)
    # 自适应 beta：按 KL 实测值在两档之间切换
    p.add_argument('--adaptive_beta', action='store_true')
    p.add_argument('--kl_high', default=0.5, type=float)
    p.add_argument('--beta_high', default=0.05, type=float)
    p.add_argument('--kl_low', default=0.1, type=float)
    p.add_argument('--beta_low', default=0.01, type=float)
    # 学习率调度：warmup 爬到峰值后 cosine 衰减到 min_lr
    p.add_argument('--warmup_ratio', default=0.08, type=float, help='预热步数占总步数比例(建议 5%~10%)')
    # 别把 min_lr 设得太低：v3_cw 的 1e-7 让 cosine 在 100 步内衰减到近零，
    # 有 44 步低于 3e-6、27 步低于 1e-6，末段基本在空转。取峰值的 1/3 左右。
    p.add_argument('--min_lr', default=1e-7, type=float)
    # 24GB 卡上策略权重已占 16.4GB，per-device batch 每加 1，logits(seq x 151936)
    # 的 fp32 中间量就多约 2.5GB —— 多卡请保持 1，靠 num_processes 放大全局 batch。
    p.add_argument('--per_device_train_batch_size', default=4, type=int)
    p.add_argument('--dataloader_num_workers', default=2, type=int)
    p.add_argument('--loss_type', default='', help='TRL loss_type; 留空用 TRL 默认值(便于与 v3 对齐)')
    p.add_argument('--gradient_accumulation_steps', default=4, type=int)
    p.add_argument('--max_steps', default=20, type=int)
    p.add_argument('--save_steps', default=25, type=int, help='frequent enough that a crash costs one interval, not the run')
    # 不要设成 1。TRL 记 completions 表用的是不带 step= 的 wandb.log()，而
    # transformers 的 WandbCallback 记标量用 wandb.log(logs, step=global_step)：
    # 两种调用混在一起会把内部步计数器推到 global_step 前面，后续带 step= 的标量日志
    # 因不再单调递增而被丢弃——表现就是 SwanLab 上曲线缺点、横坐标疏密不均。
    p.add_argument('--logging_steps', default=5, type=int)
    p.add_argument('--save_total_limit', default=3, type=int)
    # ---------- 分层奖励 ----------
    # 注意：GRPO 会做组内标准化(scale_rewards='group')，所以绝对分值无意义，
    # 起作用的是各层之间的相对权重。四层分别记录到 rewards/<函数名>/mean，
    # 训练中可实时观察是哪一层在推动总奖励上涨 —— 若正确性不动而其余在涨，
    # 就是 reward hacking 的直接证据。
    p.add_argument('--w_correct', default=10.0, type=float, help='答案正确性权重')
    p.add_argument('--w_complete', default=5.0, type=float, help='推理质量权重(建议先设 0~2 观察)')
    p.add_argument('--w_format', default=1.0, type=float, help='格式规范权重')
    # w_length 看着小，实际不小：原始惩罚跨度是 0 ~ -cap_units，×0.5 之后它在 v3_cw 里
    # 是仅次于正确性的第二大奖励来源(标准差贡献 1.11)，比"推理质量+格式"之和还大 1.7 倍。
    # 长度项应当是防坍缩的护栏，不该成为一个独立的梯度方向。
    p.add_argument('--w_length', default=0.5, type=float, help='长度惩罚权重(每超 per_tokens 扣这么多)')
    p.add_argument('--correct_threshold', default=0.5, type=float,
                   help='验证器概率超过它才算答对；调高可挡掉"沾边但没答到点上"的回答')
    p.add_argument('--min_think_chars', default=200, type=int)
    p.add_argument('--max_think_chars', default=6000, type=int)
    # 预算与 max_think_chars 都必须离长度分布的中位数远一点。v3_cw 的 1600 正好卡在
    # 实测均值 1280 token 的上方不远处，成了工作点正中的硬悬崖：生成长度与
    # reasoning_completeness 相关 -0.926、与 format_compliance 相关 -0.758，
    # 也就是说这三层其实都在回答同一个问题——"有没有被截断"。
    p.add_argument('--length_budget_tokens', default=1600, type=int, help='不扣分的长度预算')
    p.add_argument('--length_per_tokens', default=100, type=int, help='每超这么多 token 扣一个单位')
    p.add_argument('--length_cap_units', default=6.0, type=float, help='惩罚单位上限，防极端值压垮整组')
    # 验证器要放在训练卡之外：损失计算里 151k 词表的 logits 张量极占显存，
    # 同卡再塞一个 6GB 模型会在 entropy 计算处 OOM。
    p.add_argument('--verifier_device', default='cuda:1')
    # 给了 URL 就走独立验证器服务，训练进程一份模型都不加载（多卡必用）。
    p.add_argument('--verifier_url', default='', help='verifier service endpoint, e.g. http://127.0.0.1:28040/score')
    # 不显式指定的话策略可能被加载成 fp32，光权重就吃 32GB。
    p.add_argument('--model_dtype', default='bfloat16', help='policy dtype; fp32 doubles an already tight budget')
    p.add_argument('--use_vllm', action='store_true')
    # TRL 默认是 'colocate'，会在训练进程内部再起一个 vLLM 抢显存；
    # 'server' 模式则连接外部独立启动的 vLLM 服务（本项目跑在另一张卡上）。
    p.add_argument('--vllm_mode', default='server')
    p.add_argument('--vllm_server_port', default=28036, type=int)
    args = p.parse_args()

    # SwanLab 通过劫持 wandb 的日志调用来转发指标，所以环境里必须装 wandb，
    # 否则实验页面能建出来但一个数值都收不到。
    # report_to 必须在所有 rank 上取同一个值（Trainer 会校验各进程的参数一致性），
    # 但 init 只能做一次 —— HF 的 WandbCallback 本身只在主进程真正写数据。
    try:
        import swanlab
        if IS_MAIN:
            swanlab.init(project=args.swanlab_project, workspace="LiuC", experiment_name=args.experiment_name,
                         config=vars(args))
            swanlab.sync_wandb()
        report_to = 'wandb'
    except Exception as e:
        log_main(f'swanlab unavailable, metrics stay local: {e}')
        report_to = 'none'

    problems = load_problems(args.data_path, args.max_answer_len, args.seed, args.concise_hint)
    # 先切走留出集，再从剩下的取训练集，确保两者绝不重叠。
    held_out, problems = problems[:args.n_eval], problems[args.n_eval:]
    if held_out and IS_MAIN:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, 'held_out.json'), 'w') as f:
            json.dump(held_out, f, ensure_ascii=False)
        log_main(f'held out {len(held_out)} problems for eval')

    if args.train_pool_path:
        # 预筛题池是另一个进程、另一次采样的产物，不能假定它已经排除了 held-out：
        # 这里按题面文本再兜一次底，泄漏一次就毁掉整轮评测的可信度。
        with open(args.train_pool_path) as f:
            pool = json.load(f)
        banned = {h['prompt'][0]['content'] for h in held_out}
        problems = [{'prompt': p['prompt'], 'answer': p['answer']}
                    for p in pool if p['prompt'][0]['content'] not in banned]
        log_main(f'train pool: {args.train_pool_path} -> {len(problems)} usable '
                 f'({len(pool) - len(problems)} dropped as held-out)')
        if len(problems) < args.n_train:
            log_main(f'!! pool ({len(problems)}) < n_train ({args.n_train}), 训练会提前把题用完并重复采样')
    train_dataset = Dataset.from_list(problems[:args.n_train])

    if args.verifier_url:
        log_main(f'using verifier service at {args.verifier_url}')
        correctness_fn = build_remote_correctness_fn(args.verifier_url, args.correct_threshold)
    else:
        log_main('loading verifier...')
        # num_labels=2 —— 验证器是"正确/错误"二分类模型，不是生成模型。
        verifier = AutoModelForSequenceClassification.from_pretrained(
            args.verifier_path, num_labels=2, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        ).eval().to(args.verifier_device)
        verifier_tok = AutoTokenizer.from_pretrained(args.verifier_path)
        # 验证器要按 batch 推理，必须有 pad token 才能对齐长度。
        if verifier_tok.pad_token is None:
            verifier_tok.pad_token = verifier_tok.eos_token
        if getattr(verifier.config, 'pad_token_id', None) is None:
            verifier.config.pad_token_id = verifier_tok.pad_token_id
        correctness_fn = build_correctness_fn(
            verifier, verifier_tok, args.correct_threshold, max_len=4000)

    policy_tok = AutoTokenizer.from_pretrained(args.model_path)
    raw_funcs = [
        correctness_fn,
        build_completeness_fn(args.min_think_chars, args.max_think_chars),
        format_compliance,
        build_length_penalty_fn(policy_tok, args.length_budget_tokens,
                                args.length_per_tokens, args.length_cap_units),
    ]
    reward_weights = [args.w_correct, args.w_complete, args.w_format, args.w_length]
    tap = RewardTap()
    reward_funcs = [tap.wrap(f, w) for f, w in zip(raw_funcs, reward_weights)]

    config = GRPOConfig(
        model_init_kwargs={'dtype': args.model_dtype},
        output_dir=os.path.join(args.output_dir, args.experiment_name),
        run_name=args.experiment_name,
        learning_rate=args.learning_rate,
        reward_weights=reward_weights,
        max_grad_norm=args.max_grad_norm,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        beta=args.beta,
        epsilon=args.epsilon,
        epsilon_high=args.epsilon_high,
        warmup_steps=max(1, int(args.max_steps * args.warmup_ratio)),
        lr_scheduler_type='cosine_with_min_lr',
        lr_scheduler_kwargs={'min_lr': args.min_lr},
        # 注意：per_device_train_batch_size × gradient_accumulation_steps 必须能被
        # num_generations 整除，否则一组采样会被拆散到不同的优化步里。
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        dataloader_num_workers=args.dataloader_num_workers,
        max_steps=args.max_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=True,
        gradient_checkpointing=True,  # 用重算换显存，8B 模型在 48G 卡上必开
        use_vllm=args.use_vllm,
        vllm_mode=args.vllm_mode,
        vllm_server_port=args.vllm_server_port,
        log_completions=True,  # 把生成内容存成 parquet，便于事后检查是否 reward hacking
        report_to=report_to,
        **only_supported(
            num_iterations=args.num_iterations,
            mask_truncated_completions=args.mask_truncated_completions,
        ),
        **({'loss_type': args.loss_type} if args.loss_type else {}),
    )

    # 权重同步只由主进程发起（TRL 在 is_main_process 分支里建 vLLM 客户端），
    # 所以补丁也只打在主进程，其余 rank 连 vllm 都不必导入。
    if args.use_vllm and IS_MAIN:
        patch_pynccl_device_index()

    # 【LoRA 在 RL 里的额外好处：参考模型是免费的】
    # GRPO 算 KL 惩罚需要一个冻结的参考策略。全参数训练要额外常驻一份 16GB 的模型
    # 副本；用 LoRA 只需临时关掉适配器前向一次，就得到原始策略的输出，零额外显存。
    # 在这台 48GB×2 的机器上，这基本是能否跑起来的分水岭。
    trainer = DynamicSamplingGRPOTrainer(
        reward_tap=tap,
        std_threshold=args.std_threshold,
        model=args.model_path,
        reward_funcs=reward_funcs,
        args=config,
        train_dataset=train_dataset,
        peft_config=LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            # RL 必须关掉 dropout：采样时和更新时如果用的不是同一个策略，
            # 重要性采样比就失真了。
            lora_dropout=0.0,  # rollouts and updates must use the same policy
            target_modules=args.lora_target_modules.split(','),
            bias='none',
            task_type='CAUSAL_LM',
        ),
    )
    if args.adaptive_beta:
        trainer.add_callback(AdaptiveBetaCallback(
            trainer, args.kl_high, args.beta_high, args.kl_low, args.beta_low))

    trainer.train()
    trainer.save_model(os.path.join(args.output_dir, args.experiment_name, 'final'))
    log_main('GRPO_DONE')


if __name__ == '__main__':
    main()
