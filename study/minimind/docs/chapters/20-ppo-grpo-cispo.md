# 第20章：PPO、GRPO、CISPO：在线强化学习

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

离线偏好只学习给定候选；RL 让 policy 产生动作、环境/奖励评价结果并更新策略。old policy、reference、critic 各自职责不同。

前置知识：条件概率、logprob、期望、KL、梯度、DPO。

## 2. 直觉、数学与手算

PPO ratio 记为 ρ=exp(logπ−logπ_old)，目标 min(ρA,clip(ρ,1−ε,1+ε)A)，GAE δ_t=reward_t+γV_{t+1}−V_t，A_t=δ_t+γλA_{t+1}。GRPO 同 prompt 的 G 个奖励 [1,3]，mean=2,std=1，优势约[-1,1]，不训练 critic。CISPO 对 ratio 上界裁剪并 detach，再乘 A·logπ；它与 GRPO 的梯度路径不同。KL k3=exp(logπ_ref−logπ)−(logπ_ref−logπ)−1。

## 3. 从手算到具体实现

配套源码：[post_training.py](../../examples/post_training.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 从策略梯度到 PPO

对采样动作 a，policy gradient 使用 A·∇logπ(a|s)。旧策略采样后固定 logπ_old，当前策略通过 r=exp(logπ−logπ_old) 重加权。PPO surrogate=min(rA,clip(r,1−ε,1+ε)A)，取负做最小化。若 ε=.2，r=1.5,A=1，min(1.5,1.2)=1.2；r=.5,A=−1，min(−.5,−.8)=−.8。正负优势裁剪方向不同。

GAE 从 TD residual δ_t=r_t+γV_{t+1}−V_t 逆序递推 A_t=δ_t+γλA_{t+1}。终止两步 rewards=[0,1]、values=[0,0]、γ=λ=1：A₁=1，A₀=0+1=1。return=old_value+A；截断但未终止时 bootstrap 不一定为0。critic 以实际 return 为目标，不直接输出词表概率。

lab20 的 ppo_bandit_step 是最小真实 actor-critic：一状态两动作，16次 categorical rollout，正确动作 reward=1，其余0；old logp/value 固定，终止单步 GAE=reward−value；更新 actor 的 clip 目标与 critic 的 MSE。初始正确概率0.5，实验断言实际更新后概率上升。它是受控 bandit，不是文本 PPO/RLHF。

### GRPO 与 CISPO 的数值和梯度路径

每个 prompt 采 G 个候选。同组 reward [1,3] 的总体均值2、std1，优势约[−1,1]；[2,2] 优势0。扁平 N=B×G，优势 [N,1] 广播到 [N,R]。GRPO 用 clip surrogate；CISPO 教学路径将 ratio 上界裁剪后 detach，再乘 A·logπ，因此梯度经 logπ 而非 ratio。参考 KL 估计 exp(δ)−δ−1 在 δ=0 时为0。不同论文、版本的 KL、归约、裁剪参数应分别核对实际源码，不能把简化实现叫完整复现。

```python
advantages: torch.Tensor = grouped_advantages(torch.tensor([[1.,3.]])).flatten()
old_log_probabilities: torch.Tensor = torch.full((2,2), -1.)
current_log_probabilities: torch.Tensor = old_log_probabilities.clone().requires_grad_()
loss: torch.Tensor = policy_loss(
    current_log_probabilities, old_log_probabilities, old_log_probabilities,
    advantages, torch.ones_like(old_log_probabilities), kind="grpo"
)
loss.backward()
```

只在实际动作位置计算比值、KL 与 loss；先屏蔽非动作可避免 exp 溢出后乘0产生 NaN。真实 MiniMind 的 rollout/critic/old/reference/reward model 和完整 trainer 保留在 study/；按需用现有 run_stage 测试。

## 4. 真实源码定位

- [`trainer/train_ppo.py`](../../study/trainer/train_ppo.py)：CriticModel、ppo_train_epoch：rollout/value/GAE/clip/actor+critic。原始对照：[upstream](../../upstream/trainer/train_ppo.py)。
- [`trainer/train_grpo.py`](../../study/trainer/train_grpo.py)：grpo_train_epoch：group reward、mask、loss_type grpo/cispo。原始对照：[upstream](../../upstream/trainer/train_grpo.py)。
- [`trainer/rollout_engine.py`](../../study/trainer/rollout_engine.py)：compute_per_token_logps、RolloutResult、Torch/SGLang 后端。原始对照：[upstream](../../upstream/trainer/rollout_engine.py)。

## 流程时序

```mermaid
sequenceDiagram
    participant P as Policy/old
    participant E as Rollout engine
    participant R as Reward/reference
    participant T as Trainer
    P->>E: prompt + current weights
    E-->>T: sampled IDs, old logp, mask
    T->>R: reward and reference logp
    R-->>T: reward / fixed baseline
    T->>T: advantage + masked objective + backward
    T->>P: optimizer update / weight sync
```

## 5. 工程实现与边界

N=B·G；response logp/mask [N,R]；adv [N] 广播 [N,1]。old 采样策略固定于 rollout；reference 是对齐基线，不能与 old 混淆。对 EOS/pad 和 left-padding position 对齐；采样温度/top-k 后的行为概率与训练重算 logp 需核查。reward model 不参与 actor 反向；同奖励组无有效相对信号。PPO 还需 value loss、终止与截断 bootstrap。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 20
```

完整实现：[examples/post_training.py](../../examples/post_training.py) 中的 `lab20`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab20 验证 GAE、clip、GRPO/CISPO 梯度；run_stage ppo/grpo/cispo --mock-reward 用实际 trainer 验证链路（本地待执行），真实训练指定本地奖励模型。

## 7. 专家进阶与独立练习

记录 reward 分布、KL、clip fraction、response length、entropy、advantage std；排查 reward hacking、非有限 ratio 与 old logp 对齐。

**练习与答案。** 若同组所有奖励相同，GRPO 相对优势为0，KL 仍可能有梯度；不能声称 policy 一定不更新（还有其他损失）。若 current=old，ratio=1；若概率重算不等，先检查采样温度、mask 与 token 对齐。验收：手算 GAE、正负 clip、group advantage 和 CISPO detach，理解真实 actor/critic 更新与数学 logp 实验的区别。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
