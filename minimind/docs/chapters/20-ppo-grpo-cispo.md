# 第20章：PPO、GRPO、CISPO：在线强化学习

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

离线偏好只学习给定候选；RL 让 policy 产生动作、环境/奖励评价结果并更新策略。old policy、reference、critic 各自职责不同。

前置知识：条件概率、logprob、期望、KL、梯度、DPO。

## 2. 直觉、数学与手算

PPO ratio r=exp(logπ−logπ_old)，目标 min(rA,clip(r,1−ε,1+ε)A)，GAE δ_t=r_t+γV_{t+1}−V_t，A_t=δ_t+γλA_{t+1}。GRPO 同 prompt 的 G 个奖励 [1,3]，mean=2,std=1，优势约[-1,1]，不训练 critic。CISPO 对 ratio 上界裁剪并 detach，再乘 A·logπ；它与 GRPO 的梯度路径不同。KL k3=exp(logπ_ref−logπ)−(logπ_ref−logπ)−1。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
from examples.course_labs import grouped_advantages,policy_loss
adv = grouped_advantages(torch.tensor([[1.,3.]])).flatten()
old = torch.full((2,2),-1.)
current = old.clone().requires_grad_()
loss = policy_loss(current,old,old,adv,torch.ones_like(old),'grpo')
loss.backward()
```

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
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 20
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab20`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab20 验证 GAE、clip、GRPO/CISPO 梯度；run_stage ppo/grpo/cispo --mock-reward 用实际 trainer 验证链路（本地待执行），真实训练指定本地奖励模型。

## 7. 专家进阶与独立练习

记录 reward 分布、KL、clip fraction、response length、entropy、advantage std；排查 reward hacking、非有限 ratio 与 old logp 对齐。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
