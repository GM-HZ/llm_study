# 第22章：Agentic RL、环境交互与动作 Mask

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

Agent 任务包含多轮动作与观察，奖励可能来自最终任务结果。训练目标应归因于模型动作，而不是把外部 observation 当作模型生成目标。

前置知识：第20章 RL、第21章工具调用；trajectory、reward。

## 2. 直觉、数学与手算

轨迹 τ=(s₀,a₀,o₁,s₁,a₁,…)，最终 reward 可在候选组内归一化成 advantage。设预测位置 mask=[1,0,1]，第2位置是 observation，loss=Σ(mask_t·loss_t)/Σmask_t，只让动作位置产生直接 policy loss 梯度。注意 observation 仍可作为后续动作上下文。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
from examples.course_labs import policy_loss
mask = torch.tensor([[1.,0.,1.],[1.,0.,1.]])
# token id / old_logp / mask 在截断、padding、shift 后仍须对齐。
```

## 4. 真实源码定位

- [`trainer/train_agent.py`](../../study/trainer/train_agent.py)：rollout_single → rollout_batch → calculate_rewards → rl_train_epoch。原始对照：[upstream](../../upstream/trainer/train_agent.py)。
- [`dataset/lm_dataset.py`](../../study/dataset/lm_dataset.py)：AgentRLDataset.parse_conversations、gt。原始对照：[upstream](../../upstream/dataset/lm_dataset.py)。
- [`trainer/rollout_engine.py`](../../study/trainer/rollout_engine.py)：rollout/update_policy、old logps。原始对照：[upstream](../../upstream/trainer/rollout_engine.py)。

## 交互时序

```mermaid
sequenceDiagram
    participant M as Policy
    participant H as Harness
    participant E as Mock tool
    M->>H: tool call (action)
    H->>H: parse and validate
    H->>E: allowed arguments
    E-->>H: observation
    H->>M: updated context
    M-->>H: final answer (action)
    H->>H: reward + action mask
```

## 5. 工程实现与边界

最大工具轮数、token 预算和 total_len 防止无限交互；解析工具后只执行允许的受控环境，观察 token 与策略动作明确标记。EOS 在多轮轨迹里的语义需核查。reward shaping 可能鼓励不必要的工具或格式钻空子；不能只用文字命中评价任务。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 22
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab22`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab22 用受控 add 环境及动作 mask 验证梯度方向/observation 梯度为0；run_stage agent --mock-reward 调用实际 trainer。

## 7. 专家进阶与独立练习

设计失败回放：错误参数、工具失败、超时、错误答案、多余调用；对比 sparse outcome reward 与过程 reward 的代价和偏差。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
