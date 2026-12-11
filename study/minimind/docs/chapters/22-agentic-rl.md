# 第22章：Agentic RL、环境交互与动作 Mask

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

Agent 任务包含多轮动作与观察，奖励可能来自最终任务结果。训练目标应归因于模型动作，而不是把外部 observation 当作模型生成目标。

前置知识：第20章 RL、第21章工具调用；trajectory、reward。

## 2. 直觉、数学与手算

轨迹 τ=(s₀,a₀,o₁,s₁,a₁,…)，最终 reward 可在候选组内归一化成 advantage。设预测位置 mask=[1,0,1]，第2位置是 observation，loss=Σ(mask_t·loss_t)/Σmask_t，只让动作位置产生直接 policy loss 梯度。注意 observation 仍可作为后续动作上下文。

## 3. 从手算到具体实现

配套源码：[post_training.py](../../examples/post_training.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 真实的受控采样轨迹与动作 Mask

分两层学习：首先用自由 logp 验证数学，再用实际 TinyLM 参数生成轨迹。教学环境将动作限制为两个选项（不是开放 JSON 生成）：

| 位置 | token 语义 | 是否模型动作 |
|---:|---|---|
| 0 | prompt=1 | 否 |
| 1 | tool=3（add）或4（无效） | 是 |
| 2 | observation=5（成功）或6（失败） | 否 |
| 3 | answer=7（正确）或8（错误） | 是 |

输入轨迹 [N,4]，预测位置 [N,3] 的 mask=[1,0,1]。模型在允许的工具/答案 token 内 softmax 后实际采样，old logp 记录该同一受限分布；工具 action=3 调用 add，环境追加 observation，再生成答案。成功工具0.5分，成功且正确答案再0.5分，同 prompt 的16条轨迹按 group reward 得优势。

例奖励 [1,0] 组的优势约[1,−1]，每条两个动作。若只有自由 logp 的初始 ratio=1，GRPO loss 的直接梯度在高奖励动作负、低奖励动作正，非动作位置为0。真实模型重算 logits [N,4,V] 时分别从位置0、2 gather 受限动作 logp，保持因果性和与旧采样概率的一致性。observation 可作为后续上下文，因此其 embedding 仍可能通过后续动作间接得到梯度。

```python
action_mask: torch.Tensor = torch.tensor([[1.,0.,1.],[1.,0.,1.]])
objective: torch.Tensor = policy_loss(
    current_log_probabilities, old_log_probabilities,
    reference_log_probabilities, advantages, action_mask
)
```

lab22 实际对比 old/current logp、奖励非零相对优势及小模型非零梯度/参数更新；不宣称模型学会开放式 JSON、复杂工具或长任务。真实 MiniMind 多轮 rollout、工具 schema、reward shaping、EOS 与 action mask 要通过原版 trainer 单独验证；不新增 Agent Harness 框架。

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
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 22
```

完整实现：[examples/post_training.py](../../examples/post_training.py) 中的 `lab22`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab22 用受控 add 环境及动作 mask 验证梯度方向/observation 梯度为0；run_stage agent --mock-reward 调用实际 trainer。

## 7. 专家进阶与独立练习

设计失败回放：错误参数、工具失败、超时、错误答案、多余调用；对比 sparse outcome reward 与过程 reward 的代价和偏差。

**练习与答案。** 如果把 observation 的 mask 设为1，就把外部环境输出误当策略动作训练；如果在新 policy 重算时改用整个词表而 old 使用受限两动作分布，比值不再对应同一概率定义。验收：逐位置解释 token/old logp/mask，区分直接梯度与上下文间接梯度。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
