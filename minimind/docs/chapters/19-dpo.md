# 第19章：DPO 与离线偏好对齐

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

SFT 给出正确回答样例，偏好数据给出 chosen/rejected 对。DPO 不需要在线 rollout 与单独 critic，直接比较相对参考模型的序列概率。

前置知识：log-prob、logsigmoid、序列概率、SFT。

## 2. 直觉、数学与手算

DPO L=−logσ(β[(logπ(y_w|x)−logπ(y_l|x))−(logπ_ref(y_w|x)−logπ_ref(y_l|x))])。初始 policy=ref 时 L=ln2；梯度提高 chosen 相对 rejected 的 logprob。每条序列 logprob 是有效 token logprob 求和。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
logp = torch.nn.functional.log_softmax(logits,dim=-1)
selected = logp.gather(-1,labels.unsqueeze(-1)).squeeze(-1)
seq_logp = (selected * mask).sum(-1)
# chosen/rejected 沿 batch 轴配对。
```

## 4. 真实源码定位

- [`dataset/lm_dataset.py`](../../study/dataset/lm_dataset.py)：DPODataset 显式 shift + assistant loss_mask。原始对照：[upstream](../../upstream/dataset/lm_dataset.py)。
- [`trainer/train_dpo.py`](../../study/trainer/train_dpo.py)：logits_to_log_probs、dpo_loss、train_epoch。原始对照：[upstream](../../upstream/trainer/train_dpo.py)。

## 5. 工程实现与边界

[2B,T,V] gather→[2B,T]→[2B]，前B chosen 后B rejected；不可 shuffle 后破坏配对。reference 冻结，policy 可训练。label 必须为合法词表 ID，mask 排除非监督位置；DPO 不使用 CE 的 −100 gather。偏好对质量、长度偏差、β 和 KL 漂移需评测。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 19
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab19`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab19 验证 ln2 和梯度方向；run_stage dpo 使用固定 chosen/rejected fixtures。

## 7. 专家进阶与独立练习

交换 chosen/rejected 验证梯度符号；比较 β 与长度归一化的影响，跟踪偏好胜率及通用能力退化。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
