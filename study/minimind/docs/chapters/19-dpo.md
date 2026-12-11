# 第19章：DPO 与离线偏好对齐

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

SFT 给出正确回答样例，偏好数据给出 chosen/rejected 对。DPO 不需要在线 rollout 与单独 critic，直接比较相对参考模型的序列概率。

前置知识：log-prob、logsigmoid、序列概率、SFT。

## 2. 直觉、数学与手算

DPO L=−logσ(β[(logπ(y_w|x)−logπ(y_l|x))−(logπ_ref(y_w|x)−logπ_ref(y_l|x))])。初始 policy=ref 时 L=ln2；梯度提高 chosen 相对 rejected 的 logprob。每条序列 logprob 是有效 token logprob 求和。

## 3. 从手算到具体实现

配套源码：[post_training.py](../../examples/post_training.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 从词表 logits 到偏好序列损失

每个位置的 log-prob 通过沿 V 的 log_softmax 得到，再 gather 真实目标 ID。对于同 prompt 的 chosen/rejected，沿有效回答 token 求和（不是 token 平均）。

例 policy chosen logp=[−.2,−.3]，总−.5；rejected=[−.6,−.4]，总−1。reference chosen/rejected 总值都为−.8，则 policy margin=.5、ref margin=0，β=.1，DPO loss=−logσ(.05)≈.66846。若 policy=reference，margin=0，loss=ln2。初始时对 chosen 序列 logp 的导数−β/2，对 rejected +β/2；梯度下降提高相对偏好。

```python
token_log_probabilities: torch.Tensor = selected_token_log_probabilities(
    logits, target_token_ids
)  # [2B,T,V] -> [2B,T]
preference_loss: torch.Tensor = dpo(
    token_log_probabilities, reference_log_probabilities, loss_mask
)
```

lab19 不仅验证 ln2 与正负梯度，还用 TinyLM、冻结参考、相同 prompt 的两种回答执行真实参数更新。真实 DPODataset 已 shift，mask 与 y 对齐，不能再次 shift；用 tokenizer_dataset_smoke 检查固定数据。选择/拒绝样本必须配对，不能把两个任意回答拼成偏好。

## 4. 真实源码定位

- [`dataset/lm_dataset.py`](../../study/dataset/lm_dataset.py)：DPODataset 显式 shift + assistant loss_mask。原始对照：[upstream](../../upstream/dataset/lm_dataset.py)。
- [`trainer/train_dpo.py`](../../study/trainer/train_dpo.py)：logits_to_log_probs、dpo_loss、train_epoch。原始对照：[upstream](../../upstream/trainer/train_dpo.py)。

## 5. 工程实现与边界

[2B,T,V] gather→[2B,T]→[2B]，前B chosen 后B rejected；不可 shuffle 后破坏配对。reference 冻结，policy 可训练。label 必须为合法词表 ID，mask 排除非监督位置；DPO 不使用 CE 的 −100 gather。偏好对质量、长度偏差、β 和 KL 漂移需评测。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 19
```

完整实现：[examples/post_training.py](../../examples/post_training.py) 中的 `lab19`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab19 验证 ln2 和梯度方向；run_stage dpo 使用固定 chosen/rejected fixtures。

## 7. 专家进阶与独立练习

交换 chosen/rejected 验证梯度符号；比较 β 与长度归一化的影响，跟踪偏好胜率及通用能力退化。

**练习与答案。** 若交换 chosen/rejected（同时交换 reference 对应行），margin 符号反转；初始梯度方向互换。β 越大初始梯度幅度越大，但不代表一定更好。验收：手算 gather/sequence sum 与 loss，并核对 frozen reference。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
