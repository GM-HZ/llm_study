# 第17章：SFT、Chat Template 与监督区域

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

Base Model 预测文本续写，SFT 用结构化指令/回答教会模型以指定角色和格式响应。不是单纯换一份文本语料。

前置知识：Tokenizer、next-token loss、角色标记、mask。

## 2. 直觉、数学与手算

序列 [BOS,user,u,assistant,a,EOS,pad]，监督 labels 中 prompt 和 pad 为−100，assistant 内容及结束标记有效。shift 后预测 a 的位置仍读取前面的完整上下文；屏蔽 loss 不等于屏蔽 attention。

## 3. 从手算到具体实现

配套源码：[post_training.py](../../examples/post_training.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 从对话到逐位置监督

SFT 不改 causal LM 的数学目标，而改变哪些 token 参与目标。以下合成 ID（非真实词表）：

| 位置 | 输入 ID | label | 该位置 logits 预测目标 |
|---:|---:|---:|---:|
| 0 | 1 | -100 | -100 |
| 1 | 4 | -100 | -100 |
| 2 | 5 | -100 | 6 |
| 3 | 6 | 6 | 7 |
| 4 | 7 | 7 | 2 |
| 5 | 2 | 2 | -100 |
| 6 | 0 | -100 | 无 |

监督位置2/3/4共3个；均匀 V=16 时 CE=ln16≈2.772589。prompt 的直接 logit loss 为0，不意味着 prompt embedding 梯度为0：后续 assistant 的 attention 仍依赖上下文。EOS 监督模型何时结束，模板及截断决定实际有效区域。

```python
input_ids: torch.Tensor = torch.tensor([[1,4,5,6,7,2,0]])
labels: torch.Tensor = input_ids.clone()
labels[:, :3] = -100
labels[:, -1] = -100
loss: torch.Tensor = next_token_loss(model(input_ids), labels)
```

lab17 同时验证孤立 logits 的梯度位置与实际 TinyLM 一次 SFT 参数更新。真实固定 tokenizer 的 assistant 起止边界不是单个假设 ID；运行 `python -m examples.tokenizer_dataset_smoke --source study` 打印实际 token、next_label 与监督状态，核对 SFTDataset.generate_labels。

## 4. 真实源码定位

- [`dataset/lm_dataset.py`](../../study/dataset/lm_dataset.py)：SFTDataset.create_chat_prompt、generate_labels、__getitem__。原始对照：[upstream](../../upstream/dataset/lm_dataset.py)。
- [`model/tokenizer_config.json`](../../study/model/tokenizer_config.json)：chat_template、角色和 tool/think 标记。原始对照：[upstream](../../upstream/model/tokenizer_config.json)。
- [`trainer/train_full_sft.py`](../../study/trainer/train_full_sft.py)：默认 from_weight=pretrain，更新全参数。原始对照：[upstream](../../upstream/trainer/train_full_sft.py)。

## 5. 工程实现与边界

模板、EOS、工具标签需要与推理端一致。截断可能移除所有 assistant 监督或末尾 EOS，必须做样本校验。数据增强的 system prompt/空 think 删除会影响分布。SFT 低 LR 避免严重遗忘；评估 instruction follow、格式、知识和泛化而非只看训练 loss。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 17
```

完整实现：[examples/post_training.py](../../examples/post_training.py) 中的 `lab17`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab17 检查 SFT mask 与梯度；run_stage sft 读取实际 SFTDataset 及 pretrain 权重。

## 7. 专家进阶与独立练习

打印 token/role/label 对齐表；比较仅 assistant 与全文本监督的效果，尤其 tool response 是否应计 loss。

**练习与答案。** 若把位置3 label 误遮蔽，预测第一个 assistant token 的位置2 loss 消失；若 prompt 全部监督，则目标包含用户文本。截断导致无 assistant 目标时应在数据校验中发现，而非用 NaN 继续训练。验收：读懂真实逐位置表、shift 与直接梯度区别。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
