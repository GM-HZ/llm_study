# 第17章：SFT、Chat Template 与监督区域

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

Base Model 预测文本续写，SFT 用结构化指令/回答教会模型以指定角色和格式响应。不是单纯换一份文本语料。

前置知识：Tokenizer、next-token loss、角色标记、mask。

## 2. 直觉、数学与手算

序列 [BOS,user,u,assistant,a,EOS,pad]，监督 labels 中 prompt 和 pad 为−100，assistant 内容及结束标记有效。shift 后预测 a 的位置仍读取前面的完整上下文；屏蔽 loss 不等于屏蔽 attention。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
ids = torch.tensor([[1,4,5,6,7,2,0]])
labels = ids.clone(); labels[:,:3] = -100; labels[:,-1] = -100
# 只监督 assistant 区 3,4,5 的目标 token。
```

## 4. 真实源码定位

- [`dataset/lm_dataset.py`](../../study/dataset/lm_dataset.py)：SFTDataset.create_chat_prompt、generate_labels、__getitem__。原始对照：[upstream](../../upstream/dataset/lm_dataset.py)。
- [`model/tokenizer_config.json`](../../study/model/tokenizer_config.json)：chat_template、角色和 tool/think 标记。原始对照：[upstream](../../upstream/model/tokenizer_config.json)。
- [`trainer/train_full_sft.py`](../../study/trainer/train_full_sft.py)：默认 from_weight=pretrain，更新全参数。原始对照：[upstream](../../upstream/trainer/train_full_sft.py)。

## 5. 工程实现与边界

模板、EOS、工具标签需要与推理端一致。截断可能移除所有 assistant 监督或末尾 EOS，必须做样本校验。数据增强的 system prompt/空 think 删除会影响分布。SFT 低 LR 避免严重遗忘；评估 instruction follow、格式、知识和泛化而非只看训练 loss。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 17
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab17`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab17 检查 SFT mask 与梯度；run_stage sft 读取实际 SFTDataset 及 pretrain 权重。

## 7. 专家进阶与独立练习

打印 token/role/label 对齐表；比较仅 assistant 与全文本监督的效果，尤其 tool response 是否应计 loss。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
