# 第06章：Dataset、数据配比与 DataLoader

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

数据选择和标签边界决定模型究竟在学习什么；同样数量的文档并不等于同样数量的训练 token。

前置知识：JSONL、迭代器、列表、随机种子、batch。

## 2. 直觉、数学与手算

若 web 6 token、code 4 token，则实际 token 配比60%/40%，虽然样本数可能是2:1。序列 [BOS,4,EOS] pad 至T=4得到[1,4,2,0]，labels=[1,4,2,-100]，shift后2个有效目标。多个样本 stack 为[B,T]。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
batch = torch.tensor([[1,4,2,0],[1,5,6,2]])
labels = batch.masked_fill(batch == 0, -100)
# 有效预测目标：labels[:,1:] != -100
```

## 4. 真实源码定位

- [`dataset/lm_dataset.py`](../../study/dataset/lm_dataset.py)：PretrainDataset.__getitem__、SFTDataset、DPODataset。原始对照：[upstream](../../upstream/dataset/lm_dataset.py)。
- [`trainer/trainer_utils.py`](../../study/trainer/trainer_utils.py)：SkipBatchSampler。原始对照：[upstream](../../upstream/trainer/trainer_utils.py)。
- [`trainer/train_pretrain.py`](../../study/trainer/train_pretrain.py)：DistributedSampler、DataLoader。原始对照：[upstream](../../upstream/trainer/train_pretrain.py)。

## 5. 工程实现与边界

先选合法公开数据集，记录 revision、license、去重、污染检查、来源与实际 token 预算，再混合抽样。padding 不是 label shift；SFT mask 与 DPO mask 语义不同。DataLoader worker 可能提高吞吐但增加 host 内存/随机性；DDP 分片后要核查全局样本数、重复和尾部 padding。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 6
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab06`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab06 验证来源 token 统计、padding 及有效目标数；tools/fixture_data.py 提供真实 schema 的小 JSONL。

## 7. 专家进阶与独立练习

比较按文档比例与按 token 比例抽样；设计固定 token 预算的数据配比消融，并记录评测污染。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
