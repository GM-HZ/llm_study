# 第06章：Dataset、数据配比与 DataLoader

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

数据选择和标签边界决定模型究竟在学习什么；同样数量的文档并不等于同样数量的训练 token。

前置知识：JSONL、迭代器、列表、随机种子、batch。

## 2. 直觉、数学与手算

若 web 6 token、code 4 token，则实际 token 配比60%/40%，虽然样本数可能是2:1。序列 [BOS,4,EOS] pad 至T=4得到[1,4,2,0]，labels=[1,4,2,-100]，shift后2个有效目标。多个样本 stack 为[B,T]。

## 3. 从手算到具体实现

配套源码：[data_processing.py](../../examples/data_processing.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 从原始记录到训练 batch

这里从已分词的合成记录入手，不要求爬网页。5条原始记录包含3条有效唯一文档、一条首尾空白不同的重复文档及一条空文本。strip 后 exact dedup 得3条；实际 token 数按来源 web=6、code=4（含示例特殊 token），比例60%/40%。真实实验应明确是否计 BOS/EOS、重复采样及有效监督 token，不能混用文档数与 token 数。

| input_ids | 未移位 labels | 有效下一 token |
|---|---|---:|
| [1,4,2,0] | [1,4,2,-100] | 2 |
| [1,5,6,2] | [1,5,6,2] | 3 |
| [1,7,2,0] | [1,7,2,-100] | 2 |

TensorDataset 中每项 [T=4]；DataLoader(batch_size=2) 产出 [2,4] 和 [1,4]。有效监督数7，输入 slot 总数12，实际非 pad 数10，三个分母不同。

```python
input_ids: torch.Tensor = torch.tensor([[1,4,2,0],[1,5,6,2]])
labels: torch.Tensor = input_ids.masked_fill(input_ids == 0, -100)
supervised_targets: int = int((labels[:, 1:] != -100).sum().item())
```

实际 MiniMind PretrainDataset 的 BOS/EOS/pad ID 与词表相关；通过 tokenizer_dataset_smoke 检查真实 JSONL 和标签。大规模去重、数据配比及近重复/污染检查按实际数据研究需要进行，不预建数据平台。

## 4. 真实源码定位

- [`dataset/lm_dataset.py`](../../study/dataset/lm_dataset.py)：PretrainDataset.__getitem__、SFTDataset、DPODataset。原始对照：[upstream](../../upstream/dataset/lm_dataset.py)。
- [`trainer/trainer_utils.py`](../../study/trainer/trainer_utils.py)：SkipBatchSampler。原始对照：[upstream](../../upstream/trainer/trainer_utils.py)。
- [`trainer/train_pretrain.py`](../../study/trainer/train_pretrain.py)：DistributedSampler、DataLoader。原始对照：[upstream](../../upstream/trainer/train_pretrain.py)。

## 5. 工程实现与边界

先选合法公开数据集，记录 revision、license、去重、污染检查、来源与实际 token 预算，再混合抽样。padding 不是 label shift；SFT mask 与 DPO mask 语义不同。DataLoader worker 可能提高吞吐但增加 host 内存/随机性；DDP 分片后要核查全局样本数、重复和尾部 padding。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 6
```

完整实现：[examples/data_processing.py](../../examples/data_processing.py) 中的 `lab06`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab06 验证来源 token 统计、padding 及有效目标数；tools/fixture_data.py 提供真实 schema 的小 JSONL。

## 7. 专家进阶与独立练习

比较按文档比例与按 token 比例抽样；设计固定 token 预算的数据配比消融，并记录评测污染。

**练习与答案。** 若新增 code 4个 token 文档，web 6、code 8，code 占 8/14≈57.14%。若只改 batch_size，数据来源实际 token 比例不变（不考虑 drop_last/采样变化）。验收：说明为何 pad 忽略、label 不提前 shift，并核对最后不足 batch 的样本数。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
