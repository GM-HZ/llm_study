# Happy-LLM · 中文学习入口

固定上游版本 `1e0b3a1e6f8936b8ba4bbd0673e8e2227d196c96`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

第 2 章 [Transformer](docs/chapter2/code/transformer.py) 与第 5 章 [数据集](docs/chapter5/code/dataset.py)

本次注释范围：[`docs/chapter2/code/transformer.py`](docs/chapter2/code/transformer.py)、[`docs/chapter5/code/dataset.py`](docs/chapter5/code/dataset.py)。

## 调用链

```text
源文本 → encoder → 交叉注意力 → decoder；预训练/SFT JSONL → tokenizer → 位移标签与 loss mask
```

## 找到可以验证的中间量

用等长源/目标各取 3 个 token，手算 cross-attention 得分的查询轴与键轴。再读 Q/K/V 的 view，定位本例为何要求等长。用两条不同长度的训练样本对照 loss mask。

源码、Notebook 或章节中的新增注释以 `STUDY:` 标识。主仓库的校验工具按对应类型检查源码等价性。
