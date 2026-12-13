# Marin · Levanter 训练核心 · 中文学习入口

固定上游版本 `db3f2ef3b905b25cef54ec7919c20d6b8c707e75`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

[BatchSchedule](lib/levanter/src/levanter/schedule.py) 与 [语言模型损失](lib/levanter/src/levanter/models/lm_model.py)

本次注释范围：[`lib/levanter/src/levanter/models/lm_model.py`](lib/levanter/src/levanter/models/lm_model.py)、[`lib/levanter/src/levanter/schedule.py`](lib/levanter/src/levanter/schedule.py)。

## 调用链

```text
step → 全局 batch 调度和样本游标 → 命名轴张量 → next-token loss
```

## 找到可以验证的中间量

挑两个 batch 阶段手算边界累计样本数，追踪 Pos/Vocab 和掩码的对齐；JAX/分布式行为按上游验证。

源码、Notebook 或章节中的新增注释以 `STUDY:` 标识。主仓库的校验工具按对应类型检查源码等价性。
