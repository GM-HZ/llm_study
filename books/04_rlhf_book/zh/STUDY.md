# 《RLHF Book》中文译本 · 中文学习入口

固定上游版本 `af321f73f469019b9d481a4fd96403c9b6a871f1`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

[奖励模型](chapters/07-reward-models.md)、[策略梯度](chapters/11-policy-gradients.md)、[直接对齐](chapters/12-direct-alignment.md)

本次注释范围：[`chapters/12-direct-alignment.md`](chapters/12-direct-alignment.md)。

## 调用链

```text
chosen/rejected 回答的 log-prob → 策略和参考分别作差 → DPO margin → logsigmoid
```

## 找到可以验证的中间量

令策略和参考的 margin 相等，手算单样本损失 ln(2)。对比参考项在训练与日志中的作用。

源码、Notebook 或章节中的新增注释以 `STUDY:` 标识。主仓库的校验工具按对应类型检查源码等价性。
