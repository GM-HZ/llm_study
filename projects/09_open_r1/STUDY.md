# Open R1 文本后训练 · 中文学习入口

固定上游版本 `5b6ff22b3fb7aa069c54866e517f39dfc3160e09`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

[SFT](src/open_r1/sft.py) 与 [GRPO](src/open_r1/grpo.py)

本次注释范围：[`src/open_r1/grpo.py`](src/open_r1/grpo.py)、[`src/open_r1/sft.py`](src/open_r1/sft.py)。

## 调用链

```text
数据和配置 → 对话 prompt → TRL trainer → checkpoint
```

## 找到可以验证的中间量

沿 GRPO 入口核对一条样本送入生成的字段与送入评分的字段，确认验证 split 从何处选择。

源码、Notebook 或章节中的新增注释以 `STUDY:` 标识。主仓库的校验工具按对应类型检查源码等价性。
