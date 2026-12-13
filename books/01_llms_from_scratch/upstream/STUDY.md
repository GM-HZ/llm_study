# 《Build a Large Language Model (From Scratch)》配套 · 中文学习入口

固定上游版本 `a661ecd21c7fcead2150eedc782cc5430709d3d2`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

第 4 章 [Notebook](ch04/01_main-chapter-code/ch04.ipynb) 与 [GPT 源码](ch04/01_main-chapter-code/gpt.py)

本次注释范围：[`ch04/01_main-chapter-code/ch04.ipynb`](ch04/01_main-chapter-code/ch04.ipynb)、[`ch04/01_main-chapter-code/gpt.py`](ch04/01_main-chapter-code/gpt.py)。

## 调用链

```text
token 窗口 → 嵌入 → 多头拆分、因果注意力 → TransformerBlock → logits
```

## 找到可以验证的中间量

取 B=1、T=3、H=2、Dh=4，逐项验证投影、转置、score 与合并形状。

源码、Notebook 或章节中的新增注释以 `STUDY:` 标识。主仓库的校验工具按对应类型检查源码等价性。
