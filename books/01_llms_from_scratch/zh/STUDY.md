# 《从零构建大模型》中文配套 · 中文学习入口

固定上游版本 `f8cef3d20c14e088b083a652e199d98b3bf43033`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

第 4 章 [Notebook](ch04/01_main-chapter-code/ch04.ipynb) 与 [GPT 源码](ch04/01_main-chapter-code/gpt.py)

本次注释范围：[`ch04/01_main-chapter-code/ch04.ipynb`](ch04/01_main-chapter-code/ch04.ipynb)、[`ch04/01_main-chapter-code/gpt.py`](ch04/01_main-chapter-code/gpt.py)。

## 调用链

```text
文本 → GPTDatasetV1 窗口 → [B,T] → 因果 MHA/残差 → [B,T,V] → greedy
```

## 找到可以验证的中间量

给长度 3 的序列画出 mask，再改动末 token 检查前两位置 logits；从 Notebook 阅读对应模型和生成单元。

源码、Notebook 或章节中的新增注释以 `STUDY:` 标识。主仓库的校验工具按对应类型检查源码等价性。
