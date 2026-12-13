# 《Build a Reasoning Model (From Scratch)》配套 · 中文学习入口

固定上游版本 `4a43236459670b92989a5771a9ca31c506ab0c9c`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

第 2 章 [Notebook](ch02/01_main-chapter-code/ch02_main.ipynb) 与 [Qwen3](reasoning_from_scratch/qwen3.py)

本次注释范围：[`ch02/01_main-chapter-code/ch02_main.ipynb`](ch02/01_main-chapter-code/ch02_main.ipynb)、[`reasoning_from_scratch/qwen3.py`](reasoning_from_scratch/qwen3.py)。

## 调用链

```text
Q/K RoPE → 逐层 KV cache → GQA → logits → 流式 token
```

## 找到可以验证的中间量

固定输入对照缓存与逐次重算的末 token logits，从缓存序列轴定位偏差。

源码、Notebook 或章节中的新增注释以 `STUDY:` 标识。主仓库的校验工具按对应类型检查源码等价性。
