# 《从零构建推理模型》中文配套 · 中文学习入口

固定上游版本 `953267f514cc01b748b988d60ef474912b662cb7`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

第 2 章 [Notebook](ch02/01_main-chapter-code/ch02_main.ipynb) 与 [Qwen3](reasoning_from_scratch/qwen3.py)

本次注释范围：[`ch02/01_main-chapter-code/ch02_main.ipynb`](ch02/01_main-chapter-code/ch02_main.ipynb)、[`reasoning_from_scratch/qwen3.py`](reasoning_from_scratch/qwen3.py)。

## 调用链

```text
prompt → prefill → 逐层 KV cache → decode → token
```

## 找到可以验证的中间量

手画 prefill 三步和后续一次 decode 的 mask，记录 Hq/Hkv 及缓存的序列轴长度。

源码、Notebook 或章节中的新增注释以 `STUDY:` 标识。主仓库的校验工具按对应类型检查源码等价性。
