# CS336 讲义源码 · 中文学习入口

固定上游版本 `de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

[Tokenizer 讲义](lecture_01.py) 与 [PyTorch 系统讲义](lecture_02.py)

本次注释范围：[`lecture_01.py`](lecture_01.py)、[`lecture_02.py`](lecture_02.py)。

## 调用链

```text
文本与 BPE → token；tensor shape/stride → FLOPs 与带宽估算 → 梯度累积
```

## 找到可以验证的中间量

结合讲义手算 UTF-8 字节数与 token 数，然后比较同形的 contiguous 和 transpose 张量 stride。

源码、Notebook 或章节中的新增注释以 `STUDY:` 标识。主仓库的校验工具按对应类型检查源码等价性。
