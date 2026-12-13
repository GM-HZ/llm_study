# 《动手学深度学习》 · 中文学习入口

固定上游版本 `e6b18ccea71451a55fcd861d7b96fddf2587b09a`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

[多头注意力章节](chapter_attention-mechanisms/multihead-attention.md) 与 [PyTorch 辅助库](d2l/torch.py)

本次注释范围：[`chapter_attention-mechanisms/multihead-attention.md`](chapter_attention-mechanisms/multihead-attention.md)、[`d2l/torch.py`](d2l/torch.py)。

## 调用链

```text
线性回归梯度 → SGD；Q/K/V [B,T,C] → 分头 → [B×H,T,Dh] → attention → 合并
```

## 找到可以验证的中间量

手算一批两个样本的线性回归更新。分别示例 B=2、H=2 检查 valid_lens 的复制顺序与头排列一致。

源码、Notebook 或章节中的新增注释以 `STUDY:` 标识。主仓库的校验工具按对应类型检查源码等价性。
