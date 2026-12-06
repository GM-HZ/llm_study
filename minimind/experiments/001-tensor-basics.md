# 实验001：张量、交叉熵与一次参数更新

状态：completed（独立教学示例，非原始 MiniMind 训练）。

## 研究问题

是否能用确定性小样本验证 head 布局、attention dot product、next-token shift、ignore_index 和反向传播？一次 SGD 更新是否让此固定样本 loss 降低？

## 复现

- 环境：Python 3.13.5，PyTorch 2.10.0+cpu，CPU；CUDA 不可用。
- 数据：代码中定义的合成 token 序列和固定向量，不下载数据集、不用 tokenizer。
- 模型：4×4 参数表 nn.Embedding，16 个参数，零初始化，非 Transformer。
- batch=1，T=4，V=4；两个有效目标；FP32；SGD lr=0.5，一次 optimizer step。
- 不依赖随机样本，embedding 初始化随后全部覆盖为0。无 GPU-hours 或 GPU 显存测量。
- 实际测试代码 blob SHA：examples/tensor_basics.py = a1505d850f0a6244691e69894e06b67f66c05d30，tests/test_tensor_basics.py = 230bda95c33f8d656b710a37c2ac79e25211f85b。

从 minimind/ 运行：

```bash
python -m examples.tensor_basics
python -m unittest discover -s tests -v
```

实际输出：

```text
input: (1, 3, 8) heads: (1, 2, 3, 4)
scores: (1, 2, 3, 3)
loss: 1.386294 -> 1.204893 (one SGD step)
test_all_ignored ... ok
test_attention_dot ... ok
test_head_layout ... ok
test_loss_and_masked_gradient ... ok
test_update_reduces_loss ... ok
Ran 5 tests in 0.771s
OK
```

## 结论与限制

五项测试通过。观察到固定样本 loss 在一次更新后降低，符合手算初始 CE=ln(4)。这是局部算法正确性的证据，不证明泛化性能、完整模型训练、GPU 加速或上游兼容性。当前环境缺少 Transformers/datasets，因此尚未执行上游 MiniMind forward/backward、trainer 或 CUDA/ROCm 测试。下一个实验使用真实小配置 Transformer，验证因果 mask、梯度和 KV cache 一致性。
