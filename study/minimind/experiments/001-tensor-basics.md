# 实验001：张量、交叉熵与一次参数更新

状态：completed（合并前的独立教学示例历史实测，非原始 MiniMind 训练）。

> 归档说明：历史结果对应 [初始实现 commit fcad08e](https://github.com/GM-HZ/llm_study/tree/fcad08eaf604965c95ec8c05f838ddba168c0c40/minimind)。下方原始命令、源码 blob SHA 和日志均保留，不代表本轮合并已通过测试。当前 V2 第01章实现位于 [fundamentals.py](../examples/fundamentals.py)，由 [course_labs.py](../examples/course_labs.py) 统一调用，测试迁入 [test_course_labs.py](../tests/test_course_labs.py)。请使用 `python -m examples.course_labs --chapter 1` 和 `python -m unittest discover -s tests -v` 重验。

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

五项测试通过。观察到固定样本 loss 在一次更新后降低，符合手算初始 CE=ln(4)。这是局部算法正确性的证据，不证明泛化性能、完整模型训练、GPU 加速或上游兼容性。当前环境缺少 Transformers/datasets，因此尚未执行上游 MiniMind forward/backward、trainer 或 CUDA/ROCm 测试。后续完整验收入口见 [实验002](002-local-validation.md)。
