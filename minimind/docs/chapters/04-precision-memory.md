# 第04章：GPU、显存与混合精度

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

显存能装下模型与能够高效训练是两件事。训练的激活、梯度、优化器状态和临时 buffer 共同决定峰值。

前置知识：张量 dtype/device、GPU 与 CPU 的存储/计算差异。

## 2. 直觉、数学与手算

N 个 FP32 权重占4N字节，FP16/BF16占2N。若参数、梯度及两个 AdamW moment 均 FP32，静态下限约16N字节，未含激活、master copy、allocator/通信；64M 参数约1.024GB十进制。FP16 最大有限值65504，1e5转FP16为Inf，BF16仍可表示近似值。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
x = torch.tensor([1e5], dtype=torch.float32)
print(x.to(torch.float16), x.to(torch.bfloat16))
# cast 之后的 Inf 无法靠再转 FP32 恢复。
```

## 4. 真实源码定位

- [`trainer/trainer_utils.py`](../../study/trainer/trainer_utils.py)：resolve_dtype：CUDA BF16 原生支持检测与 FP16 回退。原始对照：[upstream](../../upstream/trainer/trainer_utils.py)。
- [`trainer/train_pretrain.py`](../../study/trainer/train_pretrain.py)：autocast_ctx、GradScaler、clip_grad_norm_。原始对照：[upstream](../../upstream/trainer/train_pretrain.py)。
- [`model/model_minimind.py`](../../study/model/model_minimind.py)：RMSNorm.forward 与 Attention.forward 的不同 FP32 cast 位置。原始对照：[upstream](../../upstream/model/model_minimind.py)。

## 5. 工程实现与边界

autocast 是算子策略，不意味着所有权重变半精度。FP16 scaler 放大 loss 并检查溢出，BF16 通常不需要。训练可用 gradient checkpoint、microbatch、FSDP/ZeRO 减少不同种类的内存。CUDA allocated/reserved 与 nvidia-smi 占用不是同一口径；基准需 warmup 和同步。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 4
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab04`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab04 检查 FP16/BF16 范围和元素字节；实际 GPU 需自行运行 profiler、max_memory_allocated，记录 dtype/seq/batch。

## 7. 专家进阶与独立练习

比较 prefill attention 算量与激活内存；解释为什么低精度 matmul 后 cast 并不能修复已经溢出的 score。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
