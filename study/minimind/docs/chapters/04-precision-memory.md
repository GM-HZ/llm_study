# 第04章：GPU、显存与混合精度

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

显存能装下模型与能够高效训练是两件事。训练的激活、梯度、优化器状态和临时 buffer 共同决定峰值。

前置知识：张量 dtype/device、GPU 与 CPU 的存储/计算差异。

## 2. 直觉、数学与手算

N 个 FP32 权重占4N字节，FP16/BF16占2N。若参数、梯度及两个 AdamW moment 均 FP32，静态下限约16N字节，未含激活、master copy、allocator/通信；64M 参数约1.024GB十进制。FP16 最大有限值65504，1e5转FP16为Inf，BF16仍可表示近似值。

## 3. 从手算到具体实现

配套源码：[fundamentals.py](../../examples/fundamentals.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 浮点表示与内存

FP32 有1个符号位、8个指数位、23个尾数字段位；FP16 为1/5/10；BF16 为1/8/7。指数决定动态范围，尾数决定相对精度。因此 BF16 可表示 1e5 附近但较粗，FP16 最大有限数65504，直接转换 1e5 溢出。将 Inf 转回 FP32 不会恢复原值。

64M 参数的简化 FP32 AdamW 静态估算：权重256MB、梯度256MB、m/v 各256MB，共1024MB（十进制），约0.954GiB。实际还有激活、临时张量、allocator、通信和可能的 master weights；这不是显存实测。

Loss scaling：L=(w−1)²，w=2，真实梯度2。乘 scale=128 得 scaled gradient=256，再除128还原2。先 unscale 再 clip，否则裁剪阈值对应错误尺度。真正的 FP16 AMP 还检查溢出、跳过 step、调整 scale。

```python
large_value: torch.Tensor = torch.tensor([1e5], dtype=torch.float32)
half_value: torch.Tensor = large_value.to(torch.float16)
bfloat_value: torch.Tensor = large_value.to(torch.bfloat16)
```

本章是 CPU 精度数学，不要求移植到 MPS/CUDA/ROCm；真实 GPU AMP 按 [设备支持](../hardware-support.md) 选用现有 trainer。不要将 torch.cuda API 存在误作 NVIDIA 识别或低精度保证。

## 4. 真实源码定位

- [`trainer/trainer_utils.py`](../../study/trainer/trainer_utils.py)：resolve_dtype：CUDA BF16 原生支持检测与 FP16 回退。原始对照：[upstream](../../upstream/trainer/trainer_utils.py)。
- [`trainer/train_pretrain.py`](../../study/trainer/train_pretrain.py)：autocast_ctx、GradScaler、clip_grad_norm_。原始对照：[upstream](../../upstream/trainer/train_pretrain.py)。
- [`model/model_minimind.py`](../../study/model/model_minimind.py)：RMSNorm.forward 与 Attention.forward 的不同 FP32 cast 位置。原始对照：[upstream](../../upstream/model/model_minimind.py)。

## 5. 工程实现与边界

autocast 是算子策略，不意味着所有权重变半精度。FP16 scaler 放大 loss 并检查溢出，BF16 通常不需要。训练可用 gradient checkpoint、microbatch、FSDP/ZeRO 减少不同种类的内存。CUDA allocated/reserved 与 nvidia-smi 占用不是同一口径；基准需 warmup 和同步。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 4
```

完整实现：[examples/fundamentals.py](../../examples/fundamentals.py) 中的 `lab04`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab04 检查 FP16/BF16 范围和元素字节；实际 GPU 需自行运行 profiler、max_memory_allocated，记录 dtype/seq/batch。

## 7. 专家进阶与独立练习

比较 prefill attention 算量与激活内存；解释为什么低精度 matmul 后 cast 并不能修复已经溢出的 score。

**练习与答案。** 100M 个 FP16 参数裸权重200MB；若参数、梯度和两阶 moment 都 FP32，则静态约1600MB。能否由此判断16GB可以训练多长序列？不能，激活与 attention/序列、batch、精度等相关。验收：解释 cast 的先后顺序、loss scaling 与 unscale/clip。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
