# 数学推导、实际数据与参考实现

继承 [AGENTS.md](../../AGENTS.md)，与 [文档与四级注释](documentation-and-comments.md)、[类型与命名](python-code-style.md) 一起使用。目标是从公式和手算一直追踪到真实执行，而不是仅熟悉 API 名称。

## 1. 六层计算契约

| 层 | 要求 |
|---|---|
| 数学问题 | 输入/输出集合、目标函数、约束、成立条件、符号与单位 |
| 数学推导 | 从定义到公式，逐步解释等价变换、近似及其条件 |
| 代码映射 | 对应真实模块、函数、中间变量和具体算子 |
| 张量形状 | 前后 shape、轴语义、广播/收缩/归约、全局/局部、layout |
| 实际数值 | 有界小样例，展示关键中间矩阵/向量及其真实元素 |
| 梯度与工程 | 梯度路径、可微/不可微部分、稳定性、复杂度、内存访问、设备差异 |

不能用抽象 shape 代替实际数值，也不能用手算样例代替完整算法契约。纯前向、离散采样或 tokenizer 无相应梯度时，明确说明不适用。重要公式注明论文/标准文档/固定源码出处、版本与适用条件。手算、理论推导、实际程序输出分别标记。

## 2. 示例：QK 转置与缩放

以下为教学手算，不是模型运行日志。设单 batch、单 head、Tq=Tk=Dh=2：

- Q = [[1,2],[3,4]]，K = [[2,1],[0,3]]。
- Kᵀ = [[2,0],[1,3]]，转置交换 key 位置与特征轴。
- QKᵀ = [[4,6],[10,12]]；其中 s[0,1] = 1×0+2×3=6。
- 除以 sqrt(2) 后 shape 不变。沿 key 位置归一化前还须按任务应用 mask。

一般形式 scores[b,h,i,j]=Σ_d Q[b,h,i,d]·K[b,h,j,d]/sqrt(Dh)，Dh 是收缩轴，B/H 保留，i/j 分别表示 query/key 位置。缩放是在常见独立、近似同方差假设下控制点积方差，不保证结果限制在0到1。

阅读真实 GQA 时先核对 Hq、Hkv、每组对应关系和 cache 布局；不把此标准等 head 示例冒充 GQA。

## 3. 核心算法不黑盒化

首次讲解 Attention、Softmax、Cross Entropy、RMSNorm、RoPE、AdamW、MoE 路由、LoRA、DPO、PPO/GAE、GRPO/CISPO、蒸馏等核心内容时，必须解释：

1. 原理和计算步骤、输入输出以及何时使用。
2. 公式、代码与小样本中间数值对应关系。
3. 数值稳定性、梯度、mask、归约、空输入和异常边界（适用时）。
4. 原理级可执行参考实现或本仓库可运行参考实现的准确链接。
5. 与标准库/上游实现的对照测试及容差；不把高级 API 的使用当作理解证明。

例如 CE 需要解释 logsumexp(z)-z_target、为什么输入 logits、ignore_index、有效目标数及梯度 (p-one_hot)/N_valid。均匀4类时 CE=ln4；若2个有效目标，则目标类别梯度为-0.375，其他类0.125，被忽略位置0。避免直接 exp 大 logits；全忽略样本要明确定义报错或处理策略。

以下是独立、稳定的 CE 参考示例，仅为说明规范，尚未执行；不含 label smoothing/class weights 等高级路径：

```python
import torch


def compute_reference_cross_entropy(
    logits: torch.Tensor,
    target_token_ids: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """[N,V] 浮点 logits 与 [N] int64 目标 -> FP32 标量有效目标平均。

    N=已经对齐的预测位置数，V=词表大小。目标为 [0,V) 或 ignore_index，
    device 一致。本函数不做 next-token shift；空监督明确报错。
    """
    if (
        logits.ndim != 2
        or logits.shape[-1] == 0
        or not logits.is_floating_point()
        or target_token_ids.shape != logits.shape[:1]
        or target_token_ids.dtype != torch.long
        or target_token_ids.device != logits.device
    ):
        raise ValueError("incompatible logits and targets")

    # [N] -> [N_valid]：只选有效目标，避免 gather 访问 -100。
    valid_target_mask: torch.Tensor = target_token_ids != ignore_index
    valid_targets: torch.Tensor = target_token_ids[valid_target_mask]
    if valid_targets.numel() == 0:
        raise ValueError("no supervised targets")
    if bool(((valid_targets < 0) | (valid_targets >= logits.shape[-1])).any()):
        raise ValueError("target ID outside vocabulary")

    valid_logits: torch.Tensor = logits[valid_target_mask].float()  # [N_valid,V]
    # 沿 V 稳定归约，logsumexp(z) - z_y，不显式 exp 大 logits。
    log_normalizers: torch.Tensor = torch.logsumexp(valid_logits, dim=-1)
    target_logits: torch.Tensor = valid_logits.gather(
        dim=-1, index=valid_targets.unsqueeze(-1),
    ).squeeze(-1)  # [N_valid,V] gather [N_valid,1] -> [N_valid]
    token_losses: torch.Tensor = log_normalizers - target_logits
    return token_losses.mean()  # 标量；分母为 N_valid，梯度只到有效 logits。
```

教学验证可比较 `torch.nn.functional.cross_entropy` 的 forward 与 autograd 梯度。CPU 上的小样例可额外使用 FP64/有限差分作为参考；不要将 MPS 不支持的 FP64 参考强行迁移到 MPS。运行时 bool 检查可能 GPU 同步，热路径须评估其开销。

## 4. 从参考实现到优化实现

| 版本 | 定位 | 验收 |
|---|---|---|
| V1 数学参考 | 手算、Python 循环或最基本算子 | 小输入与公式一致 |
| V2 向量化 | PyTorch/NumPy tensor，清晰的轴与中间量 | 对 V1 数值及适用梯度一致 |
| V3 工程实现 | batch、cache、低精度、状态与并行 | 对 V2 关键不变量与集成一致 |
| V4 高性能 | fused kernel、Triton/CUDA/HIP/Metal 等 | 说明设备约束，正确性与真实性能对照 |

按研究目标实现必要版本，不强制无关的低层重写。比如 FlashAttention 研究先建立显式 attention 和 online softmax 的分块参考，再讨论 HBM/SRAM 数据搬运及 fused kernel。每次优化说明原瓶颈、理论变化（FLOPs/字节/通信）、误差和梯度、实测、适用 shape/dtype/硬件及回退路径。

没有实际 profiler 或内核证据时，不把调用 SDPA 等高级 API 描述成必然使用某个 GPU kernel。完整的研究记录见 [研究与实验规范](research-and-experiments.md)，设备要求见 [硬件兼容规范](hardware-compatibility.md)。
