# 硬件、设备与后端兼容规范

继承 [AGENTS.md](../../AGENTS.md)。目标是在同一个 LLM 学习与实验体系内支持 **CPU、Apple MPS、NVIDIA CUDA、AMD ROCm**，同时保留高性能厂商专用路径。兼容目标不等于当前各模块均已适配或测试。实际支持取决于具体设备、OS、驱动、PyTorch 构建、依赖版本、dtype、算子和功能。

## 1. 设备与物理后端不是同一个概念

| 后端身份 | 主要场景 | PyTorch device | 识别与限制 |
|---|---|---|---|
| CPU | 无 GPU 的教学、数学参考、CI | cpu | FP32 通用基线，FP64 参考按需；低精度需实际支持 |
| Apple MPS | macOS Metal GPU、Apple Silicon 本地实验 | mps | torch.backends.mps.is_built()/is_available()；不支持 FP64 tensor；其他算子与 AMP 依版本实测 |
| NVIDIA CUDA | NVIDIA GPU 训练/推理 | cuda:N | torch.cuda.is_available() 且 CUDA 构建；按卡、驱动、compute capability 与 dtype 验证 |
| AMD ROCm (HIP) | 受支持的 AMD GPU 训练/推理 | cuda:N | HIP 构建复用 torch.cuda；torch.version.hip 非空，不能仅看 device.type == "cuda" 就认定 NVIDIA |

ROCm 版 PyTorch 不是通过 `torch.device("rocm")` 或 `torch.device("hip")` 使用 GPU。外部 CLI 可以设计 rocm 作为逻辑后端选择，但必须先确认 HIP 构建并映射到 cuda:N。也不要通过 GPU 名称字符串推断所有能力。

Apple MPS 与 CPU 可能共享统一内存；这不意味着所有内存可安全用于模型，也不能把 MPS 统计与独立 GPU 的 VRAM 统计直接等同。AMD 支持范围需核对 AMD 官方 GPU/OS/驱动/ROCm/PyTorch 组合，而不是所有 AMD GPU 一概支持。

官方技术依据（核对日期 2026-12-06；实际开发以安装版本文档为准）：

- [PyTorch HIP/ROCm semantics](https://docs.pytorch.org/docs/stable/notes/hip.html)：CUDA API 复用、HIP 构建识别和后端差异。
- [PyTorch MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html)：设备检查、Tensor/Module 迁移。
- [PyTorch MPS 环境变量](https://docs.pytorch.org/docs/stable/mps_environment_variables.html)：诊断性 fallback 与内存控制。
- [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html)：按 device_type 的 autocast/scaler 契约。
- [PyTorch 安装入口](https://pytorch.org/get-started/locally/)、[AMD ROCm PyTorch 安装指南](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)：选择实际支持的 wheel/环境。

## 2. 统一设备选择与能力探测

自主代码采用显式设备策略，尽量集中在最小 device/backend helper 中；不要为简单实验先构建复杂硬件抽象。以下为新增/重构目标接口，而非现有 CLI 的已实现功能：

- 逻辑 backend：cpu / mps / cuda / rocm / auto；torch device：cpu、mps、cuda:N。实际 CLI 可使用 --backend 与 --device，也可采用模块已有设备参数加明确厂商校验；必须无歧义、在 README 中列出支持的值。
- 默认 CPU 小样例安全运行；auto 的优先顺序由模块明确，设备选中后打印实际选择。显式请求不可用时提前失败并解释原因，不静默换后端、dtype 或计算算法。
- 仅在存在明确可接受的回退路径并由用户选用时 fallback；记录 requested/actual device、precision、kernel、原因及影响。MPS 的 CPU fallback 环境变量仅用于诊断等显式模式，不能用于证明 MPS 原生支持或比较纯 MPS 性能。
- 在运行任何大模型分配前检查 device index、实际后端、依赖及必要算子。不要把 is_available 当成所有算子/dtype/AMP/分布式支持的证明；需要小样本 forward/backward/更新探测。
- 输出 OS/架构、Python/PyTorch、CUDA/HIP runtime、设备名称与 index、dtype、关键算子/依赖、实际后端。版本未知时记录 unknown；不猜测。

示意探测（无模型分配；未在四种真实设备上运行，不是现有公共 API）：

```python
from dataclasses import dataclass
from typing import Literal

import torch

HardwareBackend = Literal["cpu", "mps", "cuda", "rocm"]


@dataclass(frozen=True)
class BackendAvailability:
    backend: HardwareBackend
    device_count: int
    is_available: bool


def detect_backends() -> tuple[BackendAvailability, ...]:
    """检查 PyTorch 可见设备与构建身份；不保证任意算子可用。"""
    available_backends: list[BackendAvailability] = [
        BackendAvailability("cpu", 1, True)
    ]
    mps_available: bool = torch.backends.mps.is_available()
    available_backends.append(
        BackendAvailability("mps", int(mps_available), mps_available)
    )

    gpu_available: bool = torch.cuda.is_available()
    gpu_count: int = torch.cuda.device_count() if gpu_available else 0
    is_rocm_build: bool = torch.version.hip is not None
    is_cuda_build: bool = (
        torch.version.cuda is not None and not is_rocm_build
    )
    available_backends.extend([
        BackendAvailability(
            "cuda", gpu_count if is_cuda_build else 0,
            gpu_available and is_cuda_build,
        ),
        BackendAvailability(
            "rocm", gpu_count if is_rocm_build else 0,
            gpu_available and is_rocm_build,
        ),
    ])
    return tuple(available_backends)
```

## 3. 设备无关的计算契约

- Tensor/Module/parameter/buffer/labels/mask/indices 在同一实际计算设备上；创建中间 tensor 优先根据输入的 device/dtype 或明确的 device context，不硬编码 cuda，不误把整数 ID cast 为浮点。
- 自主通用代码用 model.to(device)、tensor.to(device)；禁止到处散落 .cuda()、torch.cuda.set_device、厂商专用 stream/event、CUDA autocast 或无保护的 GPU 库导入。ROCm 共用 torch.cuda API 的部分放在已确认支持的 backend 分支。
- 不在 import 时选择全局 device/dtype、初始化 GPU/进程组或加载权重。CPU 可运行路径不能要求安装 CUDA、ROCm、Triton、FlashAttention 等厂商/优化扩展；可选依赖按功能和设备延迟加载。
- 算法尽量先用通用 PyTorch 算子；保留纯数学/CPU FP32 参考，再按实际设备选择 SDPA、FlashAttention、Triton、CUDA、HIP/ROCm、Metal 等优化。不能假设同一 SDPA API 在各设备调用同一 kernel。
- 不强制 CUDA 专用课题兼容所有设备。明确专用模块、必要依赖和支持矩阵；不支持的路径提示明确，若有 CPU 参考则只验证数学，不把它称为原生高性能实现。
- 保留 checkpoint 的结构、dtype 和 tokenizer 契约，按可信文件及 map_location 加载；跨设备加载、optimizer 状态迁移、随机状态与恢复策略单独验证。权重迁移不保证精确续训。

## 4. dtype、AMP 与数值稳定

| 设备 | 建议起步 | 进阶路径 |
|---|---|---|
| CPU | FP32；必要时 FP64 数学参考 | BF16/其他低精度仅在相应构建和算子支持时试验 |
| MPS | FP32；小模型 smoke | FP16/BF16 视 macOS、PyTorch、算子及 AMP 支持探测；不要在 MPS 创建 FP64 tensor |
| CUDA | FP32 正确性基线 | FP16、BF16、TF32、FP8 等按具体 GPU、torch/依赖和算子支持选择 |
| ROCm | FP32 正确性基线 | FP16/BF16/其他精度按具体 AMD GPU、ROCm 与实际算子支持选择 |

FP16 溢出、GradScaler、FP32 累积、BF16 原生支持、matmul/softmax/loss 的 cast 位置均需明确。统一优先使用受当前 PyTorch 版本支持的 torch.amp/autocast device_type 接口，必要时兼容旧版本；不能直接为所有设备启用 torch.cuda.amp。探测 autocast/GradScaler 与实际训练路径；若某后端未验证 AMP，则先运行 FP32 或明确拒绝显式混合精度请求。TF32/FP8/INT8/INT4、fused optimizer、flash kernel 的能力不能按 GPU 显存或品牌推定。

精度、算子 fallback 和数据迁移都可能改变性能与结果。对相同算法用明确容差比较 forward、loss、grad、step 及推理结果；不要求跨硬件位级一致。

## 5. 资源、计时、并行与依赖

| 功能 | CPU | MPS | CUDA | ROCm |
|---|---|---|---|---|
| 时间测量 | perf_counter | 设备同步后 wall time；可用 torch.mps.synchronize | CUDA event 或同步 wall time | HIP 构建下相应 torch.cuda API，先确认功能 |
| 内存 | 进程 RSS 等 | 当前 tensor/driver allocation、统一内存口径；不伪造 peak | torch.cuda allocator allocated/reserved/peak 等 | HIP 下相应 API，核查实现与口径 |
| 多设备通信 | Gloo 等适用路径 | 不假定 MPS 多卡训练可用 | NCCL（已安装且实际可用） | 对应 ROCm 构建的 NCCL 接口/RCCL 或受支持后端，实测 |
| 高性能内核 | CPU vectorized / reference | PyTorch MPS/Metal 实际支持路径 | CUDA/Triton/兼容 fused kernels | HIP/ROCm 及兼容 kernel，实际版本与设备验证 |

计时需 warmup、合适同步与实际重复；正常热路径避免无意义同步。日志注明 memory metric 的定义及单位。GPU-hours 对 GPU 才有意义；CPU/MPS 的计量与成本按实际资源定义。DDP/TP/PP/EP/FSDP 分别记录 world size、rank、分片、collective 与失败恢复；不能把一个设备的支持直接扩展到其他后端。

依赖按模块与 backend 隔离，记录实际 Python/PyTorch/驱动/系统及可复现安装方案。优先遵循官方安装选择器；不要用一个硬编码 CUDA wheel 覆盖 CPU/MPS/ROCm。依赖锁可按 OS、架构及后端分开；不盲目升级、强制降级或为单一设备破坏另一个设备的环境。厂商硬件兼容表是资格依据，实际 smoke test 是本仓库兼容性依据。

## 6. 每个模块维护设备矩阵与验收记录

每个模块明确使用设备的功能范围，例如 tokenizer、数学参考、dense forward/backward、MoE、KV cache、pretrain/SFT、RL、AMP、分布式、compile、特定 kernel、评测/导出。按 feature × backend × dtype 记录：

| 状态 | 含义 |
|---|---|
| Target | 设计目标，尚未实现相应适配 |
| Candidate / Not run | 有候选路径，尚未在真实环境验证 |
| Verified | 记录具体 commit、设备、系统、版本、dtype、命令和真实通过结果 |
| Failed / Blocked | 实际失败或无法测试，保留原因 |
| Unsupported / Not applicable | 明确限制或该功能与此设备无关，说明依据 |

推荐验收顺序：环境探测 → CPU 数学参考/单测 → 各后端小型 tensor 运算 → 真实模型 forward/CE/backward/optimizer → 因果 mask/KV cache/MoE → checkpoint → 数据与训练集成 → AMP/compile/多卡/性能（按实际能力）。在设备没有 GPU 的情况下可提交适配代码和本地验证命令，但标为未验证。MPS/CUDA/ROCm 的验证结果不能相互替代。

根 AGENTS.md 规定统一目标，局部 AGENTS.md 与模块 README/设备矩阵记载真实支持及入口。设备兼容性的具体代码改造、测试和质量门禁部署必须另行执行，不能因本规范发布就宣称四个后端已支持。
