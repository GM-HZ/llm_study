# 硬件与设备兼容规范（按需适配）

继承 [AGENTS.md](../../AGENTS.md) 的「重理解，轻抽象」原则。**本仓库不是跨平台计算框架。** CPU、Apple MPS、NVIDIA CUDA、AMD ROCm 是需要考虑的设备环境，不要求每个项目支持全部设备。

## 1. 按项目确定实际范围

- 通用 PyTorch 教学和数学参考优先保持 CPU FP32 可运行；能够通过少量修改支持其他设备时，按实际学习、实验或使用需求适配。
- CUDA Graph、Triton、FlashAttention、HIP、Metal 等专用课题可以只支持相关后端。不要为了跨平台而改写核心算法、增加无关依赖或引入通用框架。
- 优先现有 CLI、局部设备变量和 PyTorch 原生 API（torch.device、model.to(device)、tensor.to(device)）。根据实际输入创建中间张量，确保参数、buffer、标签、mask、索引的设备和 dtype 合理一致。
- 不预建 DeviceContext、DeviceManager、BackendFactory、KernelDispatcher、MemoryAllocator、PrecisionPolicy 或统一计时、AMP、分布式层。确有当前问题时才增加最小局部辅助函数，不要求各模块共享硬件接口。

## 2. 必须知道的后端差异

| 后端 | PyTorch device | 注意事项 |
|---|---|---|
| CPU | cpu | 通用参考优先 FP32；数学梯度检查可用 FP64 |
| Apple MPS | mps | 检查 torch.backends.mps.is_available()；不支持 FP64 tensor，AMP、BF16、算子与系统版本有关 |
| NVIDIA CUDA | cuda:N | 检查 torch.cuda.is_available() 与 CUDA 构建；精度、内核按型号/驱动实测 |
| AMD ROCm / HIP | cuda:N | ROCm 构建复用 torch.cuda API，通过 torch.version.hip 区分 NVIDIA CUDA；核对 GPU、OS、ROCm 和 PyTorch 版本 |

ROCm PyTorch 的设备名称不是 rocm:0 或 hip:0。Apple MPS 统一内存与独立 GPU VRAM 的统计口径不能直接等同。API 可用不代表所有算子、精度或完整训练可用。

按实际后端使用官方 PyTorch 安装方式；CPU 路径不要无条件依赖厂商 GPU 扩展。需要时才区分 autocast/GradScaler、同步、内存 API、随机状态和分布式通信。MPS 不沿用 CUDA AMP/NCCL 的假设；ROCm 通信和优化内核需单独核对，不因 torch.cuda 存在就假设兼容。CPU FP32 参考不证明任何 GPU 专用内核通过。

## 3. 最小适配与验证

1. 明确本次需要的设备、功能与精度；不涉及其他后端时不额外改造。
2. 先尝试直接使用原生设备与算子；必要时加小范围条件分支、设备检查或明确错误提示。显式请求不支持的设备/精度应失败，不静默切换 CPU、降低精度或更换算法；若已有显式 fallback，记录实际路径。
3. 用实际目标设备运行相关小样例、数值/梯度测试或必要的模型/训练/推理 smoke。没有相应设备时标记「未验证」，不为凑齐四种后端而编写空适配层或伪造通过。
4. README 或已有文档简要说明支持范围、依赖、命令、未验证项和限制。仅在确有多功能、多后端差异时维护简明矩阵。实际性能、AMP、DDP、cache、checkpoint 跨设备等仅在相关研究任务中测量与验证；不要求每次执行全部测试。

「已验证」「候选/未测试」「不支持」「不在当前范围」必须区分。有设备参数或 GPU 可见不等于完整功能已验证。对实际测试记录必要的硬件、OS、torch/驱动、dtype、命令和结果。

原始第三方源码及纯注释镜像保持行为不变；需要适配时在自主实现或明确的学习改写中进行。优先保留原项目设计思想，不为本仓库硬件统一而重写上游。

## 4. 官方参考（需要时查阅）

- [PyTorch 安装入口](https://pytorch.org/get-started/locally/)
- [PyTorch HIP/ROCm semantics](https://docs.pytorch.org/docs/stable/notes/hip.html)
- [PyTorch MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html)
- [PyTorch MPS 环境变量](https://docs.pytorch.org/docs/stable/mps_environment_variables.html)
- [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html)
- [AMD ROCm PyTorch 安装指南](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)

版本及硬件支持以实际安装环境和官方对应版本文档为准。本文定义轻量兼容原则，不代表新增设备实现或任何新测试已通过。
