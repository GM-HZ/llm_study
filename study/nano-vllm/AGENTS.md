# nano-vLLM 模块学习与研发规范

继承仓库根 [AGENTS.md](../../AGENTS.md) 与按任务适用的专项规范。以轻量 LLM 推理引擎为真实源码学习对象，区分数学/调度参考、原有上游实现、独立教学改写和高性能专用内核。

## 源码与学习入口

从 [README.md](README.md)、docs/chapters/、nanovllm/engine/、nanovllm/layers/ 与对应测试/示例定位。保留 [LICENSE](LICENSE) 及来源；后续应补齐固定上游版本与改写差异，不能假定现有目录已经是完整原版镜像。新改自主代码须遵守类型、命名、四级注释、实际数值、参考/优化对照、调试观测和学习验收要求。

## 设备边界（静态检查，未运行验证）

当前 [model_runner.py](nanovllm/engine/model_runner.py) 含 CUDA 默认设备、CUDA Graph、torch.cuda 内存与同步、NCCL；[attention.py](nanovllm/layers/attention.py) 使用 Triton 和 flash_attn varlen/KV cache 接口。因此实际推理主链是 NVIDIA CUDA 导向的专用实现。不能凭 torch.cuda API 存在、Triton 可安装或 CPU 有数学实现宣称其他设备兼容。

| 后端 | 当前范围与状态 |
|---|---|
| CPU | 可规划/验证独立数学、调度与 cache 管理参考；原始完整 GPU 推理路径不作为 CPU 支持 |
| MPS | 原始 CUDA/flash_attn 路径不适用；需独立 backend 与算子适配 |
| CUDA | 原有目标路径，仍需按 GPU、torch、Triton、flash_attn、dtype、compile/graph 与模型配置实际验证 |
| ROCm | 未验证，HIP 构建虽然复用 cuda:N，仍需检查 kernel、依赖、graph、通信和实际兼容 |

按需适配，不追求全平台兼容；真实支持与未验证状态严格区分，详见 [全局硬件规范](../../docs/standards/hardware-compatibility.md)。可保留有教学价值的数学/调度参考，原始 CUDA 主路径允许仅支持 NVIDIA；不为 MPS/ROCm 预建 backend 接口、替代实现或迁移计划，只有具体研究需求才适配。新增设备支持需检查 prefill/decode、PagedAttention、KV cache、连续 batch、TP、graph、采样与数值一致性，并记录 TTFT/TPOT、吞吐和内存等实际指标。不要修改 CUDA 专用路径或引入不必要依赖只为表面兼容。

本次仅新增模块规则和真实设备边界说明，未改变 nano-vLLM 源码，也未执行新增设备测试。
