# MiniMind 当前设备支持与迁移计划

本页根据固定上游及现有仓库源码静态检查，记录兼容目标、候选路径和待验证项。规范版本日期 2026-12-06；本次未运行新的训练、GPU、MPS 或 ROCm 测试。全局契约见 [hardware-compatibility.md](../../docs/standards/hardware-compatibility.md)。

## 1. 当前实现事实

| 路径 | 当前行为 |
|---|---|
| [examples/course_labs.py](../examples/course_labs.py) | 24章独立实验使用 CPU 合成小样本；不是跨设备实现 |
| [examples/minimind_smoke.py](../examples/minimind_smoke.py) | 接受 --device，模型与 ID 迁移到指定设备；真实小型 dense/MoE、FP32 检查 |
| [tools/run_stage.py](../tools/run_stage.py) | 默认 CPU，透传 --device 和 --dtype（当前仅 bfloat16/float16 选项）；不提供独立 rocm/auto backend selector |
| [study/trainer/train_pretrain.py](../study/trainer/train_pretrain.py) | 默认 cuda 或 cpu；使用 cuda 专用 autocast/GradScaler；非 cuda 分支不启用 CUDA autocast |
| [study/trainer/trainer_utils.py](../study/trainer/trainer_utils.py) | 含 CUDA BF16 探测、CUDA 随机种子/缓存调用与 nccl 分布式初始化 |
| [study/trainer/train_ppo.py](../study/trainer/train_ppo.py)、其他 RL | 复用 cuda/cpu 分支和 rollout/reward 路径；不同设备的完整训练需单独验证 |

仅从 .to(device) 或 CLI 支持字符串不能推断原生 GPU 算子、完整 trainer、混合精度、分布式或性能已经兼容。

## 2. 实际状态矩阵

状态：历史部分通过＝有旧版本小样例记录，当前版本需重验；候选＝有入口但未实际运行；待适配＝通用设备契约尚未建立；专用/不适用＝当前路径的明确范围。

| 功能 | CPU | Apple MPS | NVIDIA CUDA | AMD ROCm |
|---|---|---|---|---|
| Tokenizer/JSONL/数据基础 | CPU 候选 | CPU 数据侧处理 | CPU 数据侧处理 | CPU 数据侧处理 |
| 24章教学实验 | 第01章有历史实测；完整24章待重验 | 待适配 | 待适配 | 待适配 |
| 真实 FP32 模型 smoke（dense/MoE/cache） | 候选 | 候选 | 候选 | HIP 构建下候选 |
| Pretrain/SFT/LoRA/DPO 实际 trainer | 候选 | 待适配/审计 | 候选 | 候选，需 ROCm 依赖及 AMP 验证 |
| PPO/GRPO/CISPO/Agent/蒸馏 | 候选，依赖与实际运行待验证 | 待适配/审计 | 候选 | 候选，需算子/依赖/奖励模型验证 |
| AMP | 原版 CPU 路径不启用 CUDA autocast | 待适配 | 候选 FP16/BF16 | HIP 兼容 API 候选，需真实 dtype 验证 |
| DDP | 原版 nccl 路径非 CPU Gloo 方案 | 不默认支持 | NCCL 候选 | 对应 ROCm 构建的通信候选 |
| 外部 SGLang、torch.compile、量化 kernel | 按实际功能另验 | 不默认承诺 | 按实际功能另验 | 按实际功能另验 |
| 真实性能与完整训练复现 | 未测 | 未测 | 未测 | 未测 |

第01章此前实测见 [实验001](../experiments/001-tensor-basics.md)。合并后的24章、AST verifier、真实模型 smoke、stage runner 与新设备路径尚未在本次验证；具体状态不得误写为通过。

## 3. 本地环境确认与候选命令

按设备单独安装匹配的 PyTorch 和 requirements-smoke.txt；不在同一环境随意混装 CUDA/ROCm wheel。先用以下命令确认实际构建：

```bash
python -c "import torch; print('torch:', torch.__version__); print('cuda build:', torch.version.cuda, 'hip build:', torch.version.hip); print('cuda API available:', torch.cuda.is_available(), 'count:', torch.cuda.device_count()); print('MPS built:', torch.backends.mps.is_built(), 'available:', torch.backends.mps.is_available())"
```

从 minimind/ 运行。以下是候选验证命令，不是已通过结果：

```bash
# CPU：先验证基础数学，再验证真实模型
python -m examples.course_labs --all
python -m unittest discover -s tests -v
python -m examples.minimind_smoke --source study --device cpu

# Apple MPS：仅在 is_available=True 后探索真实 FP32 smoke；
# 失败保留算子/设备错误，不启用 CPU fallback 来宣称通过
python -m examples.minimind_smoke --source study --device mps

# NVIDIA CUDA：cuda build 非空、hip build 为空，且可用 GPU
python -m examples.minimind_smoke --source study --device cuda:0

# AMD ROCm：必须确认 hip build 非空且 torch.cuda.is_available=True；
# 注意 PyTorch 仍使用 cuda:0，而不是 rocm:0 或 hip:0
python -m examples.minimind_smoke --source study --device cuda:0
```

MPS 完整 trainer 不作为当前推荐路径；先验证 FP32 模型及算子再实施适配。CUDA/ROCm trainer 单独按 [本地验证指南](local-validation.md) 运行，选硬件支持的 float16/bfloat16、独立 workspace；当前原版可能进行 BF16 到 FP16 回退，应记录实际选择，未来自主实现须按全局显式 fallback 规则改造。不要把上述相同 cuda:0 命令理解为两个厂商同时被验证。

## 4. 迁移顺序（计划）

1. 保持原始/注释基线，建立真实 CPU 测试与类型/命名重构基线。
2. 自主代码建立最小 typed backend/precision 配置与探测；CPU、MPS、CUDA、ROCm 明确选择和失败策略。
3. 通用课程按功能解除硬编码 CPU 或明确保留 CPU 数学参考；添加 MPS/CUDA/HIP 的独立 tensor、Dense/MoE、KV cache 数值对照。
4. 在自主 trainer 或明确改写分支统一设备迁移、AMP、dtype、随机状态、checkpoint、日志/计时与资源统计，逐阶段验证训练。
5. 适用时扩展 DDP、fused kernel、编译、RL rollout/服务与真实性能。设备专用路径不强行全平台支持。

每个阶段按 feature/backend/dtype 保存实测环境和结果。未提供设备时只实现与记录候选路径，不能声称完成硬件适配。后续验证记录填入 [实验002](../experiments/002-local-validation.md) 或独立实验。
