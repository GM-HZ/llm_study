# 实验002：完整课程与真实 MiniMind 本地验收

状态：planned（本轮新增代码已编写，尚未在用户本机执行）。不要预填结果。

## 环境

| 字段 | 实际值 |
|---|---|
| git commit | 待填 |
| OS / Python / torch | 待填 |
| transformers / datasets | 待填 |
| GPU / 显存 / CUDA 或 ROCm | 待填 |
| profile / source / workspace | 待填 |
| 数据集 | tiny synthetic fixture（如更换请记录版本/许可） |
| reward model | mock 或实际本地模型，待填 |

## 验收记录

| 项目 | 命令（从 minimind/） | 结果 |
|---|---|---|
| 注释语义 | python tools/verify_annotations.py | 未运行 |
| 01–24章 | python -m examples.course_labs --all | 合并后未运行；第01章历史实测见实验001 |
| 测试 | python -m unittest discover -s tests -v | 未运行 |
| 真实原版 | python -m examples.minimind_smoke --source upstream | 未运行 |
| 真实注释版 | python -m examples.minimind_smoke --source study | 未运行 |
| 真实 trainer 全链路 | python -m tools.run_stage all --workspace runs/full-cpu --mock-reward | 未运行 |
| GPU | 上述命令增加 --device cuda:0（选相容 dtype） | 未运行 |
| DDP | 按 local-validation.md 执行 torchrun | 未运行 |
| export | python -m tools.run_stage export --workspace runs/full-cpu | 未运行 |

每项保留完整命令、日志、退出码和环境。记录 loss、有效目标、梯度、实际参数更新、tokens/s、峰值显存、wall time、GPU-hours 与失败原因；没有测量的字段留空。测试奖励或合成语料的成功只证明执行/局部数学，不证明训练质量或实际 Agent 能力。记录后续修复及对照结果，避免覆盖原始失败日志。

## 跨硬件验收补充（规范升级，未运行）

按实际实验需要参考 [设备支持矩阵](../docs/hardware-support.md)，仅填写本次涉及的设备，其他标记未测试、不支持或不适用；记录实际 backend 与 torch device。ROCm 与 NVIDIA 都可能显示 cuda:N，必须记录 CUDA/HIP 构建及物理 GPU。每种设备、功能和精度独立验收，不能复制另一设备结果。

| 后端 | 实际设备/OS/torch/driver | 实际 dtype | 真实模型 smoke | trainer/AMP | 分布式 | 性能与复现 |
|---|---|---|---|---|---|---|
| CPU | 待填 | 待填 | 未运行 | 未运行 | 未运行/不适用需说明 | 未测 |
| MPS | 待填 | 待填 | 未运行 | 待适配/审计 | 不默认支持 | 未测 |
| CUDA | 待填 | 待填 | 未运行 | 未运行 | 未运行 | 未测 |
| ROCm | 待填 | 待填 | 未运行 | 未运行 | 未运行 | 未测 |

记录 commit、命令、退出码、实际数值、atol/rtol、失败与未运行原因，以及是否发生 fallback。完整静态类型与 CI 门禁尚未配置，不能填已通过。

当前课程已升级至 V2；新一轮课程与真实数据 smoke 的单独验收见 [实验003](003-course-v2.md)。本页原有待验收状态仍保留，不将历史结果用于证明 V2。
