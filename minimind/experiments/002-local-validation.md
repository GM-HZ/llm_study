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
| 第01章 | python -m examples.tensor_basics | 本轮未运行；前次通过见实验001 |
| 02–24章 | python -m examples.course_labs --all | 未运行 |
| 测试 | python -m unittest discover -s tests -v | 未运行 |
| 真实原版 | python -m examples.minimind_smoke --source upstream | 未运行 |
| 真实注释版 | python -m examples.minimind_smoke --source study | 未运行 |
| 真实 trainer 全链路 | python -m tools.run_stage all --workspace runs/full-cpu --mock-reward | 未运行 |
| GPU | 上述命令增加 --device cuda:0（选相容 dtype） | 未运行 |
| DDP | 按 local-validation.md 执行 torchrun | 未运行 |
| export | python -m tools.run_stage export --workspace runs/full-cpu | 未运行 |

每项保留完整命令、日志、退出码和环境。记录 loss、有效目标、梯度、实际参数更新、tokens/s、峰值显存、wall time、GPU-hours 与失败原因；没有测量的字段留空。测试奖励或合成语料的成功只证明执行/局部数学，不证明训练质量或实际 Agent 能力。记录后续修复及对照结果，避免覆盖原始失败日志。
