# MiniMind 模块学习与研发规范

继承仓库根 [AGENTS.md](../AGENTS.md) 及其九项专项规范。目标是从零理解、独立实现并验证完整 LLM 训练流程，不仅运行现成脚本。

## 1. 版本、职责与学习路径

- [upstream/](upstream/) 是 [UPSTREAM.md](UPSTREAM.md) 固定的第三方文本基线，不修改算法、命名、类型或设备行为；保留 Apache-2.0 及来源。
- [study/](study/) 是仅增加 STUDY 注释的可逆镜像，保持原始文本/AST 契约；具体约束见 [study/AGENTS.md](study/AGENTS.md)。不能在此混入 typed、命名重构或硬件适配。
- examples/ 为自主教学参考与真实模型 smoke，tools/ 为运行/评测辅助，tests/ 为数值、梯度、状态、schema 和集成验证；这些新增/修改代码必须遵守全局类型、命名、架构与硬件规范。若需要完整的 typed/跨平台 MiniMind 改写版，采用独立明确的自主实现或实验分支，记录与上游的差异。
- docs/ 包含 [架构](docs/architecture.md)、[源码地图](docs/source-map.md)、[训练时序](docs/training-sequence.md)、[张量契约](docs/tensor-shapes.md)、[24章课程](README.md)；开始任务先读对应文档与真实代码。不要把普通 MHA 的形状套到 GQA。
- 每章按全局教学流程组织，提供手算实际数值、数学与代码映射、必要的原理级参考、可观测中间量、常见错误、独立练习及五级能力验收。已有24章保留，但新增要求逐章迁移，不宣称已经全部符合新版规范。
- 统一运行入口为 examples.course_labs（lab01–lab24）。未来按知识领域拆分实现也须保持 CLI/章节注册契约，避免全部代码集中到巨型文件。
- experiments/ 保存真实命令、配置、版本、数据、硬件、结果及失败，runs/ 保存本地重型产物；不将语料、权重、缓存或凭据提交 Git。mock reward 仅为 wiring 测试。

## 2. 硬件兼容与适配边界

继承 [硬件与设备兼容规范](../docs/standards/hardware-compatibility.md)，本模块实际状态见 [设备支持矩阵](docs/hardware-support.md)。

- 自主通用训练/推理的目标为 CPU、MPS、CUDA、ROCm；先建立 CPU FP32 参考，再逐个真实后端验证，记录 dtype、算子、forward/backward、更新、cache、MoE、checkpoint 与阶段集成结果。
- 当前 course_labs.py 固定 CPU，真实 minimind_smoke.py 接收 PyTorch device 参数，stage runner 将 device 传给上游 trainer。参数可传不等于设备已支持；新统一 backend/precision helper 和设备 CLI 尚未实现。
- AMD ROCm 使用 HIP 构建的 cuda:N；NVIDIA 与 AMD 必须区分实际 runtime。MPS 不沿用 CUDA AMP/allocator/collective 假设；原版的 torch.cuda.amp、NCCL、精度回退需分别审计和实测。
- 适配应在自主代码或独立学习改写中进行；不破坏 upstream/study 的语义对照。CPU 路径不依赖厂商专用扩展；显式设备/精度请求失败时不静默 fallback。
- 默认小规模、前台执行，先验证无外部数据的数学和模型，再扩大数据、GPU 和多卡规模。未经授权不得启动收费或长时间训练。

## 3. 当前可执行验证

在 minimind/ 目录运行：

```bash
python tools/verify_annotations.py
python -m examples.course_labs --all
python -m examples.course_labs --chapter 1
python -m unittest discover -s tests -v
# 安装真实模型依赖后：
python -m examples.minimind_smoke --source study --device cpu
```

注释检查只需 Python，教学实验需 PyTorch；真实模型需额外依赖。设备候选路径和分阶段 trainer 命令见 [本地验证指南](docs/local-validation.md)；实际结果及阻塞记入实验记录。所有代码、静态、单元、集成、设备、性能与复现状态分别报告；不把 Git 提交、dry run 或 CPU 实验通过当作 GPU/完整训练通过。

本次规范升级不代表已经完成历史类型命名迁移、五级 trace、所有课程练习、统一设备适配或 CI 自动门禁。
