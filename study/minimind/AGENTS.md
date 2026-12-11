# MiniMind 模块学习与研发规范

继承仓库根 [AGENTS.md](../../AGENTS.md) 及按任务适用的专项规范。目标是从零理解、独立实现并验证完整 LLM 训练流程，不仅运行现成脚本。

## 1. 版本、职责与学习路径

- [upstream/](upstream/) 是 [UPSTREAM.md](UPSTREAM.md) 固定的第三方文本基线，不修改算法、命名、类型或设备行为；保留 Apache-2.0 及来源。
- [study/](study/) 是仅增加 STUDY 注释的可逆镜像，保持原始文本/AST 契约；具体约束见 [study/AGENTS.md](study/AGENTS.md)。不能在此混入 typed、命名重构或硬件适配。
- examples/ 为自主教学参考与真实模型 smoke，tools/ 为运行/评测辅助，tests/ 为数值、梯度、状态、schema 和集成验证；这些新增/修改代码必须遵守全局类型、命名、架构与硬件规范。若需要完整的 typed/跨平台 MiniMind 改写版，采用独立明确的自主实现或实验分支，记录与上游的差异。
- docs/ 包含 [架构](docs/architecture.md)、[源码地图](docs/source-map.md)、[训练时序](docs/training-sequence.md)、[张量契约](docs/tensor-shapes.md)、[24章课程](README.md)；开始任务先读对应文档与真实代码。不要把普通 MHA 的形状套到 GQA。
- 每章按全局教学流程组织，提供手算实际数值、数学与代码映射、必要的原理级参考、可通过具名变量或简单实验观察的中间量、常见错误、独立练习与适用层级的能力验收。无需为每章建设独立 trace 系统或五套实现。24章 V2 已重写相应课程代码与正文；仍需通过本地测试和严格类型检查，不能仅凭文档宣称完全合规。
- 统一运行入口为 examples.course_labs（lab01–lab24）。已按 fundamentals/data_processing/model_architecture/pretraining/post_training/end_to_end 六个领域拆分；直接导入 lab01–lab24，不增加插件或课程框架。保持 CLI 契约。
- experiments/ 保存真实命令、配置、版本、数据、硬件、结果及失败，runs/ 保存本地重型产物；不将语料、权重、缓存或凭据提交 Git。mock reward 仅为 wiring 测试。

## 2. 硬件兼容与适配边界

继承 [硬件与设备兼容规范](../../docs/standards/hardware-compatibility.md)，本模块实际状态见 [设备支持矩阵](docs/hardware-support.md)。

- 保留 CPU 基础参考和原项目设计；按真实使用需要支持 MPS、CUDA、ROCm。简单兼容用 PyTorch 原生 device/dtype 与少量局部判断，不要求全部训练阶段兼容四种设备；不支持的功能直接注明。
- 当前 course_labs.py 固定 CPU，真实 minimind_smoke.py 接收 PyTorch device 参数，stage runner 将 device 传给上游 trainer。参数可传不等于设备已支持；保留现有 --device 入口，不计划统一 backend/precision helper、设备管理框架或额外 CLI 层。
- AMD ROCm 使用 HIP 构建的 cuda:N；NVIDIA 与 AMD 必须区分实际 runtime。MPS 不沿用 CUDA AMP/allocator/collective 假设；原版的 torch.cuda.amp、NCCL、精度回退需分别审计和实测。
- 适配应在自主代码或独立学习改写中进行；不破坏 upstream/study 的语义对照。CPU 路径不依赖厂商专用扩展；显式设备/精度请求失败时不静默 fallback。
- 默认小规模、前台执行，先验证无外部数据的数学和模型，再扩大数据、GPU 和多卡规模。未经授权不得启动收费或长时间训练。

## 3. 环境初始化与依赖

- [pyproject.toml](pyproject.toml) 声明自主课程的基础依赖 torch>=2.6 和可选 smoke 依赖；Python 范围 3.11–3.12，.python-version 默认推荐 3.11（尚未逐一验证版本组合）。
- 推荐 uv，但不强制；可使用 venv/pip、Conda 或已有相容环境。非打包项目，不新建 main.py、src/ 或其他框架。初始化命令及 pip 替代方案见 [本地验证指南](docs/local-validation.md#0-环境与依赖)。
- 根据实际设备选择 PyTorch 构建。uv 的推荐路径为 uv venv + uv pip install（可选 --torch-backend），运行使用已激活环境的 python -m 或 uv run --no-sync python -m；不要对手工配置的 GPU 环境盲目执行 uv sync 或自动同步。
- 保持 smoke extra 与 requirements-smoke.txt 一致；完整训练/部署依赖仍按实际使用安装 study/requirements.txt，不修改固定上游依赖。暂不提交未解析的 uv.lock 或特定 GPU 的统一锁；正式实验记录实际安装版本。

## 4. 当前可执行验证

在 minimind/ 目录运行：

```bash
python tools/verify_annotations.py
python -m examples.course_labs --all
python -m examples.course_labs --chapter 1
python -m unittest discover -s tests -v
# 安装真实模型依赖后：
python -m examples.tokenizer_dataset_smoke --source study
python -m examples.minimind_smoke --source study --device cpu
```

注释检查只需 Python，教学实验需 PyTorch；真实模型需额外依赖。设备候选路径和分阶段 trainer 命令见 [本地验证指南](docs/local-validation.md)；实际结果及阻塞记入实验记录。所有代码、静态、单元、集成、设备、性能与复现状态分别报告；不把 Git 提交、dry run 或 CPU 实验通过当作 GPU/完整训练通过。

V2 课程函数签名及关键变量已改写，历史 stage runner、真实模型 smoke 等不在本次全面类型迁移范围内；严格类型检查与新增设备测试仍待验证。详细类型、命名、数学、注释和正确性仍是强制要求；调试、设备适配、性能实验和自动化 CI 按需增加，不再规划统一 trace 或设备层。
