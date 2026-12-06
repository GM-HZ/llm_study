# MiniMind 模块学习规范

本模块继承仓库根 [AGENTS.md](../AGENTS.md) 、[文档与代码注释规范](../docs/standards/documentation-and-comments.md) 和 [Python 类型与命名规范](../docs/standards/python-code-style.md)。目标是从零理解模型全流程训练，而不是仅运行已有脚本。

## 边界与源码管理

- `upstream/` 是固定版本的原始文本源码基线；不可在此混入教学修改。更新上游时需明确新 commit、许可、差异与回归测试。
- `examples/` 是独立、带四级注释的教学实现；`tests/` 验证数值、梯度、不变量与行为。已建立 `study/` 完整 Python 注释镜像，只添加 STUDY 注释；不得与上游文件或独立教学实现混淆。
- `docs/` 记录真实架构、调用链、张量契约和学习章节；`experiments/` 记录运行命令、配置、实际结果和未验证项。
- 开始任务先读 [UPSTREAM.md](UPSTREAM.md)、[源码地图](docs/source-map.md)、[张量契约](docs/tensor-shapes.md)，按真实代码核查，不凭记忆套用标准 MHA 或其他模型的实现。
- 所有新增或修改的教学代码须有文件级说明、重要函数 docstring、关键语句注释；尤其解释 shape、轴语义、变换原因、公式、dtype/device、内存布局、梯度和边界。
- examples/、tools/、tests/ 等自主 Python 代码新增或重构时强制完整函数签名类型、关键中间张量类型与描述性命名。固定 upstream/ 与纯注释 study/ 不修改原始签名和变量名；通过注释说明真实类型和数学符号。现有自主实现的类型和命名迁移另行进行，不能因新增规范而声称已合规。
- 每章至少包含动机、前置知识、直觉、手算、数学、源码位置、可执行实验、正确性验证与进阶问题。没有实际完成的章节标记计划。
- 首先运行 CPU 小样例，随后单卡 smoke test，再考虑真实数据和多卡；不默认启动收费 GPU、下载大模型或完整数据集。训练数据、权重、缓存和凭据不得提交。
- 实验结果必须来自真实运行，注明环境与 commit；未测试的 CUDA/ROCm/Transformers 路径明确标记。

## 当前验证命令

在 minimind/ 目录运行：

```bash
python tools/verify_annotations.py
python -m examples.course_labs --all
# 单章（第01–24章统一入口）
python -m examples.course_labs --chapter 1
python -m unittest discover -s tests -v
# 真实模型依赖安装后：
python -m examples.minimind_smoke --source study --device cpu
```

注释检查仅需 Python，课程实验需 PyTorch；真实模型需额外依赖。训练、评估通过 [本地验证指南](docs/local-validation.md) 和 tools.run_stage 在独立 workspace 前台执行。--mock-reward 只作 wiring 测试。新增代码未实测时必须注明，不把独立实验的通过视为上游模型训练已通过。
