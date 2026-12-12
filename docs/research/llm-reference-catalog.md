# LLM 学习参考源码

六组中文优先教材、十组实践项目，共 27 个独立 Git 仓库（另有 EasyRL 子模块）。目标是实际运行、修改和验证源码，而不只是阅读文档。这里是本地第三方源码区，不替代study/ 下的 MiniMind 教学实现和 nano-vLLM 教程，也不将第三方代码合并进主仓库。

## 按项目获取

在 llm_study 仓库根目录执行（需要 Bash、Git 和 GitHub 网络连接；macOS/Linux）：

```bash
bash scripts/clone_llm_references.sh --dry-run
bash scripts/clone_llm_references.sh --target projects/01_minimind
```

默认克隆到仓库根目录的 books/ 和 projects/，前台顺序执行，不安装 Python 依赖、不启动训练、不主动下载模型权重或训练数据。默认浅克隆并跳过 Git LFS 大文件的自动下载。普通 Git 文件及 EasyRL 子模块仍会下载；实际体积取决于上游仓库。运行时每完成一项就写入一条记录。进程退出或按 Ctrl-C 后，通过目标目录下的 `clone_report.tsv` 查看本次已处理项的状态、来源和实际 HEAD commit。若任意仓库失败，脚本完成剩余任务后返回非零退出码。

- `--target PATH`：使用清单中的相对路径选一个仓库或一组，例如 `projects/02_cs336/assignment1_basics` 或 `projects/02_cs336`。失败时可把终端或报告里的路径传给 `--target` 单独重试。
- `--all`：显式下载全部 27 个仓库。不带选项时显示用法。
- `--dry-run`：列出全部仓库，或与 `--target` 合用查看选中仓库，不创建克隆目录，不访问网络。
- `--full`：为新克隆保留完整 Git 历史；不会把已存在的浅克隆转为完整历史。
- 可选位置参数：指定其他克隆目录（不受根目录的 .gitignore 保护时请自行防止误提交）。
- 重复运行不会 pull/reset 或覆盖已有目录；正常的现有克隆会跳过。若 EasyRL 子模块下载失败，再运行 `bash scripts/clone_llm_references.sh --target books/05_easy_rl` 可以重试子模块。
- 默认获取运行时的上游默认分支，而非固定版本；开始正式实验时记录报告中的 commit，并遵循上游许可证及依赖要求。不要直接运行未经审查的外部脚本。

## 从旧版迁移

如果之前已执行旧脚本，在根目录运行：

```bash
bash scripts/clone_llm_references.sh --migrate
```

先检查 references/books/ 和 references/projects/ 中的各项目子目录是否与新位置冲突，再移动到对应新目录（保留 Git 元数据、本地修改与实验文件）。新目录的受管 README 保留；同名项目冲突、符号链接或非目录文件会在移动前停止并提示人工处理，绝不覆盖。迁移完成后退出。旧版空目录和旧报告可自行清理。当前仓库不跟踪实际克隆目录。已存在的 study 模块虚拟环境可能包含旧绝对路径，迁移后建议重新创建环境；旧位置的本地未提交文件及运行产物请先备份。Git 不会自动移动未跟踪文件。

## 书籍与实验教材（6 组）

| 目录（位于 books/ 下） | 来源与学习内容 |
|---|---|
| 01_llms_from_scratch | [中文代码](https://github.com/MLNLP-World/LLMs-from-scratch-CN)、[原作者](https://github.com/rasbt/LLMs-from-scratch)：从零实现 GPT、预训练和微调 |
| 02_happy_llm | [Happy-LLM](https://github.com/datawhalechina/happy-llm)：中文 LLM 原理与训练实践 |
| 03_reasoning_from_scratch | [中文代码](https://github.com/MLNLP-World/reasoning-from-scratch-CN)、[原作者](https://github.com/rasbt/reasoning-from-scratch)：推理模型、RL、蒸馏 |
| 04_rlhf_book | [中文译本](https://github.com/jweihe/RLHF-book-Chinese)、[上游](https://github.com/natolambert/rlhf-book)：RLHF 理论与配套材料，算法实验结合 Open-R1/verl |
| 05_easy_rl | [Easy-RL](https://github.com/datawhalechina/easy-rl)：强化学习基础、配套实战子模块 |
| 06_d2l_zh | [动手学深度学习](https://github.com/d2l-ai/d2l-zh)：数学、PyTorch、神经网络与 Attention |

商业出版物的公开配套代码不等同于书籍全文的开源授权；中文译本与上游代码可能不同步。

## 实践项目（10 组）

| 目录（位于 projects/ 下） | 来源与学习内容 |
|---|---|
| 01_minimind | [MiniMind](https://github.com/jingyaogong/minimind)：预训练、SFT、RL 的完整小模型训练链路 |
| 02_cs336 | [Stanford CS336](https://cs336.stanford.edu/)：课程、基础模型、训练系统、Scaling、数据、对齐五个编程作业 |
| 03_nanochat | [nanochat](https://github.com/karpathy/nanochat)：高效端到端训练 |
| 04_smollm | [SmolLM](https://github.com/huggingface/smollm)：真实小模型训练配方 |
| 05_olmo | [OLMo](https://github.com/allenai/OLMo)、[OLMo-core](https://github.com/allenai/OLMo-core)、[Dolma](https://github.com/allenai/dolma)、[Open Instruct](https://github.com/allenai/open-instruct)：开放工业级数据、预训练与后训练 |
| 06_marin | [Marin](https://github.com/marin-community/marin)：真实训练与科研实验 |
| 07_datatrove | [DataTrove](https://github.com/huggingface/datatrove)：数据清洗、过滤、去重 |
| 08_llm_c | [llm.c](https://github.com/karpathy/llm.c)：C/CUDA 底层训练 |
| 09_open_r1 | [Open-R1](https://github.com/huggingface/open-r1)：推理模型后训练 |
| 10_verl | [verl](https://github.com/verl-project/verl)：分布式 RL 与训推协同 |

## 实践约定

每个项目独立安装依赖（优先考虑 uv，也可使用上游工具），先运行最小实验，记录命令、设备、Python/框架版本、数据版本、commit、loss/评测和限制；再修改参数或实现进行对照实验。CPU、MPS、CUDA、ROCm 按项目实际支持情况选择。CS336 作业需要自己完成实现，工业级项目以缩小配置的实验和源码研究为主，不要求在单卡复现完整训练预算。

当前交付是源码获取入口，不是已经安装依赖、训练或复现全部项目的声明。本次重组的 Bash 语法、27 项 dry-run、离线模拟迁移、冲突保护及重复运行检查已通过（使用模拟 Git 命令，并非实际远端克隆）；当前容器无法连接 GitHub，实际批量克隆与训练待本地验证。每个仓库仍保留自身的 Git 历史/许可证；第三方资源区仅跟踪目录说明，实际克隆的第三方仓库保持独立。第三方工作区与克隆报告通过根目录 .gitignore 排除。

更多知识体系见 [研发规范](../../AGENTS.md) 与 [训练项目调研](llm-training-projects.md)。
