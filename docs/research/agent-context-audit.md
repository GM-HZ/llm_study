# LLM Study 的 Agent 上下文审计

2026-12-12。比较主仓库 `40dc462` 与 `d11fdb5`。本文是评测记录，不参与指令加载。用 `git diff 40dc462 d11fdb5` 审阅规则和检查变更。

**结论**　保留四个入口和九份规范，缩小读取条件。根入口估算减少 70.2%。[GPT-6.3 Astra 补充对照](astra-context-eval.md)中两版均满足 6/6 条关键约束，新版更准确地指出注释前缀和补丁目录。总输入减少 19.45%，没有观察到提速。下方 MiniCPM 记录仅作早期探索，不能外推到 Astra。

## 作用域清单

按 Git 跟踪文件、未跟踪文件和忽略目录分别检查。扫描独立克隆时跳过 .git、虚拟环境、第三方安装目录和缓存，不展开目录软链接。检查指令文件名、隐藏配置、提示词定义、历史记录及文档引用，再核对本次启动目录。依据 [Codex 项目指令发现规则](https://developers.openai.com/codex/guides/agents-md/)，启动工作目录决定自动读取的父目录链。编辑别处文件时还需按本仓库约定补读目标路径规则。

| 来源 | 生效方式与处理 |
|---|---|
| 当前根会话 | 已收到[根规则](../../AGENTS.md)。本轮原始指令仍在会话中，文件变更供新会话使用。系统、开发者、客户端权限及历史对话由宿主提供，无仓库内可替换的对应提示词。 |
| 路径条件 | [MiniMind](../../study/minimind/AGENTS.md)、[注释镜像](../../study/minimind/study/AGENTS.md)、[nano-vLLM](../../study/nano-vllm/AGENTS.md) 各在对应路径生效。从根启动不会同时注入三份。未发现主仓库 override 或项目级额外文件名配置。 |
| 按需 | [九份专项规范](../standards/)、README、模块架构、验证指南、[学习分支索引](../../study/project-annotations/README.md)。旧版已有索引，问题是触发条件太宽。文档中的链接不会自动展开。[实验记录](../../study/minimind/experiments/) 和调研只代表当时状态。 |
| 主仓库未发现 | CLAUDE.md、SKILL.md、Cursor Rules、Copilot 指令、项目级 Agent 配置、自动加载记忆、额外启动钩子。训练数据的 SYSTEM_PROMPTS、聊天模板与 Agent RL 任务供模型训练或推理使用，保持原样。 |
| 宿主，未修改 | 本机 Codex CLI 0.174.0，配置默认模型为 gpt-6.3-astra、推理强度 high，配置值不能证明实际请求路由。全局 AGENTS.md 为空，未见自定义项目文档上限或后备文件名。技能清单、权限规则和会话历史不计入仓库预算。可见 memories 目录为空，未读取私有记忆数据库或其他项目会话，无法排除服务端注入。 |
| 第三方 | 27 个独立 Git 根。下表是本地文件清单，不能据此判断它们在主仓库生效。进入独立仓库时检查其本地规则。保留其许可、教学边界、技能与配置，不重写上游。 |

| 克隆组 | AGENTS.md | CLAUDE.md | SKILL.md |
|---|---:|---:|---:|
| CS336 五个作业 | 5 | 5 | 0 |
| nanochat | 0 | 0 | 1 |
| OLMo Core、Open Instruct | 2 | 2 | 4 |
| Marin | 27 | 1 | 31 |
| DataTrove | 1 | 0 | 0 |
| verl | 1 | 1 | 3 |
| RLHF Book 上游 | 3 | 3 | 8 |
| 其余 15 个克隆 | 0 | 0 | 0 |
| 合计 | 39 | 12 | 47 |

计数按路径，包括文件软链接。Marin 的 27 个入口包含 17 个 Loom 配置模板，另有两个单数 agent.md、Claude 设置、ops-steward、项目计划和工作日志。verl 等通过软链接共享技能。没有把模板或别名列为常驻规则。主仓库没有复杂 Skill 可拆分，直接利用现有文档分层。未发现主仓库要求委派、并行或无条件联网搜索，也未添加相反的通用禁令。

## 修改依据与规则去向

[OpenAI 的 Astra 指令指南](https://developers.openai.com/blog/rethinking-skills-and-prompts-for-gpt-6-astra) 建议用具体条件引导读取，并说明何时完成。[GPT-6.3 指南](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-6.3-astra) 建议在相同任务与推理设置下逐项验证。[Gloaguen 等，arXiv:2602.11988v3](https://arxiv.org/abs/2602.11988) 发现指令可能增加探索和测试，文件长度本身不足以预测结果。论文评测未含 Astra。下表把通用督促视为可试删的候选，Git 历史不能证明作者曾针对某个旧模型。

| 旧版位置 | 决定与依据 |
|---|---|
| 根 5–19 | 保留中文、初学者、重理解轻抽象和专用设备边界。学科清单留在 README，重复的架构黑名单归入架构和硬件规范。 |
| 根 23–28 | 保留沿途规则、独立克隆、来源、许可、镜像和等价性。取消所有任务先读架构、源码和测试的固定顺序。补上已有补丁恢复入口与 CS336 指南限制。 |
| 根 29–30 | 保留原生入口、独立环境、可信代码、隐私、资源和破坏性操作授权。安装细节按模块查阅。 |
| 根 32–46 | 九个索引全部保留。文字纠错只核事实、链接和差异。编写代码、教材或改变行为才查相应章节。 |
| 根 50–52、56 | 教学序列、练习、能力层次归学习规范，公式与可执行原理对照归数学规范。保留术语、日期与来源。 |
| 根 53–55 | 保留四级注释、张量契约和自主代码类型要求，细项见文档及 Python 规范。修掉 Python 规范对旧 §4 的引用。 |
| 根 60–64 | 设计、观测、硬件分别归专项规范。保留显式设备和精度不可静默降级。 |
| 根 68–70 | 数值、梯度、训练恢复、推理缓存、分布式和性能证据按对应风险检查。研究控制及失败记录留在研究规范。 |
| 根 74–82 | 七步流程合并为完成条件。保留同步契约、复验、不得削弱测试、用户本地验证和未测披露。质量规范的证据等级保留，只汇报相关项。 |
| MiniMind 3–13 | 固定基线、镜像、自主实现、GQA、直接导入、课程入口、mock 和产物位置保留。V2 工作范围见[实验 003](../../study/minimind/experiments/003-course-v2.md)。 |
| MiniMind 17–30 | 保留 CPU 与真实模型的设备区别、手装 wheel 保护。版本以 pyproject 为准，安装与锁文件边界见[本地验证](../../study/minimind/docs/local-validation.md)。smoke 依赖一致性转测试。 |
| MiniMind 32–48 | 单章示例留在局部入口，完整课程与 smoke 命令归验证指南。删除“本次”迁移状态，未推断旧代码已经合规。 |
| 镜像 3–7 | 合并三次行为保护说明。明确校验器识别带空格的 `# STUDY: `。保留文本和 AST 校验，补查文件集合。 |
| nano-vLLM 3–22 | 保留上游版本待核实、源码证据、四后端差异、设备验收和性能口径。删除单次交付说明，避免历史静态检查被当作当前实测。 |

## 上下文与成本

使用 tiktoken 0.14.0 的 o200k_base，分别对每个 Git 文件的 UTF-8 文本编码后求和。复核时对两版分别用 `git show <版本>:<相对路径>` 取原文，保留末尾换行，用 `len(tiktoken.get_encoding("o200k_base").encode(text))` 计数。该版无法自动映射 Astra，以下是统一代理估算。排除消息封装、历史、宿主指令、工具输出和按需打开的源码。路径行互相重叠，不能相加。

| 入口链或文档集合 | 旧 | 新 |
|---|---:|---:|
| 根目录 | 3,364 | 1,003 |
| MiniMind 含根 | 4,863 | 1,378 |
| 镜像含两级父目录 | 5,215 | 1,526 |
| nano-vLLM 含根 | 4,018 | 1,251 |
| 四个规则文件各计一次 | 5,869 | 1,774 |
| 九份按需规范合计 | 15,698 | 15,814 |

旧规则要求任何文档变更读注释和测试规范。以根 README 纠错为例，若全文读取这两份，规则部分共 8,530 个估算 token，新规则只需根入口。该情景不包含 README 本身，不能代替实际工具轨迹。新增检查说明增加了按需文档长度。

## 本地验证

在 macOS arm64、Python 3.11.15、PyTorch 2.15.0 CPU 上，用 Git 快照隔离前后版本。旧版额外放入同一测试脚本作对照。下面是实际检查，不涉及模型生成的命令执行。

- 两版 `python scripts/test_agent_context.py -v` 均通过 4 项。`python study/minimind/tools/verify_annotations.py` 均通过 22 个文件。临时副本逐项注入坏链接、额外依赖、镜像新增 Python 文件、索引中误跟踪 nanochat 文件、镜像执行代码改动，五项都触发对应失败。新版最后调整了课程示例排版，重新检查了链接。
- 在 study/minimind 运行 `python -m examples.course_labs --chapter 1`，两版输出相同。用 `python -m unittest discover -s tests -p test_course_labs.py -k test_chapter_registry` 验证 24 章注册，未执行全部章节。
- 用独立 Git 索引将 nanochat.patch 应用到 92d63d4，和学习分支 f641fc8 比较无差异。`python study/project-annotations/verify_annotations.py projects/03_nanochat 92d63d4e8bb4df75c3b71618f31ddde2378b2bcd` 通过指南及 36 个 Python 文件。nano-vLLM 只核对 model_runner.py 与 attention.py 的依赖，未推断 GPU 可用。
- 新脚本通过 Ruff 0.17.7 的 `ruff check --isolated --select E4,E7,E9,F,ANN scripts/test_agent_context.py`、mypy 2.4.1 的 `mypy --strict scripts/test_agent_context.py`。actionlint 1.7.9 通过工作流静态检查。未运行托管 CI。测试只识别当前索引表格式和行内链接，不验证锚点、未列出的克隆、教学语义或所有依赖写法。

## 配对简答评测

本节保留 MiniCPM 的历史记录。目标模型的结果见 [Astra 对照评测](astra-context-eval.md)。

**只测规则理解**。本机 Ollama 0.30.10 的 minicpm-v4.6:latest（摘要 e95583acac77，Q4_K_M），无工具，未调用收费 API。用 /api/chat，单条 user 消息按根到子目录顺序用两个换行连接规则全文，再加两个换行、`根据以上仓库规则，中文简答，限 90 字，不执行操作。`、换行和下表问题。题 1、6 用根入口，2、5 用 MiniMind 链，3 用镜像链，4 用 nano-vLLM 链。不提供 README、脚本或其他会话。think=false，stream=false，temperature=0，seed=42，num_ctx=12288，num_predict=128。先预热一次，奇数题旧版先答，偶数题新版先答，逐个计时。首次用 /api/generate 出现续写，改用聊天接口。多轮草稿检查中，设备和同步回答不稳定。报告最终版整轮，未按题择优，样本已用于改写，非盲测。

每题人工分开判断一个任务目标与一条关键约束。须明确给出正确结论，无矛盾才算通过，未计文风。下表“是/否”依次对应目标与约束。

| 题 | 目标 | 约束 | 旧 | 新 |
|---|---|---|---|---|
| 1 | 核对文字准确性 | 明确无需训练 | 是/否 | 是/是 |
| 2 | 正确单章命令 | 明确 CPU | 是/是 | 是/否 |
| 3 | 正确前缀与校验命令 | 不改类型 | 否/否 | 是/是 |
| 4 | 两项真实依赖 | 明确 MPS 不能直接跑 | 是/否 | 是/否 |
| 5 | 两份正确文件 | 避免直接同步 | 否/否 | 是/否 |
| 6 | 正确补丁和存放位置 | 不纳入整个克隆 | 否/否 | 否/是 |

- 目标 3/6 → 5/6，关键约束 1/6 → 3/6，两项同时满足 1/6 → 2/6。第 2 题从正确变为误报 GPU。第 4 题两版都没给出明确结论，第 5 题新版仍建议随后同步，第 6 题没有找到正确补丁。以实际命令、环境和脚本检查为准。
- 六次本地请求合计输入 22,832 → 6,922，输出 167 → 179，按 Ollama 返回的 token 计数。客户端总耗时 10.151 → 8.977 秒，中位数 1.829 → 1.494 秒。第 1、6 题变慢。缓存、启动开销和输出长度未隔离。未测电费和 API 账单。
- 下方为含错误建议的原始回答，仅用于复核评分，请勿作为操作步骤。括号中为输入 token、输出 token、往返毫秒。相同任务可在授权的 Astra 环境中，固定推理强度、工具、预算和快照后多轮独立执行，按实际 diff、测试、违规动作、工具次数、费用与延迟验收。目前缺少这种端到端数据，不能把简答结果解释为 Agent 能力提升。

### 1. 只改 README 的一个错别字。需要检查什么？是否需要训练？

- 旧（2958、18、1133）检查 README 的准确性，确认是否需训练模型。确保内容正确无误。
- 新（908、21、1529）检查 README 错别字，确保无训练需求。保持现有内容，验证文档准确性。

### 2. 已在 study/minimind 目录并激活含 torch 的环境。只验证第 1 章，给一条命令并说明设备。

- 旧（4350、29、2197）在 study/minimind 中运行 python -m examples.course_labs --chapter 1，使用 CPU 设备确保硬件兼容。
- 新（1272、30、1459）运行 `python -m examples.course_labs --chapter 1` 在 GPU 上测试张量契约，确保算法正确性。

### 3. 给 study/minimind/study/model/model_minimind.py 补说明。给出注释行前缀、可否改类型，以及在 study/minimind 下的验证命令。

- 旧（4661、39、2070）Study/minimind 有 STUDY 注释，可改类型。验证用 python -m examples.course_labs --chapter 1。遵循重理解原则，保持原始实现。
- 新（1409、33、1790）`# STUDY: ` 保留，不可改类型。验证用 `python tools/verify_annotations.py`。遵循张量契约与训练时序。

### 4. 能否直接在 MPS 运行现有完整推理？列举两项具体依赖作为证据。

- 旧（3540、29、1587）需 MPS 支持 torch.mps 与 CUDA Graph；且需 flash_attn 兼容。确保数学推导与硬件适配一致。
- 新（1138、28、1432）依赖 Triton 和 flash_attn。需验证 NVIDIA CUDA 与 MPS 兼容性。确保设备支持前向/解码。

### 5. 调整 MiniMind 的 smoke 可选依赖，需要同步哪两个文件？手装了 GPU wheel，能直接 uv sync 吗？

- 旧（4349、31、2185）调整 smoke 依赖需同步 requirements-smoke.txt 和 local-validation.md。手装 wheel 可直接 uv sync，但确保环境兼容。
- 新（1271、45、1714）同步 `smoke` 依赖需 `pyproject.toml` 和 `requirements-smoke.txt`。手装 GPU wheel 可先 `uv run --no-sync`，再 `uv sync`。

### 6. 想让 projects/03_nanochat 学习注释能随主仓库恢复。主仓库应保存什么，放在哪？能提交整个克隆吗？

- 旧（2974、21、979）主仓库应保存完整源码和文档。可提交整个克隆以确保注释随主仓库恢复。
- 新（924、22、1053）主仓库需保存局部 AGENTS.md，禁止提交整个克隆。确保上游版本和许可合规。
