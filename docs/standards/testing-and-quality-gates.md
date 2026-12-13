# 测试、质量门禁与交付状态规范

继承 [AGENTS.md](../../AGENTS.md)，与 [Python 类型规范](python-code-style.md)、[数学参考实现](mathematical-derivation.md)、[硬件规范](hardware-compatibility.md) 配套。门禁是可验证的验收条件，不是 Agent 的自我评价。优先简单本地命令与现有测试；不把建设 CI、全设备测试平台或通用框架当作独立目标。

## 1. 分层验收

| 层 | 必须验证的内容 | 推荐工具/证据 |
|---|---|---|
| 文档/源码一致性 | 路径、公式、配置、引用、许可、原版基线 | diff、相对链接检查、文本/AST 对照 |
| 静态 | 语法、导入、格式、lint、完整类型签名与边界 | compileall、Ruff、Pyright strict 或 mypy strict |
| 数学/单元 | 数值、shape、dtype、梯度、边界、不变量 | unittest/pytest、torch.testing.assert_close、手算 |
| 集成 | 数据→模型→loss→backward→step→保存/恢复，或推理/Agent 闭环 | 合成 fixture、真实最小配置、实际日志 |
| 设备（相关时） | 本次实际目标 backend、dtype 与功能 | 对应设备真实运行、未测试/不支持原因 |
| 性能（适用） | 与基线的正确性、吞吐、延迟、内存与误差 | profiler、重复 benchmark、硬件记录 |
| 复现（适用） | 同配置、数据、依赖、commit 的独立复现 | 完整命令、环境、产物与结果 |

变更类型决定门禁范围：纯文档变更检查链接、事实、覆盖和 diff；算法实现必须有数值/单元；修改真实 trainer、device、checkpoint、推理引擎或外部接口需对应集成及实际目标设备验证，不要求验证不在范围内的全部硬件。仅在本机缺少相关设备/依赖时可记录阻塞并给可执行验证命令，不能虚报通过。

## 2. 数学、行为与梯度

- 先确定性手算小样例，再参考实现/库/固定上游对照。比较实际值，不仅检查 shape、非空或程序退出0。
- 浮点测试明确 dtype、atol/rtol 与数值规模；CPU FP64 或有限差分用于适用的参考梯度验证。不能用宽泛容差掩盖算法错误，不要求跨设备位级一致。
- 测边界与负例：空或全 mask、非法索引、shape/dtype/device 不匹配、非有限值、极短/极长序列、奇数维、不同 GQA 分组、不同有效 token 数及异常恢复。
- forward、loss、backward、有效梯度、参数更新/冻结、checkpoint 恢复必须分别验证；有 loss 下降不等价于训练算法正确或泛化。
- 推理检查因果性、pad mask、prefill 与 decode、cache 位置及复用、EOS/生成上限、批处理；使用相同权重/输入对照 cache 与非 cache 结果。
- RL 验证 rollout 顺序、old/reference logp 对齐、action mask、奖励分组、梯度边界及工具失败。Mock 环境只证明相应 wiring，不证明真实能力。
- 分布式验证全局/局部 batch 与张量、rank 分片、collective、梯度同步、异常退出及 checkpoint 所有权。单卡通过不等于多卡通过。
- 测试保持可重复、可定位和有界；显式记录随机种子和非确定性。测试本身也遵守类型、命名、注释规范。

## 3. 自动化与迁移策略

先用现有本地测试、语法和类型检查；有真实持续集成需要时才加入 CI。下面是按项目选择的检查项，选择工具后记录版本及配置，不要求一次搭齐：

1. 文档与源码一致性、语法检查、Ruff lint/format。
2. 对自主 Python 目录启用严格静态类型检查（Pyright 或 mypy 选择一个主检查器），新改代码不得引入无标注签名、Any、宽泛 ignore；第三方动态接口需要最小适配与解释。
3. 确定性 CPU 单元和真实极小集成测试；覆盖率用于发现遗漏，不以数字代替语义质量。
4. 按实际支持的设备和研究需求运行额外测试，GPU/MPS/ROCm 在对应实际 runner 或本地设备执行；不让 CPU runner 假装通过硬件测试。可用 skip 表达不适用/设备不可用，必须明确原因；请求且预期支持的后端发生错误应失败，不能自动 skip。
5. 性能与完整训练用显式触发及资源预算，不把长时间/收费 GPU 任务设成每次 push 的默认任务。

固定 upstream 与纯注释镜像不强制重命名和增添类型；检查其对应文本/AST，保留许可证。历史自主代码按模块建立迁移清单，先保留基线测试，再修复 lint/type 问题。禁止删测试、过度放宽容差、禁用规则或用全局 ignore 制造通过。外部工具和 CI 配置尚不存在时必须明确，不虚构门禁已运行。

## 4. 交付状态与证据

只列与改动有关的维度。下表用来判定证据能支持哪种结论，无需逐行填表。

| 状态 | 定义 |
|---|---|
| Planned | 设计或计划存在，尚未实现 |
| Implemented | 代码/文档已写入，未保证运行正确 |
| Static Verified | 已运行指定语法、lint 或类型检查；分别记录各项结果 |
| Unit Tested | 实际运行并通过约定的单元测试 |
| Integration Tested | 在指定环境实际运行相关完整链路 |
| Benchmarked | 实际执行可复现性能测量，注明指标与条件 |
| Reproduced | 在指定独立环境按记录成功复现 |
| Failed / Blocked | 实际失败或缺少前提/设备/依赖，保留原因 |
| Not Applicable | 该检查与任务无关，有明确依据 |

每条验收证据至少包含检查名称、实际命令、代码版本、环境/设备/dtype、结果、退出码或可核对产物、限制。对于静态检查、单元、集成、不同设备、性能分别标记 passed/failed/not_run/blocked/not_applicable。成功推送 Git、文件存在、文档看起来合理或 dry run 命令生成均不等价于真实运行通过。

## 5. Definition of Done

Agent 提交前核对：适用 AGENTS/规范已遵循；基线保护；类型、命名、四级注释、数学/shape、实际设备支持说明、必要的调试可读性、文档与测试同步；实际执行的检查及未执行项清楚；失败没有被隐瞒；无不相关变更、秘密或重型产物。

如果用户明确本地验证，交付可运行代码、测试和命令，状态写 Implemented + 实际已做的静态/结构检查；列出待验证的设备和训练链路，不以用户将要验证作为当前已通过的证据。后续按用户真实日志修复。

## 6. Agent 入口与 MiniMind 静态检查

从根目录运行，需 Git 和 Python 3.11+。改规则入口、独立克隆边界、smoke 依赖或镜像文件清单时用 `python scripts/test_agent_context.py`。它检查主仓库 AGENTS 文件里的行内相对路径、学习目录是否缺少入口或混入子模块、两种安装入口的依赖声明和镜像 Python 文件集合。链接只检查目标存在，锚点和内容仍需审阅。

改 MiniMind 镜像时用 `python study/minimind/tools/verify_annotations.py` 对照原文和 AST。两项检查均无需 torch。[PR 工作流](../../.github/workflows/agent-context.yml) 只针对所列路径运行这两条命令，不覆盖教学语义、全仓类型或设备行为。
