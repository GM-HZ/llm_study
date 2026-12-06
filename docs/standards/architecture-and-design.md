# 架构与代码设计规范

继承 [AGENTS.md](../../AGENTS.md)。适用于自主教学、训练/推理工程、实验工具与模块重构；第三方基线及纯注释镜像保持原有执行语义。

## 1. 设计先于实现

重要功能先记录问题、输入输出、责任与非目标、数据/状态、约束、依赖、异常路径、备选方案及验收条件。小任务允许简要设计，不要求所有修改先写大型设计文档。静态组件图、数据流和跨模块运行时序分别表达，不把未实现的结构当现状。

## 2. 代码结构

- 单一职责：函数处理一个明确计算或操作，复杂算法拆成有意义的阶段；不为行数或设计模式盲目拆分。
- 显式依赖：把 model、optimizer、config、tokenizer、device context、随机生成器等依赖通过参数或明确对象传递。避免隐式全局可变状态，尤其不要在 import 时启动训练、设全局默认设备/精度、下载模型或初始化进程组。
- 配置与逻辑分离：模型结构、数据、优化器、后端、精度、训练计划与日志配置有明确类型、默认值、单位、校验及版本。常量命名，不用魔法数字。
- 计算与副作用分离：纯数学函数尽量不写日志、磁盘或网络；I/O、checkpoint、计时和资源管理由明确调用者负责。教学调试通过可选层，默认正常路径不额外同步。
- 数据契约：输入输出、所有权、可变性、dtype/device、shape、轴含义、mask 极性和生命周期清晰。跨模块数据对象优先 dataclass/TypedDict/Protocol 等精确接口。
- 状态与生命周期：谁创建、谁持有、谁更新、谁释放，何时失效/恢复；对 optimizer、KV cache、rollout old/reference policy、DDP 进程组、流式生成线程尤其明确。
- 错误处理：异常具体且保留根因；不吞掉异常、返回伪造结果或静默跳过训练。资源通过 context manager/try-finally 等释放；失败、取消和超时保留日志及可恢复信息。
- 依赖与可移植性：算法层不直接依赖 GPU 厂商、命令行或具体 UI；硬件专用逻辑集中在明确边界，按需导入并显式说明限制。见 [硬件规范](hardware-compatibility.md)。

## 3. 推荐分层（按规模采用）

```mermaid
flowchart TD
    CLI[CLI / experiment entry] --> Config[Validated config]
    CLI --> Orchestrator[Training / inference orchestration]
    Config --> Orchestrator
    Orchestrator --> Data[Dataset / tokenizer]
    Orchestrator --> Algorithms[Model / loss / sampling]
    Orchestrator --> Backend[Device / precision / kernel policy]
    Orchestrator --> Artifacts[Checkpoint / evaluation / logs]
    Algorithms --> Backend
```

图为建议的职责结构，不代表当前仓库已实现统一框架。不要在只有几个算子时创建多层工厂、插件管理器或复杂 DSL。需要扩展设备时优先利用 PyTorch 的通用算子；仅在后端行为确实不同时建立最小 adapter。

统一 CLI、统一课程入口不等于所有算法必须写在一个文件。随着 course_labs.py 等文件增长，可按基础数学、模型、训练、后训练、评测等领域拆分，保持原有入口与章节注册契约。拆分前建立行为基线与测试。

## 4. 设计决策记录（ADR）

重要架构、设备、依赖或算法取舍需要记录：

| 字段 | 内容 |
|---|---|
| 状态 | proposed / accepted / superseded |
| 问题 | 要解决的限制与非目标 |
| 备选 | 参考实现、现有方案、替代方案 |
| 决定 | 选择及理由、成本与风险 |
| 影响 | 接口、数据、兼容性、性能、测试、迁移 |
| 证据 | 源码、论文、实验或明确未验证项 |

不需要为简单重命名写 ADR。重大重构不应与算法变化混在同一个不可审计的 diff；涉及 checkpoint keys、CLI、配置 schema、上游接口时保留兼容或说明迁移。

## 5. 交付检查

- 模块图、真实入口、调用时序、内部数据/状态与文档一致。
- 类型/命名/数学契约满足规范，关键中间量可调试。
- 参考实现与优化路径有对照，后端限制及外部依赖明确。
- 单测/集成验证成功、失败路径与资源释放；无法验证的路径标注。
- 不引入无关架构重构或未实现的抽象能力。
