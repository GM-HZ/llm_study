# 实验003：24章 V2 教学质量升级与本地验收

状态：Implemented（源码/文档已编写）；本轮未执行远端代码的 Python 语法检查、严格类型检查或运行测试。当前执行容器无法直接拉取 GitHub 远端源码，实际结果留待本地执行。第01章历史实测见实验001，不作为 V2 已通过的证据。

## 范围

- 24章正文全部增强手算、数值、数学/代码对应、练习和答案。
- 原 756 行 course_labs.py 拆为6个按领域组织的普通 Python 文件；统一 CLI 和章节注册保持，不新增通用框架、硬件层、插件或 CI。
- 自主课程实现与课程测试补全类型签名、描述性命名和关键张量解释；异构报告使用递归 JSON 类型别名，算法内部类型保持具体。第三方动态 API 的返回类型仍需实际静态检查。
- 保留原版及纯注释镜像，不修改 MiniMind 的训练语义或硬件支持；已有 stage runner、真实模型 smoke 等历史工具不在本轮全面重构范围。
- 新增真实固定 tokenizer/Dataset 检查入口；正式训练仍使用现有原版脚本。

## 实际运行验收（从 minimind/ 执行）

先按本机环境安装 PyTorch。以下结果全部待填：

| 检查 | 命令 | 状态 |
|---|---|---|
| Python 语法 | python -m compileall -q examples tests | 未运行 |
| 全部课程 | python -m examples.course_labs --all | 未运行 |
| 课程与其他既有测试 | python -m unittest discover -s tests -v | 未运行 |
| 原始/注释语义 | python tools/verify_annotations.py | 未运行 |
| 严格静态类型 | 选择已安装的 Pyright/mypy，按自主代码范围配置 | 未配置/未运行 |
| 真实 tokenizer/Dataset | python -m examples.tokenizer_dataset_smoke --source study | 需 transformers/datasets，未运行 |
| 真实 MiniMind | python -m examples.minimind_smoke --source study --device cpu | 未运行 |
| 真实 trainer | 按 local-validation.md 分阶段执行 | 未运行 |

## 重点不变量

- 03：AdamW 连续三步与库结果一致；04：loss scaling 还原梯度；05：两轮合并、词表与 decode；06：exact dedup 和真实 DataLoader batch。
- 07：RoPE 手算、相对位置与重复 ID 梯度；08：手算 GQA、共享 V 梯度、SDPA、decode；09：RMS/SwiGLU；10：参数账本19104；11：MoE 输出4/3、aux 1.35。
- 13：独立 CE 前向/反向与库一致；14：5 microstep 对应3 update；15：模拟 rank 平均；16：CPU checkpoint 权重及 AdamW 状态一致。
- 17：assistant mask 与小模型 SFT 更新；18：LoRA 低秩手算及合并；19：DPO 模型参数更新；20：PPO bandit actor/critic 与 GRPO/CISPO 数学；22：受限动作真实模型 rollout、old/current logp 对齐、mask 与非零梯度；23：独立 KL 及解析梯度。
- 24：独立合成序列 CE/PPL、权重 roundtrip、生成与量化误差。不是实际语言质量或 INT8 kernel 性能结果。

记录实际 commit、OS/Python/torch、设备、命令、退出码、输出和失败原因。课程 CPU 参考无需全部迁移 GPU；真实硬件按需验证。禁止根据文档的手算预期填造实际输出。
