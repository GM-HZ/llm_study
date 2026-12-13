# 第三方学习源码与固定版本

2026-12-13 起，[书籍](../../books/README.md)与[项目](../../projects/README.md)直接随 main 提供。每个目录保留上游出处和已有许可，新增中文 STUDY.md 和部分核心源码注释。CS336 作业只加学习指南。下表的学习 commit 是原独立克隆中的标识。补丁供对照和单独复现，主仓库中无需再应用。

主仓库保留源码与教材。未打包 EasyRL 附带的论文 PDF、RLHF 译本的 Pandoc 安装包、CS336 作业 5 的数据及两份模型权重、OLMo 的评测数据缓存和 AutoGPTQ 示例语料、SmolLM 视觉采集输出。依赖这些资源的测试或训练需从表中对应上游版本另行准备。两个原 Git 子模块已展开为普通文件，分别是 [reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch/tree/b8646024377b0a35b44eddd2ec506c1a63f1b791) 和 [verl-recipe](https://github.com/verl-project/verl-recipe/tree/e7f889574b8301cc0f0fc1d57c6d67f31ffeb689)。

| 本地目录 | 固定上游 commit | 本地学习 commit | 可恢复补丁 |
|---|---|---|---|
| `projects/01_minimind` | `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98` | `2b630f0` | [minimind.patch](minimind.patch) |
| `projects/03_nanochat` | `92d63d4e8bb4df75c3b71618f31ddde2378b2bcd` | `f641fc8` | [nanochat.patch](nanochat.patch) |
| `projects/04_smollm` | `438be18dae658a638f3a6976fdf5190bb6d68619` | `4bd4d39` | [smollm-text.patch](smollm-text.patch) |

中文学习入口：[MiniMind](minimind.md)、[nanochat](nanochat.md)、[SmolLM 文本](smollm-text.md)。

## 其他项目与书籍

从各目录的 `STUDY.md` 开始，可找到本轮核心注释文件、调用链与练习。书籍里的 Notebook 可以用根目录 JupyterLab 阅读。

| 本地目录 | 固定上游 commit | 学习 commit | 补丁 |
|---|---|---|---|
| `books/01_llms_from_scratch/zh` | `f8cef3d20c14e088b083a652e199d98b3bf43033` | `b215418` | [《从零构建大模型》中文配套](gpt-book-zh.patch) |
| `books/01_llms_from_scratch/upstream` | `a661ecd21c7fcead2150eedc782cc5430709d3d2` | `c890ad9` | [《Build a Large Language Model (From Scratch)》配套](gpt-book-upstream.patch) |
| `books/02_happy_llm` | `1e0b3a1e6f8936b8ba4bbd0673e8e2227d196c96` | `2f17b0a` | [Happy-LLM](happy-llm.patch) |
| `books/03_reasoning_from_scratch/zh` | `953267f514cc01b748b988d60ef474912b662cb7` | `4f37f80` | [《从零构建推理模型》中文配套](reasoning-book-zh.patch) |
| `books/03_reasoning_from_scratch/upstream` | `4a43236459670b92989a5771a9ca31c506ab0c9c` | `4434d91` | [《Build a Reasoning Model (From Scratch)》配套](reasoning-book-upstream.patch) |
| `books/04_rlhf_book/zh` | `af321f73f469019b9d481a4fd96403c9b6a871f1` | `9fcffa5` | [《RLHF Book》中文译本](rlhf-book-zh.patch) |
| `books/04_rlhf_book/upstream` | `5748db338e28c6ef674a4b6cc2077890bc681d8d` | `11da19d` | [RLHF Book 配套源码](rlhf-book-upstream.patch) |
| `books/05_easy_rl` | `e40ddcf777d46a37b67f7cd0dec26c9b5f3d4494` | `0da3cfd` | [EasyRL](easy-rl.patch) |
| `books/06_d2l_zh` | `e6b18ccea71451a55fcd861d7b96fddf2587b09a` | `0cb208f` | [《动手学深度学习》](d2l-zh.patch) |
| `projects/02_cs336/lectures` | `de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e` | `78c4d08` | [CS336 讲义源码](cs336-lectures.patch) |
| `projects/02_cs336/assignment1_basics` | `a158843b20107949f1a8d7df1b05cd33b9166712` | `5efe066` | [CS336 作业 1 · Basics](cs336-assignment1.patch) |
| `projects/02_cs336/assignment2_systems` | `ca8bc81a59b70516f7ebb2da4808daade877c736` | `59e2aba` | [CS336 作业 2 · Systems](cs336-assignment2.patch) |
| `projects/02_cs336/assignment3_scaling` | `03e9372992e913061b9e78b5cfcb62ad8a87de35` | `f5f03ab` | [CS336 作业 3 · Scaling](cs336-assignment3.patch) |
| `projects/02_cs336/assignment4_data` | `0555bea66369872d912652debf10b115ca0688c8` | `d41a45b` | [CS336 作业 4 · Data](cs336-assignment4.patch) |
| `projects/02_cs336/assignment5_alignment` | `c2734a26308710949fe13226960a1e8cece94b7e` | `3dc3ebe` | [CS336 作业 5 · Alignment](cs336-assignment5.patch) |
| `projects/05_olmo/olmo` | `090253dac6688f2532509daa7aa2eb5fae50e956` | `9de909b` | [OLMo 训练循环](olmo.patch) |
| `projects/05_olmo/olmo_core` | `2510b6347c09f4ee93790427deb6aeadf22566c8` | `a59435d` | [OLMo Core Transformer](olmo-core.patch) |
| `projects/05_olmo/dolma` | `669f534823b08d266a8fff01f8a1c916a5a56576` | `da7c491` | [Dolma 文本去重](dolma.patch) |
| `projects/05_olmo/open_instruct` | `2fb477bcb24267395764bebcaa453521ed1fa437` | `92b6f3f` | [Open Instruct GRPO 路径](open-instruct.patch) |
| `projects/06_marin` | `db3f2ef3b905b25cef54ec7919c20d6b8c707e75` | `cba3a1d` | [Marin · Levanter 训练核心](marin.patch) |
| `projects/07_datatrove` | `9c0691e8a4f7f394046075fcb287875725cd6580` | `27084a8` | [DataTrove MinHash 去重](datatrove.patch) |
| `projects/08_llm_c` | `f1e2ace651495b74ae22d45d1723443fd00ecd3a` | `b904177` | [llm.c CPU GPT-2 路径](llm-c.patch) |
| `projects/09_open_r1` | `5b6ff22b3fb7aa069c54866e517f39dfc3160e09` | `4f66252` | [Open R1 文本后训练](open-r1.patch) |
| `projects/10_verl` | `bb7ae42ac4a935d43973ac60b1470db97e08dc49` | `7e8c2f9` | [verl PPO/GRPO 数学核心](verl.patch) |

## 重克隆后恢复

仅适用于在主仓库外另行克隆的上游仓库。将下方 repo 改为独立克隆路径，不要对 main 内的源码目录执行。确保独立仓库的工作区干净。从主仓库根目录运行以下命令。示例是 MiniMind，其他项目或书籍替换表中的目录、基线和补丁文件名。已有 `codex/study-annotations` 时可以直接切换过去，跳过应用补丁。

```bash
(
set -e
repo=../upstreams/projects/01_minimind
test -e "$repo/.git"
base=96de8920ad12d888fb5c1c8ab4a42065f4c2ed98
patch_file="$PWD/study/project-annotations/minimind.patch"

# 浅克隆缺少固定版本时获取该版本。
git -C "$repo" cat-file -e "$base^{commit}" || \
  git -C "$repo" fetch --depth 1 origin "$base"

git -C "$repo" switch -c codex/study-annotations "$base"
git -C "$repo" -c core.whitespace=cr-at-eol apply --index --whitespace=error "$patch_file"
git -C "$repo" commit -m "docs: restore Chinese study annotations"
.venv/bin/python study/project-annotations/verify_annotations.py "$repo" "$base"
)
```

恢复目标是同样的 Git 文件树。重新提交使用本机作者与时间，因此会生成新的 commit ID。全部 27 份补丁均已在临时 Git 索引中从固定基线应用，并核对结果与本地学习分支的 tree ID 一致。

## 验证记录

2026-12-12，Apple Silicon macOS，Python 3.11.15，PyTorch 2.15.0，CPU。拓展测试依赖安装在临时目录，项目依赖仍按各自上游配置。

| 项目 | 静态一致性 | 原版与注释版的运行对照 |
|---|---|---|
| MiniMind | 22 个 Python 文件去标记字节相同、AST 相同、编译通过 | 使用主仓库 `study/minimind/examples/minimind_smoke.py` 的 `check_model`，对照固定上游和注释分支。FP32 dense loss、MoE aux loss 相同，原有 backward、更新、因果性、KV cache、greedy 和 checkpoint 回读检查均通过。 |
| nanochat | 36 个 Python 文件去标记字节相同、AST 相同、编译通过 | 两版本分别执行 `python -m pytest -q tests/test_engine.py tests/test_attention_fallback.py`，均 13 通过、10 跳过。另以 seed 42 对照小型 GQA GPT 的 loss、梯度字节摘要与 prefill/decode 输出。该验证用根 PyTorch 2.15.0，项目固定的 2.9.1 未实测。 |
| SmolLM 文本 | 22 个 Python 文件通过文本、AST 和编译检查；21 个训练 YAML 通过文本和解析值检查 | 对照同版本 `text/evaluation/smollm2/math_utils.py` 的四个固定输入，覆盖 boxed 答案、千位分隔、GSM8K 参考答案和分数格式规范化。 |

完整训练、GPU kernel、多卡通信及 SmolLM 的外部训练和评测框架未运行。SmolLM 视觉链路未纳入本补丁。注释增加的行会改变 traceback 的行号。

本轮新增分支的 Python 源码通过原始字节、AST 和编译对照。Notebook 保留单元结构、输出和元数据，改动单元通过 AST 和编译对照。教材 Markdown 的注释限定于 Python 围栏。llm.c 用现有空行写注释，保留诊断行号，两个版本的 C 预处理文本相同。

| 2026-12-12，Apple Silicon macOS 上的 CPU 运行对照 | 结果 |
|---|---|
| 《从零构建大模型》中英文配套的小型 GPT | 各版本的原版与注释版 logits、embedding 梯度、greedy token 逐值相同，因果断言通过。 |
| 《从零构建推理模型》中英文配套的小型 Qwen3 | 原版与注释版完整前向逐值相同，缓存 decode 与整段前向在容差内一致。 |
| RLHF Book 原版 DPO | 固定输入的损失、chosen/rejected 梯度和指标一致，零 margin 时损失为 ln(2)。 |
| EasyRL DQN Notebook | 选定代码单元中的 MLP 前向逐值相同，两个版本均完成反传。 |
| llm.c | Clang 编译原版和注释版，三位置因果 Attention 输出均为 `10 15 20`，符合手算。 |

其他新增路径已验证源码等价性和补丁恢复。完整训练、外部服务与评测框架、CUDA 和多卡路径未执行。
