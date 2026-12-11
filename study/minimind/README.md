# MiniMind：从小白到专家的 LLM 训练学习工程

目标：从随机初始化模型权重开始，理解并最终独立实现数据、模型、预训练、后训练、评测与部署。不是简单运行框架，也不是仅收藏源码。

## 当前交付范围

- 固定上游版本与许可；[UPSTREAM.md](UPSTREAM.md) 记录原版 31 个文本文件。
- [study/](study/) 为全部22个 Python 文件（含2个空包初始化文件）的教学注释镜像，20个非空文件新增关键注释；原版仍在 [upstream/](upstream/)。
- 24章 V2：全部升级数学手算、代码对应、练习与答案；自主课程代码按六个知识领域拆分，完整类型签名、描述性命名及具名中间张量；保留统一 examples.course_labs 入口（lab01–lab24）。
- 新增独立 AdamW、稳定 CE、GQA/SDPA 数值对照、RoPE 相对位置、MoE 手算、KL 梯度；PPO bandit、DPO TinyLM、受限工具动作 Agent RL、held-out CE/PPL 与 checkpoint roundtrip。它们是教学参考，并不等价真实 LLM 能力或正式训练配方。
- 真实 MiniMind 小模型 smoke test；预训练、SFT、LoRA、DPO、PPO、GRPO、CISPO、Agent、蒸馏、评测与导出的隔离工作目录运行器。
- V2 新代码及真实 tokenizer/Dataset、trainer、MPS/CUDA/ROCm/DDP 尚待本地运行；本轮仅作仓库结构、接口、引用与源码审查，未运行 Python 语法/严格类型检查和新增测试。执行环境无法拉取远端源码。第01章旧版本实测见 [实验001](experiments/001-tensor-basics.md)，V2 验收见 [实验003](experiments/003-course-v2.md)。原始源码与注释镜像不变。

全局规范已升级为九项专项标准（见根 [AGENTS.md](../../AGENTS.md)）；本轮优先升级24章自主课程代码及文档；原版、纯注释镜像和已有 stage runner/真实模型 smoke 不进行全面重构。遵循「重理解，轻抽象」：保留原项目结构，观测、性能、设备兼容和工程辅助设施按需实现；四种设备不是全功能兼容目标。

## 环境初始化（uv 推荐，不强制）

本模块已有 [pyproject.toml](pyproject.toml)，默认推荐 Python 3.11，依赖范围支持 3.11–3.12；这不是发布用 Python 包，也无需重新执行 uv init。基础24章只安装 PyTorch，真实数据/模型 smoke 再按需安装可选依赖。

```bash
# 从 llm_study/study/minimind/ 执行；已有环境可直接使用，无需重复创建
uv venv --python 3.11
# CPU-only 示例（Linux/Windows）；Apple Silicon 用下一段说明
uv pip install --torch-backend=cpu -r pyproject.toml
uv run --no-sync python -m examples.course_labs --chapter 1
# 需要真实 MiniMind smoke 时，在同一环境选择相同 torch 后端
uv pip install --torch-backend=cpu -r pyproject.toml --extra smoke
```

Apple Silicon 使用 PyPI 的匹配 macOS PyTorch wheel：`uv pip install -r pyproject.toml`；CUDA/ROCm 按 [PyTorch 官方安装指引](https://pytorch.org/get-started/locally/) 选择 wheel/index，或使用相容 uv 的 `--torch-backend` 明确指定。不要对已手动安装特定 GPU wheel 的环境盲目执行 `uv sync` 或不带 `--no-sync` 的 `uv run`。

不使用 uv 也可以：创建/激活 Python 3.11 venv 或 Conda 环境，按实际硬件 `python -m pip install` 对应的 torch（课程基线 >=2.6），再按需安装 `requirements-smoke.txt`。详细步骤、环境检查、完整训练依赖及限制见 [本地验证指南](docs/local-validation.md#0-环境与依赖)。本次仅初始化配置并检查 TOML/依赖声明，未安装目标设备依赖或完成模型测试；未生成通用 uv.lock。

## 从这里开始

[本地完整验证指南](docs/local-validation.md) · [设备支持矩阵](docs/hardware-support.md) · [架构](docs/architecture.md) · [源码地图](docs/source-map.md) · [训练时序](docs/training-sequence.md) · [张量契约](docs/tensor-shapes.md) · [AGENTS.md](AGENTS.md)

```bash
# 从 llm_study/study/minimind/ 运行，先激活上述虚拟环境（或使用 uv run --no-sync python）
python tools/verify_annotations.py
python -m examples.course_labs --all
# 也可单独执行任意章节（1–24）
python -m examples.course_labs --chapter 1
python -m unittest discover -s tests -v

# 安装真实 MiniMind smoke 的依赖后
python -m pip install -r requirements-smoke.txt
python -m examples.tokenizer_dataset_smoke --source study
python -m examples.minimind_smoke --source study --device cpu
python -m examples.minimind_smoke --source upstream --device cpu

# 真实 trainer 分阶段执行（首次建议先 dry run）
python -m tools.run_stage all --mock-reward --dry-run
python -m tools.run_stage pretrain
python -m tools.run_stage sft
```

完成上述基础检查后，按运行指南执行后训练。所有真实 trainer 在 runs/ 下隔离运行，默认 CPU tiny profile，无需下载大数据；--mock-reward 仅为 RL 测试桩，不是正式训练奖励模型。模型质量和资源扩展另行实测。

## 课程源码导航（V2）

| 章节 | 直接阅读的实现 |
|---|---|
| 01–04 | [fundamentals.py](examples/fundamentals.py) |
| 05–06 | [data_processing.py](examples/data_processing.py) |
| 07–11 | [model_architecture.py](examples/model_architecture.py) |
| 12–16 | [pretraining.py](examples/pretraining.py) |
| 17–23 | [post_training.py](examples/post_training.py) |
| 24 | [end_to_end.py](examples/end_to_end.py) |

[course_labs.py](examples/course_labs.py) 只负责显式导入、章节号、seed 与 JSON 输出，无插件框架。需要真实词表/数据边界时读 [tokenizer_dataset_smoke.py](examples/tokenizer_dataset_smoke.py)；真实原版模型读 [minimind_smoke.py](examples/minimind_smoke.py)。

## 24章学习路线

| 章 | 课程 | 核心源码 |
|---|---|---|
| 01 | [张量、向量、矩阵与广播](docs/chapters/01-tensor.md) | Attention / CE |
| 02 | [自动微分、计算图与反向传播](docs/chapters/02-autograd.md) | train_pretrain / backward |
| 03 | [SGD、AdamW、学习率](docs/chapters/03-optimizer.md) | trainer_utils.get_lr |
| 04 | [GPU、显存、混合精度](docs/chapters/04-precision-memory.md) | AMP / resolve_dtype |
| 05 | [Tokenizer、BPE、词表](docs/chapters/05-tokenizer-bpe.md) | train_tokenizer |
| 06 | [Dataset、数据配比、DataLoader](docs/chapters/06-data-pipeline.md) | lm_dataset / sampler |
| 07 | [Embedding 与 RoPE](docs/chapters/07-embedding-rope.md) | MiniMindModel / RoPE |
| 08 | [MHA、GQA、Causal Attention 与 KV Cache](docs/chapters/08-attention-gqa.md) | Attention / repeat_kv |
| 09 | [RMSNorm、SiLU、SwiGLU、FFN](docs/chapters/09-norm-ffn.md) | RMSNorm / FeedForward |
| 10 | [Decoder-only Transformer](docs/chapters/10-transformer.md) | MiniMindBlock / CausalLM |
| 11 | [MoE、专家路由与负载均衡](docs/chapters/11-moe-routing.md) | MOEFeedForward |
| 12 | [参数初始化与预训练](docs/chapters/12-pretraining.md) | init_model / train_pretrain |
| 13 | [Cross Entropy、Mask、梯度](docs/chapters/13-cross-entropy.md) | CausalLM.forward |
| 14 | [完整训练循环](docs/chapters/14-training-loop.md) | train_epoch |
| 15 | [梯度累积、混合精度、DDP](docs/chapters/15-gradient-accum-ddp.md) | DDP / AMP |
| 16 | [Checkpoint、恢复与评测](docs/chapters/16-checkpoint.md) | lm_checkpoint |
| 17 | [SFT、Chat Template、监督区域](docs/chapters/17-sft.md) | SFTDataset / train_full_sft |
| 18 | [LoRA 低秩适配](docs/chapters/18-lora.md) | model_lora / train_lora |
| 19 | [DPO 偏好对齐](docs/chapters/19-dpo.md) | DPODataset / dpo_loss |
| 20 | [PPO、GRPO、CISPO](docs/chapters/20-ppo-grpo-cispo.md) | RL trainers / rollout |
| 21 | [Tool Calling 与结构化输出](docs/chapters/21-tool-calling.md) | chat template / eval_toolcall |
| 22 | [Agentic RL 与动作 mask](docs/chapters/22-agentic-rl.md) | train_agent |
| 23 | [蒸馏与思考训练](docs/chapters/23-distillation.md) | train_distillation |
| 24 | [完整训练、评测、量化及部署](docs/chapters/24-end-to-end.md) | eval / convert / API |

学习方式：每章依次掌握动机、数学与手算、最小实现、真实源码位置、工程边界、实验与进阶。不要以章节存在等同掌握，也不要将教学实验当工业训练效果。

## 目录

```text
minimind/
  pyproject.toml        # 项目依赖；uv 可选，不绑定包管理器
  .python-version       # 默认推荐 Python 3.11
  upstream/            # 固定原始源码、tokenizer、Apache-2.0
  study/               # 注释镜像（只加 STUDY 注释）
  docs/chapters/        # 24章学习正文
  docs/local-validation.md
  examples/            # 六个领域文件 + 统一 course_labs CLI + tokenizer/model smoke
  tests/               # 数值、梯度、命令与 fixture 回归
  tools/               # 注释验证、合成数据、stage runner、评测导出
  configs/tiny.json    # 极小真实训练配置
  experiments/         # 实测记录/待执行验收清单
  runs/                # 本地生成物，Git 忽略
```

模型权重、语料、真实 GPU 训练结果不随仓库发布。CPU/MPS/CUDA/ROCm 的安装、后端探测、验证范围与状态参见设备支持矩阵。实验记录必须注明硬件、依赖、代码 commit、输入数据、配置、命令、结果及限制。
