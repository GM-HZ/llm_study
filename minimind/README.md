# MiniMind：从小白到专家的 LLM 训练学习工程

目标：从随机初始化模型权重开始，理解并最终独立实现数据、模型、预训练、后训练、评测与部署。不是简单运行框架，也不是仅收藏源码。

## 当前交付范围

- 固定上游版本与许可；[UPSTREAM.md](UPSTREAM.md) 记录原版 31 个文本文件。
- [study/](study/) 为全部22个 Python 文件（含2个空包初始化文件）的教学注释镜像，20个非空文件新增关键注释；原版仍在 [upstream/](upstream/)。
- 24章课程全部使用统一的 examples/course_labs.py 入口（lab01–lab24），包含逐章可执行实验和不变量断言。第01章基础算子供后续章节复用。
- 真实 MiniMind 小模型 smoke test；预训练、SFT、LoRA、DPO、PPO、GRPO、CISPO、Agent、蒸馏、评测与导出的隔离工作目录运行器。
- 本次新增代码、真实 trainer、MPS/CUDA/ROCm/DDP 运行尚待本地验证，**不宣称已全部测试通过**。第01章合并前的历史实测仍见 [实验001](experiments/001-tensor-basics.md)。本次对照注释进行了逐文件去除注释文本一致性检查；AST 与实际执行由本地验证入口检查。

全局规范已升级为九项专项标准（见根 [AGENTS.md](../AGENTS.md)）；现有课程、源码和工具尚需逐步迁移至严格类型、命名、数学和教学验收要求。遵循「重理解，轻抽象」：保留原项目结构，观测、性能、设备兼容和工程辅助设施按需实现；四种设备不是全功能兼容目标。

## 从这里开始

[本地完整验证指南](docs/local-validation.md) · [设备支持矩阵](docs/hardware-support.md) · [架构](docs/architecture.md) · [源码地图](docs/source-map.md) · [训练时序](docs/training-sequence.md) · [张量契约](docs/tensor-shapes.md) · [AGENTS.md](AGENTS.md)

```bash
# 从 llm_study/minimind/ 运行，建议 Python 3.11，先按本机硬件安装 PyTorch
python tools/verify_annotations.py
python -m examples.course_labs --all
# 也可单独执行任意章节（1–24）
python -m examples.course_labs --chapter 1
python -m unittest discover -s tests -v

# 安装真实 MiniMind smoke 的依赖后
python -m pip install -r requirements-smoke.txt
python -m examples.minimind_smoke --source study --device cpu
python -m examples.minimind_smoke --source upstream --device cpu

# 真实 trainer 分阶段执行（首次建议先 dry run）
python -m tools.run_stage all --mock-reward --dry-run
python -m tools.run_stage pretrain
python -m tools.run_stage sft
```

完成上述基础检查后，按运行指南执行后训练。所有真实 trainer 在 runs/ 下隔离运行，默认 CPU tiny profile，无需下载大数据；--mock-reward 仅为 RL 测试桩，不是正式训练奖励模型。模型质量和资源扩展另行实测。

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
  upstream/            # 固定原始源码、tokenizer、Apache-2.0
  study/               # 注释镜像（只加 STUDY 注释）
  docs/chapters/        # 24章学习正文
  docs/local-validation.md
  examples/            # 独立教学代码、真实 MiniMind smoke
  tests/               # 数值、梯度、命令与 fixture 回归
  tools/               # 注释验证、合成数据、stage runner、评测导出
  configs/tiny.json    # 极小真实训练配置
  experiments/         # 实测记录/待执行验收清单
  runs/                # 本地生成物，Git 忽略
```

模型权重、语料、真实 GPU 训练结果不随仓库发布。CPU/MPS/CUDA/ROCm 的安装、后端探测、验证范围与状态参见设备支持矩阵。实验记录必须注明硬件、依赖、代码 commit、输入数据、配置、命令、结果及限制。
