# MiniMind：从小白到专家的 LLM 训练学习工程

目标：从随机初始化模型权重开始，理解并最终独立实现数据、模型、预训练、后训练、评测与部署。学习对象是固定版本 MiniMind 的真实源码，而不是黑盒使用训练框架。

## 当前状态（第一阶段）

- [x] 上游源码固定版本及许可证：见 [UPSTREAM.md](UPSTREAM.md)
- [x] 全局架构、源码导航、训练时序与张量契约
- [x] 第一章：张量、矩阵与 Next Token Prediction；独立 PyTorch CPU 示例和五项单元测试通过
- [ ] 其余23章逐章完成教学代码、文档、测试
- [ ] 原始 MiniMind 小配置端到端训练与 GPU/ROCm 兼容性实测

## 导航

| 文件 | 解决什么问题 |
|---|---|
| [AGENTS.md](AGENTS.md) | 模块专属学习与研发规则 |
| [架构](docs/architecture.md) | 模型、数据、训练器、推理和产物边界 |
| [源码地图](docs/source-map.md) | 从问题定位到实际文件、类、方法 |
| [训练时序](docs/training-sequence.md) | Pretrain 主循环及阶段切换 |
| [张量契约](docs/tensor-shapes.md) | 从 token 到 logits、loss、GQA/KV cache、MoE 的维度 |
| [第01章：张量、矩阵与广播](docs/chapters/01-tensor.md) | 直觉、手算、数学、真实源码、实验 |
| [CPU 实验记录](experiments/001-tensor-basics.md) | 实测命令、环境、结果与限制 |
| [上游源码](upstream/) | 固定原始实现，非逐行教学注释版本 |

## 24章学习路线

状态：只有第01章已经交付；其余是计划，不用空文件冒充完成章节。

| 章 | 主题 | 主要源码/学习对象 | 状态 |
|---|---|---|---|
| 01 | 张量、向量、矩阵与广播 | Attention.forward、CausalLM.forward | [完成](docs/chapters/01-tensor.md) |
| 02 | Autograd、计算图与反向传播 | train_pretrain.train_epoch | 计划 |
| 03 | SGD、AdamW、学习率 | trainer_utils.get_lr、optimizer | 计划 |
| 04 | GPU、显存、混合精度 | autocast、GradScaler、resolve_dtype | 计划 |
| 05 | Tokenizer、BPE、词表 | train_tokenizer.py、tokenizer.json | 计划 |
| 06 | 数据集、配比、DataLoader | PretrainDataset、SFTDataset、SkipBatchSampler | 计划 |
| 07 | Embedding 与位置编码 | MiniMindModel、precompute_freqs_cis | 计划 |
| 08 | MHA、GQA、RoPE | Attention、repeat_kv、apply_rotary_pos_emb | 计划 |
| 09 | RMSNorm、SwiGLU 与 FFN | RMSNorm、FeedForward | 计划 |
| 10 | Transformer 完整结构 | MiniMindBlock、MiniMindForCausalLM | 计划 |
| 11 | MoE、专家路由 | MOEFeedForward、aux_loss | 计划 |
| 12 | 参数初始化与自回归预训练 | MiniMindConfig、init_model | 计划 |
| 13 | CrossEntropy、Mask、梯度 | MiniMindForCausalLM.forward | 计划 |
| 14 | 完整训练循环、学习率调度 | train_pretrain.py | 计划 |
| 15 | 梯度累积、混合精度、DDP | train_pretrain.py、trainer_utils.py | 计划 |
| 16 | Checkpoint、恢复、评测 | lm_checkpoint、eval_llm.py | 计划 |
| 17 | SFT 与 Chat Template | SFTDataset、train_full_sft.py | 计划 |
| 18 | LoRA | model_lora.py、train_lora.py | 计划 |
| 19 | DPO 与偏好对齐 | DPODataset、dpo_loss | 计划 |
| 20 | PPO、GRPO、CISPO | train_ppo.py、train_grpo.py、rollout_engine.py | 计划 |
| 21 | Tool Calling 与结构化输出 | tokenizer_config、eval_toolcall.py | 计划 |
| 22 | Agentic RL | train_agent.py、AgentRLDataset | 计划 |
| 23 | 蒸馏与思考训练 | train_distillation.py、思考数据/奖励 | 计划 |
| 24 | 完整训练、评测、量化、推理 | eval_llm.py、convert_model.py、nano-vllm；量化扩展非上游保证 | 计划 |

## 第一个可执行实验

在 minimind/ 下运行（已在 Python 3.13.5 / PyTorch 2.10.0+cpu 验证；本机可使用相容 PyTorch 版本）：

```bash
python -m examples.tensor_basics
python -m unittest discover -s tests -v
```

如无 PyTorch，先按 [PyTorch 安装指引](https://pytorch.org/get-started/locally/) 为本机 OS/硬件选择相应版本。此教学实验无需 datasets、Transformers、外部模型或 GPU。

## 上游训练入口（待本地验证）

单独建立 Python 环境，推荐先选择 Python 3.10/3.11 与兼容 PyTorch；安装前检查 CUDA/ROCm 和依赖版本。上游 [requirements.txt](upstream/requirements.txt) 包含较多完整功能依赖，torch 版本在文件中为注释，不能依赖它自动安装正确 GPU 版本。

```bash
cd upstream
# 先按硬件选择并安装 torch，再安装上游依赖（需要联网）。
python -m pip install -r requirements.txt
cd trainer
python train_pretrain.py --help
```

数据准备及真实训练说明以 [固定版本官方 README](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/README.md) 为准。预训练脚本默认使用 ../dataset/pretrain_t2t_mini.jsonl，数据文件不在仓库中。从 trainer/ 执行以匹配原始相对路径。第一次训练前先验证 tokenizer、参数量、样本、loss 与显存，避免直接启动默认训练规模。

目录：upstream/ 原始源码；docs/ 讲解；examples/ 独立教学代码；tests/ 回归测试；experiments/ 实测记录。后续再按需要添加 configs/ 与带注释学习版源码。
