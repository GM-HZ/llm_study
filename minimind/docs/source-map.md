# MiniMind 真实源码地图

路径均位于 [upstream/](../upstream/)，固定版本见 [UPSTREAM.md](../UPSTREAM.md)。源码未加教学改动；下表以源码实际符号为导航，后续章节再逐段解剖。

| 文件 | 核心类/函数 | 职责与入口 |
|---|---|---|
| [model/model_minimind.py](../upstream/model/model_minimind.py) | MiniMindConfig | 模型维度、heads、MoE、RoPE 等配置 |
| 同上 | RMSNorm.norm/forward | 最后一轴 RMS 归一化 |
| 同上 | precompute_freqs_cis / apply_rotary_pos_emb | 位置频率表与 Q/K 旋转 |
| 同上 | repeat_kv / Attention.forward | GQA、KV 缓存、mask、SDPA/显式点积 |
| 同上 | FeedForward.forward / MOEFeedForward.forward | gated FFN、专家路由与 aux_loss |
| 同上 | MiniMindBlock.forward | Pre-Norm + Attention + 残差 + FFN + 残差 |
| 同上 | MiniMindModel.forward | Embedding、位置切片、逐层计算、最终 norm |
| 同上 | MiniMindForCausalLM.forward / generate | LM head、next-token CE、生成与采样 |
| [model/model_lora.py](../upstream/model/model_lora.py) | apply_lora / save_lora | LoRA 插入及权重保存 |
| [model/tokenizer.json](../upstream/model/tokenizer.json) | tokenizer 配置 | 已训练 tokenizer 数据 |
| [model/tokenizer_config.json](../upstream/model/tokenizer_config.json) | Chat Template | 对话、特殊标记和工具调用格式 |
| [dataset/lm_dataset.py](../upstream/dataset/lm_dataset.py) | PretrainDataset.__getitem__ | text → BOS/token/EOS/pad → input_ids + labels |
| 同上 | SFTDataset.create_chat_prompt / generate_labels | Chat Template、assistant 目标区域 |
| 同上 | DPODataset / RLAIFDataset / AgentRLDataset | 偏好对、RL prompts、Agent 交互数据 |
| [trainer/train_tokenizer.py](../upstream/trainer/train_tokenizer.py) | get_texts / train_tokenizer / eval_tokenizer | tokenizer 训练及检查 |
| [trainer/train_pretrain.py](../upstream/trainer/train_pretrain.py) | __main__ / train_epoch | 初始化、训练循环、混合精度、累积、保存 |
| [trainer/trainer_utils.py](../upstream/trainer/trainer_utils.py) | init_model / get_lr / lm_checkpoint / SkipBatchSampler | 加载模型、学习率、恢复、批次跳过 |
| [trainer/train_full_sft.py](../upstream/trainer/train_full_sft.py) | train_epoch | SFT 全参训练 |
| [trainer/train_lora.py](../upstream/trainer/train_lora.py) | train_epoch | LoRA SFT |
| [trainer/train_dpo.py](../upstream/trainer/train_dpo.py) | logits_to_log_probs / dpo_loss / train_epoch | chosen/rejected 与 reference log-prob |
| [trainer/train_ppo.py](../upstream/trainer/train_ppo.py) | CriticModel / calculate_rewards / ppo_train_epoch | actor、critic、rollout 与奖励 |
| [trainer/train_grpo.py](../upstream/trainer/train_grpo.py) | calculate_rewards / grpo_train_epoch | group rollout；loss_type 可选 grpo、cispo |
| [trainer/rollout_engine.py](../upstream/trainer/rollout_engine.py) | compute_per_token_logps / RolloutEngine / TorchRolloutEngine / SGLangRolloutEngine / create_rollout_engine | rollout、逐 token log-prob |
| [trainer/train_agent.py](../upstream/trainer/train_agent.py) | parse_tool_calls / execute_tool / rollout_single / rollout_batch / calculate_rewards / rl_train_epoch | 工具解析、交互、奖励与 RL |
| [trainer/train_distillation.py](../upstream/trainer/train_distillation.py) | distillation_loss / train_epoch | 教师与学生 logits、蒸馏 |
| [eval_llm.py](../upstream/eval_llm.py) | 评估/生成入口 | 模型加载和交互验证 |
| [scripts/eval_toolcall.py](../upstream/scripts/eval_toolcall.py) | 工具调用评估入口 | 检查工具能力 |
| [scripts/convert_model.py](../upstream/scripts/convert_model.py) | 权重转换入口 | 模型格式转换 |
| [scripts/serve_openai_api.py](../upstream/scripts/serve_openai_api.py) / [web_demo.py](../upstream/scripts/web_demo.py) | 服务/演示入口 | 应用层，不等于训练核心 |

## 预训练入口到数学核心

`train_pretrain.__main__` → `trainer_utils.init_model` + `PretrainDataset` → `DataLoader` → `train_epoch` → `MiniMindForCausalLM.forward` → `MiniMindModel.forward` → `MiniMindBlock.forward` → `Attention.forward` / `FeedForward.forward`（或 MOEFeedForward）→ LM Head → 交叉熵 → backward → optimizer.step → lm_checkpoint。

先阅读 [张量契约](tensor-shapes.md) 再进入模型实现；完整训练过程见 [训练时序](training-sequence.md)。
