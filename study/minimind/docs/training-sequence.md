# 从预训练到后训练：运行时序与产物

## 1. Pretrain 真实路径

启动点：[trainer/train_pretrain.py](../upstream/trainer/train_pretrain.py)。应从 upstream/trainer/ 运行，默认路径相对于当前目录。此处是静态源码分析，不是运行记录。

```mermaid
sequenceDiagram
    participant Main as __main__
    participant U as trainer_utils
    participant D as PretrainDataset/DataLoader
    participant M as MiniMindForCausalLM
    participant O as GradScaler/AdamW
    participant C as Checkpoint
    Main->>U: init_distributed_mode / setup_seed / init_model
    U-->>Main: model + tokenizer
    Main->>D: load JSONL + sampler
    Main->>C: optional from_resume
    C-->>Main: model / optimizer / scaler / epoch / step
    loop epoch / microbatch
        D-->>Main: input_ids, labels [B,T]
        Main->>U: get_lr
        Main->>M: model(input_ids, labels=labels)
        M-->>Main: loss, aux_loss, logits
        Main->>O: scale((loss+aux)/accum_steps).backward()
        opt accumulation boundary or last step
            Main->>O: unscale / clip_grad_norm / step / update
            Main->>O: zero_grad(set_to_none=True)
        end
        opt save interval and main process
            Main->>C: weights + resume state
        end
    end
    Main->>U: dist barrier / destroy process group if DDP
```

### 数据与 loss

PretrainDataset 每条读取 text，tokenizer 截断至 max_length-2，加 BOS/EOS，pad 至固定长度，复制 labels，并将 pad 位置置为 -100。模型内 logits[:, :-1, :] 对 labels[:, 1:]，只在模型内移位一次，避免训练数据提前移位后重复错位。交叉熵默认平均有效目标；MoE 的 aux_loss 单独加到 CE。

### 优化器与性能

- args.batch_size 是每个进程的 microbatch，完整累积时全局样本数约 batch_size × accumulation_steps × world_size；最后不足的 batch/累积窗口可能不同。
- 每个 microstep 按 get_lr 更新 param group；scaler/backward 在每个 microbatch 运行，optimizer 仅在累积边界或末步更新。
- 梯度累积使用固定 accumulation_steps 作分母，末尾不足完整窗口的缩放需研究；token 数不均时，microbatch 平均也不必等于全局有效 token 加权平均。
- DDP 包装在编译之后（可选），分布式 sampler 控制样本分配。需验证同步成本；不要假设代码已经使用 no_sync 优化累积通信。

### 断点恢复

权重文件用于推理或下一阶段；resume 文件包含原始 model/optimizer、epoch、step、world_size 与可选 scaler 等。SkipBatchSampler 跳过已完成 batch。当前实现保存条件与累积边界不强制对齐，且不保存完整 RNG/data state/未提交梯度；不能保证任意 step 断点 bitwise 等价。GPU 数变化时 step 转换也需实测。该问题列为第16章的对照实验。

## 2. 后训练不是单一固定流水线

| 入口 | 默认数据路径（相对 trainer/） | 默认初始化 | 目标/产物 |
|---|---|---|---|
| train_pretrain.py | ../dataset/pretrain_t2t_mini.jsonl | none | pretrain 权重 |
| train_full_sft.py | ../dataset/sft_t2t_mini.jsonl | pretrain | full_sft |
| train_lora.py | ../dataset/lora_medical.jsonl | full_sft | LoRA 参数 |
| train_dpo.py | ../dataset/dpo.jsonl | full_sft | dpo 权重 |
| train_ppo.py | ../dataset/rlaif.jsonl | full_sft | actor / critic 相关状态 |
| train_grpo.py | ../dataset/rlaif.jsonl | full_sft | grpo 权重；loss_type 默认 cispo |
| train_agent.py | ../dataset/agent_rl.jsonl | full_sft | agent 权重；工具交互与奖励 |
| train_distillation.py | ../dataset/sft_t2t_mini.jsonl | 配置中的 teacher/student 权重 | full_dist |

后训练可能还需要 reward model、外部 rollout 服务及额外数据。先检查各脚本 --help、源码与官方训练说明，不要串行执行全部脚本。SFTDataset 按 assistant 内容标注可监督 token；DPO 对偏好对，RL 以采样、奖励和更新闭环为主。

## 3. 验证计划

先验证独立 CPU 张量和梯度实验 → 真实 MiniMind 小配置 forward/backward 与缓存一致性 → 合成 JSONL 的 trainer smoke test → 小数据预训练 → checkpoint 恢复对照 → SFT → 选择一种后训练 → 评测。第一步已在前次执行。本轮新增了其余阶段的课程实验、真实模型 smoke 和 stage runner，实际运行结果待本地验证。命令与预期产物见 [本地完整验证指南](local-validation.md)。
