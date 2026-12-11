# MiniMind 固定版本架构

依据 [上游版本](../UPSTREAM.md) 实际的 [模型实现](../upstream/model/model_minimind.py)、[预训练脚本](../upstream/trainer/train_pretrain.py) 与 [数据集](../upstream/dataset/lm_dataset.py)。本图描述已存在的上游代码，不代表本仓库已经复现所有阶段。

## 1. 系统边界

```mermaid
flowchart TD
    D[JSONL 数据] --> Tok[Tokenizer / Chat Template]
    Tok --> DS[Dataset / DataLoader]
    DS --> P[Pretrain 或 SFT trainer]
    P --> LM[MiniMindForCausalLM]
    LM --> Loss[Cross Entropy + MoE aux loss]
    Loss --> Grad[Backward / 梯度累积]
    Grad --> Opt[AdamW / 梯度裁剪]
    Opt --> CK[权重与恢复 checkpoint]
    CK --> Post[DPO / PPO / GRPO / CISPO / Agent / 蒸馏]
    Post --> Eval[eval_llm / eval_toolcall]
    CK --> Eval
    Post --> Deploy[convert_model / API / Web demo]
    Eval --> Feedback[人工分析与后续实验]
```

Tokenizer 将文本映射为整数 ID，不是 embedding。Dataset 定义标签及 mask；Model 计算 logits、loss；Trainer 才决定更新参数、保存和恢复。DPO、PPO、GRPO/CISPO、LoRA 和 Agent RL 是可选择的训练路径，不是每个模型必须依次全部运行。

## 2. 模型内部

```mermaid
flowchart TD
    IDs["input_ids [B,T]"] --> E["Embedding [B,T,D]"]
    E --> N1[RMSNorm]
    N1 --> Proj["Q / K / V projections"]
    Proj --> QK["Q/K RMSNorm + RoPE"]
    QK --> GQA["GQA / causal attention"]
    GQA --> O[Output projection]
    E --> R1[Residual add]
    O --> R1
    R1 --> N2[RMSNorm]
    N2 --> FFN["SwiGLU FFN 或 MoE"]
    R1 --> R2[Residual add]
    FFN --> R2
    R2 --> Repeat["重复 L 层"]
    Repeat --> FN[Final RMSNorm]
    FN --> Head["LM Head [B,T,V]"]
    Head --> Shift["Logits/labels 移位"]
    Shift --> CE[Cross Entropy]
```

上图简化显示 Q/K 与 V 的分支：RoPE 作用于 Q/K，V 不旋转。Layer 使用 Pre-Norm 残差结构；dense 路径使用 gated FFN，MoE 路径使用专家路由并汇总辅助 loss。实现支持缓存：每层存储未重复 KV heads 的 K/V；生成时随序列增长。

固定版本 `MiniMindConfig` 默认 D=768、L=8、V=6400、Hq=8、Hkv=4、Dh=96，FFN intermediate_size=2432（按代码向上取整到64的倍数），默认 dense，默认权重绑定，max_position_embeddings=32768。预训练 CLI 默认 max_seq_len=340，不可将位置表容量误当实际训练过的上下文长度。权重绑定配置下 embedding 与 LM head 共享参数。

## 3. 运行与资源边界

- CPU：数据预处理与极小模型正确性实验；GPU：矩阵运算、训练和推理。
- CUDA 路径可启用 autocast/GradScaler；分布式初始化使用 NCCL，具体设备兼容性待测。
- SDPA 路径由条件选择，PyTorch 实际选择的 attention backend 依设备、dtype 和版本而异，不等于一定执行 FlashAttention kernel。
- 推理生成使用 `generate`；温度、top-k/top-p、EOS 与 KV Cache 在生成循环中处理。
- `rollout_engine.py` 为 RL 生成样本，包含 Torch/SGLang 选项；其状态、权重同步和实际服务依赖需要单独研究。
- 数据、权重和 checkpoint 是外部产物，不提交到 Git。

继续：[源码地图](source-map.md)、[训练时序](training-sequence.md)、[张量契约](tensor-shapes.md)。
