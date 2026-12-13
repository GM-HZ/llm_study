# nanochat 源码学习指南

基于 karpathy/nanochat 的 `92d63d4e8bb4df75c3b71618f31ddde2378b2bcd`。许可证和上游运行说明见 [LICENSE](LICENSE) 与 [README](README.md)。中文 `# STUDY:` 注释覆盖该版本的 36 个受 Git 管理的 Python 文件，核心张量操作结合实际调用链阅读。

| 阶段 | 入口 | 跟踪的数据 |
|---|---|---|
| 数据与词表 | [nanochat.dataset](nanochat/dataset.py)、[tok_train](scripts/tok_train.py) | 分片、row group、文本流、BPE、特殊 token 与 token 字节数 |
| 预训练 | [base_train](scripts/base_train.py)、[dataloader](nanochat/dataloader.py)、[GPT](nanochat/gpt.py) | 局部 [B,T] 输入与目标、全局更新 token 数、loss、梯度、优化状态 |
| 指令微调 | [chat_sft](scripts/chat_sft.py)、[render_conversation](nanochat/tokenizer.py) | 对话格式、监督掩码、目标 -1 和验证 loss |
| 强化学习 | [chat_rl](scripts/chat_rl.py)、[GSM8K](tasks/gsm8k.py) | 同题多样本、组内中心化优势、有效 token log-prob 和 pass@k |
| 推理 | [chat_cli](scripts/chat_cli.py)、[Engine](nanochat/engine.py)、[Attention](nanochat/flash_attention.py) | prefill、每层 KV、缓存位置、decode、采样状态 |
| 评估 | [base_eval](scripts/base_eval.py)、[chat_eval](scripts/chat_eval.py) | bits per byte、CORE、分类和生成式任务分数 |

```text
Parquet → rank 分片 → BOS best-fit → [B,T] token/target → GPT.forward → CE
        → micro-batch backward → MuonAdamW.step → 参数 / optimizer 分片 / 数据游标
checkpoint → Engine.generate → 单行 prefill → 多行 KV → decode → token / mask
```

建议从 Attention 的 [B,T,H,Dh] 布局入手。取 Q 长度 2、K 长度 5，手算窗口 1 下的可见列，再对照 `_sdpa_attention` 和 `tests/test_attention_fallback.py`。阅读优化器时分别跟踪小参数的 all-reduce 与矩阵堆栈的 reduce-scatter / all-gather，明确 rank 同步发生在哪一阶段。

运行环境按上游 `pyproject.toml` 选择 CPU 或 CUDA extra。CPU 验证可从 `tests/test_engine.py` 与 SDPA 用例开始，避免下载模型或语料。FA3、FP8、多 rank 和正式训练各有对应设备和数据要求。
