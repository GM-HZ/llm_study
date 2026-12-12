# SmolLM 文本链路学习指南

应用[学习补丁](smollm-text.patch)后，从本地 `projects/04_smollm/STUDY.md` 开始。下方源码链接指向固定上游版本。分支恢复步骤见[恢复命令](README.md#重克隆后恢复)。

基于 huggingface/smollm 的 `438be18dae658a638f3a6976fdf5190bb6d68619`，许可证见 [LICENSE](https://github.com/huggingface/smollm/blob/438be18dae658a638f3a6976fdf5190bb6d68619/LICENSE)。学习范围是 [text/](https://github.com/huggingface/smollm/blob/438be18dae658a638f3a6976fdf5190bb6d68619/text/README.md) 的 Python 源码、训练 YAML 和 [本地文本推理](https://github.com/huggingface/smollm/blob/438be18dae658a638f3a6976fdf5190bb6d68619/tools/smollm_local_inference/README.md) 的 Python 示例。

| 阶段 | 入口 | 从数据或状态追踪 |
|---|---|---|
| 数据选择 | [FineWeb-Edu](https://github.com/huggingface/smollm/blob/438be18dae658a638f3a6976fdf5190bb6d68619/text/data/fineweb-edu/README.md)、[FineMath](https://github.com/huggingface/smollm/blob/438be18dae658a638f3a6976fdf5190bb6d68619/text/data/finemath/README.md) | 文档 → 质量评分 → 分数筛选 → token 分片 |
| 文本预训练 | [Nanotron 启动](https://github.com/huggingface/smollm/blob/438be18dae658a638f3a6976fdf5190bb6d68619/text/pretraining/README.md)、[SmolLM3 第一阶段](https://github.com/huggingface/smollm/blob/438be18dae658a638f3a6976fdf5190bb6d68619/text/pretraining/smollm3/stage1_8T.yaml) | 分片权重、序列长度、并行组、恢复路径、学习率与步数 |
| 预训练续跑 | [FineMath 持续预训练](https://github.com/huggingface/smollm/blob/438be18dae658a638f3a6976fdf5190bb6d68619/text/pretraining/continual-pretraining/README.md)、[32K](https://github.com/huggingface/smollm/blob/438be18dae658a638f3a6976fdf5190bb6d68619/text/pretraining/smollm3/long_context_4k_to_32k.yaml)、[64K](https://github.com/huggingface/smollm/blob/438be18dae658a638f3a6976fdf5190bb6d68619/text/pretraining/smollm3/long_context_32k_to_64.yaml) | 训练集合、上下文长度、RoPE theta、optimizer / scheduler 是否续接 |
| 指令数据与微调 | [SmolTalk](https://github.com/huggingface/smollm/blob/438be18dae658a638f3a6976fdf5190bb6d68619/text/data/smoltalk/README.md)、[TRL 训练入口](https://github.com/huggingface/smollm/blob/438be18dae658a638f3a6976fdf5190bb6d68619/text/finetuning/train.py) | 合成与过滤样本、文本列、LoRA 目标模块、累计 batch |
| 推理与评测 | [本地文本推理](https://github.com/huggingface/smollm/blob/438be18dae658a638f3a6976fdf5190bb6d68619/tools/smollm_local_inference/README.md)、[SmolLM2 tasks](https://github.com/huggingface/smollm/blob/438be18dae658a638f3a6976fdf5190bb6d68619/text/evaluation/smollm2/tasks.py)、[SmolLM3 tasks](https://github.com/huggingface/smollm/blob/438be18dae658a638f3a6976fdf5190bb6d68619/text/evaluation/smollm3/tasks.py) | prompt → 生成 → 答案抽取或 judge → 聚合指标 |

```text
原始文本 → 评分或过滤 → tokenizer → token 分片
    → Nanotron run_train.py + YAML → checkpoint
语料 + checkpoint → TRL SFTTrainer → LoRA 更新
checkpoint → LightEval 推理 → Doc / gold → 指标
```

预训练张量计算、梯度累积与 collective 的实现位于上游指定版本的 Nanotron。这个仓库提供数据脚本、训练配置和 launcher。评测的 generation 和聚合由 LightEval 及后端执行。实际运行前参考各目录的环境说明，区分配置里的远程 checkpoint、本地数据路径和集群资源。

读 `stage1_8T.yaml` 时先算一个更新步的名义全局 token 数：3 × 1 × 192 × 4096 = 2,359,296。TP=2 表示两路层内分片，不能再把 token 数乘 2。然后对照 32K 和 64K 配置的累积步数、数据并行度与恢复标志，看长上下文阶段如何控制每步规模。SmolLM3 的 16 个 Q 头与 4 个 KV 头构成 GQA，单个 KV 头服务 4 个 Q 头。
