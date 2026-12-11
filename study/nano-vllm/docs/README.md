# Nano-vLLM 深度学习教程：从 Transformer 到 LLM 推理引擎

> **适用读者**：了解 Transformer 模型基本原理的 Java 工程师
> **学习目标**：通过阅读 ~1200 行 Python 代码，完整理解 LLM 推理引擎的每一个核心概念
> **项目地址**：[nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)

## 前置准备

```bash
# 安装 nano-vllm
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git

# 下载模型权重（约 1.2GB）
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## 章节目录

### 基础篇（第1-4章）

| 章节 | 主题 | 核心概念 |
|------|------|----------|
| [第1章](chapters/01-llm-inference-overview.md) | LLM 推理全景：从训练到服务 | 推理引擎架构、计算/内存/自回归三大挑战 |
| [第2章](chapters/02-autoregressive-generation.md) | 自回归生成：LLM 是如何"说话"的 | 条件概率、Sequence 状态机、生成循环 |
| [第3章](chapters/03-tokenizer-and-sampling.md) | Tokenizer 与采样策略：从概率到文字 | BPE 分词、Temperature、Gumbel-Max 采样 |
| [第4章](chapters/04-kv-cache.md) | KV Cache：用空间换时间的核心优化 | KV 缓存原理、显存开销计算、GQA |

### 进阶篇（第5-8章）

| 章节 | 主题 | 核心概念 |
|------|------|----------|
| [第5章](chapters/05-prefill-and-decode.md) | Prefill 与 Decode：推理的两个阶段 | 计算密集 vs 内存密集、slot_mapping |
| [第6章](chapters/06-paged-attention.md) | PagedAttention：像操作系统一样管理显存 | 分页内存、Block 分配/回收、Prefix Caching |
| [第7章](chapters/07-scheduling.md) | 请求调度：如何同时服务多个用户 | Continuous Batching、FCFS、抢占机制 |
| [第8章](chapters/08-flash-attention.md) | FlashAttention 与 Triton Kernel | FlashAttention 原理、Triton GPU 编程 |

### 高级篇（第9-12章）

| 章节 | 主题 | 核心概念 |
|------|------|----------|
| [第9章](chapters/09-cuda-graph.md) | CUDA Graph：消除 CPU 开销的利器 | Kernel Launch 开销、Graph 捕获与重放 |
| [第10章](chapters/10-tensor-parallel.md) | 张量并行：多 GPU 协同推理 | Column/Row 并行、AllReduce、SharedMemory IPC |
| [第11章](chapters/11-model-architecture.md) | 模型架构与权重加载：从文件到 GPU | Qwen3 结构、RoPE、RMSNorm、safetensors 加载 |
| [第12章](chapters/12-benchmark.md) | 性能调优与 Benchmark：端到端实战 | 吞吐量测量、参数调优、与 vLLM 对比 |

## 学习路线建议

```
第1章（全景）→ 第2章（自回归）→ 第3章（采样）→ 第4章（KV Cache）
    ↓
第5章（两阶段）→ 第6章（PagedAttention）→ 第7章（调度）
    ↓
第8章（FlashAttention）→ 第9章（CUDA Graph）→ 第10章（张量并行）
    ↓
第11章（模型架构）→ 第12章（Benchmark）
```

每章都包含：**概念讲解** → **源码解析** → **Hands-on Demo** → **深入学习链接**
