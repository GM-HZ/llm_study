# 第5章 Prefill 与 Decode：推理的两个阶段

> **学习目标**：理解 LLM 推理中 Prefill 和 Decode 两个截然不同的阶段，它们在计算模式、性能特征和实现细节上的差异，以及 nanovllm 如何高效调度这两个阶段。

---

## 5.1 两个阶段的直觉理解

LLM 推理不是"一次性完成"的过程，而是分为两个截然不同的阶段：**Prefill（预填充）**和**Decode（解码）**。理解这个区别是掌握 LLM 推理优化的关键。

### Java 类比

作为 Java 工程师，你可以这样类比：

```
Prefill 阶段 = 编译期
  - 一次性处理大量源代码（整个 prompt）
  - 进行密集的语法分析、类型检查（大量矩阵乘法）
  - 生成中间表示（填充 KV Cache）
  - 计算密集型，CPU/GPU 满载运行

Decode 阶段 = 运行期
  - 逐条执行指令（每次只处理 1 个 token）
  - 依赖编译期生成的中间表示（读取 KV Cache）
  - 内存密集型，主要瓶颈是数据访问
  - 延迟敏感，需要快速响应
```

### 时间线视角

```
用户输入: "请解释什么是 Transformer 架构？"

Prefill 阶段 (一次性):
  Token 1:  "请"    ──┐
  Token 2:  "解释"   │
  Token 3:  "什么"   ├─ 并行处理，耗时 ~100ms
  Token 4:  "是"    │
  Token 5:  "Transformer" │
  Token 6:  "架构"  │
  Token 7:  "？"  ──┘

Decode 阶段 (逐步生成):
  Token 8:  "Transformer"  ──┐
  Token 9:  "是"            ├─ 每步 ~2ms
  Token 10: "一种"          │
  Token 11: "深度"          │
  Token 12: "学习"          │
  ... (继续生成 50+ tokens)  │
  Token 58: "<EOS>"        ──┘
```

**关键洞察**：
- **Prefill**：一次性处理整个 prompt，所有 token 的计算可以并行
- **Decode**：每次只生成 1 个 token，必须串行执行（因为下一个 token 依赖于上一个）

## 5.2 Prefill 阶段详解

Prefill 阶段的核心任务是**处理用户输入的 prompt**，为后续的 decode 阶段做好准备。

### 计算特征

- **计算密集型（Compute-bound）**：主要瓶颈是矩阵乘法
- **高 GPU 利用率**：所有计算核心满载运行
- **并行度高**：prompt 中的所有 token 可以同时计算

### 主要工作

1. **Token 编码**：将 prompt 转换为 token IDs
2. **并行前向传播**：一次性处理所有 prompt token
3. **填充 KV Cache**：将计算出的 Key 和 Value 缓存到显存中
4. **生成第一个输出 token**：基于 prompt 预测下一个 token

### 在 nanovllm 中的体现

在 `nanovllm/engine/scheduler.py` 中，prefill 的调度逻辑非常简洁：

```python
def schedule(self) -> tuple[list[Sequence], bool]:
    # prefill 阶段
    scheduled_seqs = []
    num_seqs = 0
    num_batched_tokens = 0
    while self.waiting and num_seqs < self.max_num_seqs:
        seq = self.waiting[0]
        # 检查资源限制：显存是否足够、token 数是否超限
        if num_batched_tokens + len(seq) > self.max_num_batched_tokens or not self.block_manager.can_allocate(seq):
            break
        
        # 分配物理块（KV Cache 空间）
        self.block_manager.allocate(seq)
        
        # 更新统计信息
        num_batched_tokens += len(seq) - seq.num_cached_tokens
        num_seqs += 1
        
        # 状态转换：WAITING → RUNNING
        seq.status = SequenceStatus.RUNNING
        
        # 从 waiting 队列移到 running 队列
        self.waiting.popleft()
        self.running.append(seq)
        scheduled_seqs.append(seq)
    
    # 返回 (序列列表, is_prefill=True)
    if scheduled_seqs:
        return scheduled_seqs, True
```

**关键操作**：
- `block_manager.allocate(seq)`：为序列分配物理块，用于存储 KV Cache
- `num_batched_tokens += len(seq) - seq.num_cached_tokens`：计算需要处理的 token 数量（减去已缓存的）
- 返回 `is_prefill=True`：告诉 model_runner 这是 prefill 阶段

### 性能特征

| 指标 | 特征 |
|:----:|:-----|
| **计算量** | O(L²d)，L 是 prompt 长度，d 是模型维度 |
| **内存访问** | 模式规整，缓存友好 |
| **GPU 利用率** | 接近 100% |
| **延迟** | 与 prompt 长度正相关（越长越慢） |

## 5.3 Decode 阶段详解

Decode 阶段是**生成回复**的过程，每一步只处理 1 个新 token。

### 计算特征

- **内存密集型（Memory-bound）**：主要瓶颈是读取 KV Cache
- **低 GPU 计算利用率**：计算量小，但需要频繁访问显存
- **串行执行**：每步必须等待上一步完成

### 主要工作

1. **读取 KV Cache**：从显存加载之前计算好的 Key 和 Value
2. **计算新 token**：只对最新的 1 个 token 进行前向传播
3. **更新 KV Cache**：将新 token 的 Key 和 Value 追加到缓存
4. **采样**：从概率分布中选择下一个 token

### 在 nanovllm 中的体现

decode 阶段的调度逻辑同样在 `scheduler.schedule()` 中：

```python
def schedule(self) -> tuple[list[Sequence], bool]:
    # ... (prefill 阶段代码)
    
    # decode 阶段
    while self.running and num_seqs < self.max_num_seqs:
        seq = self.running.popleft()
        
        # 检查是否需要新的物理块
        while not self.block_manager.can_append(seq):
            if self.running:
                # 显存不足：抢占优先级最低的请求
                self.preempt(self.running.pop())
            else:
                # 没有其他可抢占的请求，抢占自己
                self.preempt(seq)
                break
        else:
            # 可以继续 decode
            self.block_manager.may_append(seq)
            scheduled_seqs.append(seq)
    
    # 将序列放回 running 队列（保持顺序）
    assert scheduled_seqs
    self.running.extendleft(reversed(scheduled_seqs))
    
    # 返回 (序列列表, is_prefill=False)
    return scheduled_seqs, False
```

**关键操作**：
- `block_manager.can_append(seq)`：检查是否还有空间追加新的 KV Cache
- `self.preempt(seq)`：**抢占机制**——当显存不足时，将优先级最低的请求移回 waiting 队列，释放其 KV Cache
- 返回 `is_prefill=False`：告诉 model_runner 这是 decode 阶段

### 抢占（Preemption）机制

抢占是 LLM 推理系统中的关键优化，类似于操作系统的**进程调度**：

```python
def preempt(self, seq: Sequence):
    # 状态转换：RUNNING → WAITING
    seq.status = SequenceStatus.WAITING
    
    # 释放物理块（KV Cache）
    self.block_manager.deallocate(seq)
    
    # 移回 waiting 队列（优先级最高，下次优先调度）
    self.waiting.appendleft(seq)
```

**类比**：就像操作系统的**内存换页**——当物理内存不足时，将不活跃的进程换出到磁盘，为新进程腾出空间。

### 性能特征

| 指标 | 特征 |
|:----:|:-----|
| **计算量** | O(d)，与 prompt 长度无关 |
| **内存访问** | 随机访问 KV Cache，缓存不友好 |
| **GPU 利用率** | 通常 < 30%（主要受限于内存带宽） |
| **延迟** | 每步 ~2-10ms，与 prompt 长度无关 |

## 5.4 两阶段性能特征对比

| 特征 | Prefill 阶段 | Decode 阶段 |
|:----:|:------------:|:-----------:|
| **处理粒度** | 一次性处理整个 prompt | 每步处理 1 个 token |
| **计算复杂度** | O(L²d) | O(d) |
| **计算模式** | 计算密集型 | 内存密集型 |
| **内存访问** | 模式规整，缓存友好 | 随机访问，缓存不友好 |
| **GPU 利用率** | 接近 100% | 通常 < 30% |
| **并行度** | 高（所有 token 并行） | 低（必须串行） |
| **延迟特征** | 与 prompt 长度正相关 | 每步固定延迟 |
| **主要瓶颈** | 计算能力 | 内存带宽 |
| **优化重点** | Flash Attention、算子融合 | KV Cache 压缩、内存优化 |

**关键洞察**：Prefill 和 Decode 的性能瓶颈完全不同，因此需要不同的优化策略。

## 5.5 scheduler.schedule() 的完整流程

`nanovllm/engine/scheduler.py` 中的 `schedule()` 方法是整个推理系统的"心脏"：

```python
def schedule(self) -> tuple[list[Sequence], bool]:
    # ========== 第1步：处理已在运行的请求（decode） ==========
    scheduled_seqs = []
    num_seqs = 0
    num_batched_tokens = 0
    
    while self.running and num_seqs < self.max_num_seqs:
        seq = self.running.popleft()
        
        # 检查显存是否足够
        while not self.block_manager.can_append(seq):
            if self.running:
                # 抢占优先级最低的请求
                self.preempt(self.running.pop())
            else:
                # 没有其他请求可抢占，抢占自己
                self.preempt(seq)
                break
        else:
            # 继续 decode
            self.block_manager.may_append(seq)
            scheduled_seqs.append(seq)
    
    # 如果有 decode 的请求，直接返回
    if scheduled_seqs:
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False  # is_prefill = False
    
    # ========== 第2步：处理新到达的请求（prefill） ==========
    while self.waiting and num_seqs < self.max_num_seqs:
        seq = self.waiting[0]
        
        # 检查资源限制
        if num_batched_tokens + len(seq) > self.max_num_batched_tokens or not self.block_manager.can_allocate(seq):
            break
        
        # 分配物理块
        self.block_manager.allocate(seq)
        
        # 更新统计
        num_batched_tokens += len(seq) - seq.num_cached_tokens
        num_seqs += 1
        
        # 状态转换
        seq.status = SequenceStatus.RUNNING
        
        # 移动队列
        self.waiting.popleft()
        self.running.append(seq)
        scheduled_seqs.append(seq)
    
    assert scheduled_seqs
    return scheduled_seqs, True  # is_prefill = True
```

**调度策略**：
1. **优先 decode**：先处理已在运行的请求，保证响应的及时性
2. **再 prefill**：处理新到达的请求，避免新请求被饿死
3. **抢占机制**：当资源不足时，优先保证正在 decode 的请求

## 5.6 model_runner 如何区分两阶段

`model_runner` 需要知道当前是 prefill 还是 decode，因为两者的计算路径完全不同。

### 区分方式

在 `nanovllm/engine/model_runner.py` 中，通过返回的 `is_prefill` 标志来区分：

```python
# 在 LLMEngine 的主循环中
scheduled_seqs, is_prefill = self.scheduler.schedule()

if is_prefill:
    # prefill 阶段：一次性处理多个 token
    model_outputs = self.model_runner.execute_model(
        seqs=scheduled_seqs,
        is_prefill=True,
        # ... prefill 特定的参数
    )
else:
    # decode 阶段：每步只处理 1 个 token
    model_outputs = self.model_runner.execute_model(
        seqs=scheduled_seqs,
        is_prefill=False,
        # ... decode 特定的参数
    )
```

### Attention 层的分支逻辑

在 `nanovllm/layers/attention.py` 中，`Attention.forward()` 方法根据 `is_prefill` 标志选择不同的计算路径：

```python
def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    context = get_context()
    k_cache, v_cache = self.k_cache, self.v_cache
    
    # 存储 KV Cache（prefill 和 decode 都需要）
    if k_cache.numel() and v_cache.numel():
        store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
    
    if context.is_prefill:
        # ========== Prefill 路径 ==========
        # 使用 flash_attn_varlen_func 处理变长序列
        o = flash_attn_varlen_func(
            q, k, v,
            max_seqlen_q=context.max_seqlen_q,
            cu_seqlens_q=context.cu_seqlens_q,
            max_seqlen_k=context.max_seqlen_k,
            cu_seqlens_k=context.cu_seqlens_k,
            softmax_scale=self.scale,
            causal=True,
            block_table=context.block_tables
        )
    else:
        # ========== Decode 路径 ==========
        # 使用 flash_attn_with_kvcache 只处理最新的 1 个 token
        o = flash_attn_with_kvcache(
            q.unsqueeze(1),  # 只处理 1 个 token
            k_cache,          # 从 KV Cache 读取历史
            v_cache,
            cache_seqlens=context.context_lens,
            block_table=context.block_tables,
            softmax_scale=self.scale,
            causal=True
        )
    
    return o
```

### 两个函数的区别

| 特征 | `flash_attn_varlen_func` | `flash_attn_with_kvcache` |
|:----:|:------------------------:|:-------------------------:|
| **使用场景** | Prefill 阶段 | Decode 阶段 |
| **输入长度** | 可以是任意长度（通常 > 1） | 固定为 1 |
| **K/V 来源** | 直接输入参数 | 从 KV Cache 读取 |
| **计算模式** | 完整的注意力计算 | 只计算新 token 的注意力 |
| **性能优化** | 专注于批量计算效率 | 专注于内存访问效率 |

## 5.7 Hands-on Demo：观察 Prefill 和 Decode 的时间差异

创建以下脚本 `demo_prefill_decode.py`，观察两个阶段的性能差异：

```python
import time
from nanovllm import LLM, SamplingParams

# 初始化模型
llm = LLM("Qwen/Qwen3-0.6B", enforce_eager=True)

# 测试不同长度的 prompt
prompts = [
    "你好",                          # 短 prompt (2 tokens)
    "请详细解释 Transformer 架构的核心原理，包括自注意力机制、位置编码、多头注意力等关键组件。",  # 中等 prompt (~50 tokens)
    "请用中文写一篇 500 字的文章，主题是'人工智能在医疗领域的应用'，要求包含至少三个具体的应用场景，并分析每个场景的优势和挑战。" * 5,  # 长 prompt (~300 tokens)
]

print("=" * 70)
print("Prefill vs Decode 时间对比测试")
print("=" * 70)

for i, prompt in enumerate(prompts):
    print(f"\n{'─' * 70}")
    print(f"测试 {i+1}: prompt 长度 ≈ {len(llm.tokenizer.encode(prompt))} tokens")
    print(f"Prompt: {prompt[:80]}{'...' if len(prompt) > 80 else ''}")
    print(f"{'─' * 70}")
    
    # 测试 prefill 时间（只生成 1 个 token）
    start = time.time()
    params = SamplingParams(temperature=0.6, max_tokens=1)
    output = llm.generate([prompt], params)
    prefill_time = time.time() - start
    print(f"Prefill 时间（生成 1 个 token）: {prefill_time*1000:.2f} ms")
    
    # 测试 decode 时间（生成 50 个 token）
    start = time.time()
    params = SamplingParams(temperature=0.6, max_tokens=50)
    output = llm.generate([prompt], params)
    decode_time = time.time() - start
    avg_decode_time = decode_time / 50
    print(f"Decode 时间（生成 50 个 token）: {decode_time*1000:.2f} ms")
    print(f"平均每步 Decode 时间: {avg_decode_time*1000:.2f} ms")
    
    # 计算比例
    ratio = prefill_time / avg_decode_time
    print(f"Prefill 时间 ≈ {ratio:.1f} 步 Decode 时间")

# 测试批量 prefill 的优势
print(f"\n\n{'=' * 70}")
print("批量 Prefill 性能测试")
print(f"{'=' * 70}")

batch_prompts = ["你好"] * 8  # 8 个相同的短 prompt
print(f"批量大小: {len(batch_prompts)}")

# 单个 prefill
start = time.time()
params = SamplingParams(temperature=0.6, max_tokens=1)
output = llm.generate([batch_prompts[0]], params)
single_time = time.time() - start
print(f"单个 Prefill 时间: {single_time*1000:.2f} ms")

# 批量 prefill
start = time.time()
output = llm.generate(batch_prompts, params)
batch_time = time.time() - start
print(f"批量 Prefill 时间: {batch_time*1000:.2f} ms")
print(f"加速比: {single_time * len(batch_prompts) / batch_time:.2f}x")
```

### 预期观察

- **短 prompt**：Prefill 时间很短，Decode 时间占主导
- **长 prompt**：Prefill 时间显著增加，可能相当于数十步 Decode
- **批量 prefill**：相比单个 prefill，批量处理有显著加速（2-5x）

### 进阶实验：可视化时间分布

```python
import matplotlib.pyplot as plt
import numpy as np

# 收集数据
prompt_lengths = []
prefill_times = []
decode_times = []

for length in [10, 50, 100, 200, 500]:
    prompt = "测试" * length
    token_count = len(llm.tokenizer.encode(prompt))
    
    # 测量 prefill
    start = time.time()
    output = llm.generate([prompt], SamplingParams(max_tokens=1))
    prefill_time = time.time() - start
    
    # 测量 decode
    start = time.time()
    output = llm.generate([prompt], SamplingParams(max_tokens=50))
    decode_time = time.time() - start
    
    prompt_lengths.append(token_count)
    prefill_times.append(prefill_time * 1000)
    decode_times.append(decode_time * 1000)

# 绘图
plt.figure(figsize=(10, 6))
plt.plot(prompt_lengths, prefill_times, 'o-', label='Prefill (1 token)')
plt.plot(prompt_lengths, decode_times, 's-', label='Decode (50 tokens)')
plt.xlabel('Prompt Token 数量')
plt.ylabel('时间 (ms)')
plt.title('Prefill vs Decode 时间对比')
plt.legend()
plt.grid(True)
plt.savefig('prefill_decode_comparison.png')
print("图表已保存到 prefill_decode_comparison.png")
```

## 5.8 深入学习资源

| 主题 | 资源 | 说明 |
|:----:|:----:|:----:|
| **Prefill/Decode 区分** | [Orca: Distributed Serving for LLMs](https://arxiv.org/abs/2303.13280) | 系统性分析两阶段差异的经典论文 |
| **Chunked Prefill** | [Sarathi: Efficient LLM Inference](https://arxiv.org/abs/2308.16369) | 将 prefill 分块，平衡两阶段负载 |
| **Flash Attention** | [FlashAttention: Fast and Memory-Efficient Exact Attention](https://arxiv.org/abs/2205.14135) | Prefill 阶段的核心优化 |
| **KV Cache 优化** | [KV Cache Compression Survey](https://arxiv.org/abs/2404.09949) | Decode 阶段的内存优化综述 |
| **调度策略** | [vLLM: Easy, Fast, and Cheap LLM Serving](https://arxiv.org/abs/2309.06180) | PagedAttention 和抢占机制 |

### 推荐阅读顺序

1. **Orca 论文**：理解两阶段的基本概念和性能特征
2. **Flash Attention**：深入理解 prefill 阶段的优化
3. **Sarathi 论文**：学习 chunked prefill 技术
4. **vLLM 论文**：理解 PagedAttention 和抢占机制

## 5.9 本章小结

本章我们深入理解了 LLM 推理的两个核心阶段：

```
推理流程：
用户输入 prompt
    ↓
【Prefill 阶段】
  - 并行处理所有 prompt token
  - 计算密集型，GPU 满载
  - 填充 KV Cache
  - 生成第一个输出 token
    ↓
【Decode 阶段】
  - 每步只处理 1 个 token
  - 内存密集型，读取 KV Cache
  - 串行执行，逐步生成
  - 遇到 EOS 或达到 max_tokens 停止
    ↓
返回完整回复
```

**核心要点**：
- **Prefill**：一次性、并行、计算密集、高 GPU 利用率
- **Decode**：逐步、串行、内存密集、低 GPU 利用率
- **调度策略**：优先 decode，再 prefill，必要时抢占
- **计算路径**：Prefill 用 `flash_attn_varlen_func`，Decode 用 `flash_attn_with_kvcache`
- **性能优化**：两阶段瓶颈不同，需要不同的优化策略

**关键洞察**：理解 Prefill 和 Decode 的区别，是掌握 LLM 推理优化的第一步。后续章节的 PagedAttention、Continuous Batching 等技术，都是基于这个基础设计的。

下一章，我们将学习 **PagedAttention**，理解如何通过虚拟内存管理技术解决 KV Cache 的显存碎片问题。

---

[⬅️ 上一章：KV Cache核心优化](./04-kv-cache.md) | [📖 目录](../README.md) | [➡️ 下一章：PagedAttention](./06-paged-attention.md)
