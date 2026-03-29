# 第4章 KV Cache：用空间换时间的核心优化

> **学习目标**：理解 KV Cache 如何将自回归推理的计算复杂度从 O(n²) 降低到 O(n)，以及 nanovllm 中 KV Cache 的分配、读写和 GQA 优化。

---

## 4.1 为什么自回归推理存在大量重复计算？

上一章我们学到，LLM 通过自回归方式逐 token 生成文本。但这里隐藏着一个巨大的性能问题——**重复计算**。

### Java 类比：每次请求都重新初始化 Spring Context

想象你的 Java Web 应用在处理每个 HTTP 请求时都重新初始化整个 Spring Context：

```java
// ❌ 没有 KV Cache 的做法
for (int i = 0; i < tokenCount; i++) {
    ApplicationContext ctx = new AnnotationConfigApplicationContext(AppConfig.class);
    // 每次都从头初始化，前面的工作全部浪费！
    Token next = generateNextToken(ctx, allPreviousTokens);
}

// ✅ 有 KV Cache 的做法
ApplicationContext ctx = new AnnotationConfigApplicationContext(AppConfig.class);
Cache cache = new ConcurrentHashMap<>();
for (int i = 0; i < tokenCount; i++) {
    // 复用之前的计算结果
    Token next = generateNextToken(ctx, cache, newToken);
    cache.put(i, next.getKeyValue());  // 缓存中间结果
}
```

在 LLM 推理中，这个"中间结果"就是 Attention 计算中的 **Key** 和 **Value** 向量。

### Attention 中 Q、K、V 的角色回顾

在 Transformer 的自注意力机制中，每个 token 经过线性变换生成三个向量：

```
输入 token embedding x
    ↓
Q = x × W_Q    (Query：我在找什么？)
K = x × W_K    (Key：我能提供什么？)
V = x × W_V    (Value：我的实际内容是什么)

Attention(Q, K, V) = softmax(Q × K^T / √d_k) × V
```

**关键洞察**：对于已经生成的 token，它们的 K 和 V **永远不会改变**。生成第 100 个 token 时，第 1 个 token 的 K 和 V 与生成第 2 个 token 时计算的完全相同。这就是缓存的基础！

## 4.2 KV Cache 原理

### 没有 KV Cache 的情况

生成第 n 个 token 时，需要对**所有** n 个 token 重新计算 K 和 V：

```
生成 token_1: 计算 Q₁,K₁,V₁                           → 1 次计算
生成 token_2: 计算 Q₁,K₁,V₁, Q₂,K₂,V₂                → 2 次计算
生成 token_3: 计算 Q₁,K₁,V₁, Q₂,K₂,V₂, Q₃,K₃,V₃    → 3 次计算
...
生成 token_n: 计算所有 n 个 token 的 Q,K,V              → n 次计算

总计算量 = 1 + 2 + 3 + ... + n = n(n+1)/2 = O(n²)
```

### 有 KV Cache 的情况

缓存历史 token 的 K 和 V，每步只计算**新 token** 的 Q、K、V：

```
生成 token_1: 计算 Q₁,K₁,V₁ → 缓存 K₁,V₁             → 1 次计算
生成 token_2: 计算 Q₂,K₂,V₂ → 缓存 K₂,V₂ + 读取 K₁,V₁ → 1 次计算
生成 token_3: 计算 Q₃,K₃,V₃ → 缓存 K₃,V₃ + 读取 K₁₂,V₁₂ → 1 次计算
...
生成 token_n: 计算 Qₙ,Kₙ,Vₙ → 缓存 + 读取历史          → 1 次计算

总计算量 = n × 1 = O(n)
```

### 计算量对比

| 序列长度 | 无 KV Cache (O(n²)) | 有 KV Cache (O(n)) | 加速比 |
|:--------:|:-------------------:|:------------------:|:------:|
| 10 | 55 | 10 | **5.5×** |
| 100 | 5,050 | 100 | **50×** |
| 1,000 | 500,500 | 1,000 | **500×** |
| 4,096 | 8,390,656 | 4,096 | **2,048×** |

序列越长，KV Cache 的加速效果越显著。对于 4096 长度的序列，加速超过 **2000 倍**！

### KV Cache 增长过程（ASCII 图）

```
Step 1: Prompt "你好" (2 tokens)
┌─────────────────────────────────────────┐
│ KV Cache (Layer 0)                      │
│ ┌─────┐ ┌─────┐                        │
│ │ K₁  │ │ K₂  │  ← Prefill 一次性填充   │
│ │ V₁  │ │ V₂  │                        │
│ └─────┘ └─────┘                        │
└─────────────────────────────────────────┘

Step 2: 生成 token_3
┌─────────────────────────────────────────┐
│ KV Cache (Layer 0)                      │
│ ┌─────┐ ┌─────┐ ┌─────┐               │
│ │ K₁  │ │ K₂  │ │ K₃  │ ← 新增        │
│ │ V₁  │ │ V₂  │ │ V₃  │               │
│ └─────┘ └─────┘ └─────┘               │
└─────────────────────────────────────────┘

Step 3: 生成 token_4
┌─────────────────────────────────────────┐
│ KV Cache (Layer 0)                      │
│ ┌─────┐ ┌─────┐ ┌─────┐ ┌─────┐      │
│ │ K₁  │ │ K₂  │ │ K₃  │ │ K₄  │ ← 新增│
│ │ V₁  │ │ V₂  │ │ V₃  │ │ V₄  │      │
│ └─────┘ └─────┘ └─────┘ └─────┘      │
└─────────────────────────────────────────┘

注意：每一层 Transformer 都有独立的 KV Cache！
Qwen3-0.6B 有 28 层，所以有 28 份这样的缓存。
```

## 4.3 nanovllm 中的 KV Cache 实现

### KV Cache 的内存分配

在 `nanovllm/engine/model_runner.py` 中，KV Cache 以一个大张量的形式预分配：

```python
# model_runner.py - allocate_kv_cache 方法
kv_cache_dtype = config.hf_config.torch_dtype
num_kv_heads = config.hf_config.num_key_value_heads // world_size
head_dim = getattr(config.hf_config, "head_dim",
                   config.hf_config.hidden_size // config.hf_config.num_attention_heads)

# 计算每个 block 占用的字节数
block_bytes = (2 * config.hf_config.num_hidden_layers * block_size
               * num_kv_heads * head_dim
               * config.hf_config.torch_dtype.itemsize)

# 根据剩余 GPU 显存计算可分配的 block 数量
num_blocks = available_memory // block_bytes

# 一次性分配所有 KV Cache
self.kv_cache = torch.zeros(
    2,                                    # 0=K, 1=V
    config.hf_config.num_hidden_layers,   # 28 层
    num_blocks,                           # 物理块数量
    block_size,                           # 每块 token 数（默认 256）
    num_kv_heads,                         # KV head 数量
    head_dim,                             # 每个 head 的维度
    dtype=kv_cache_dtype,
    device="cuda"
)
```

**张量形状解读**（以 Qwen3-0.6B 为例）：

| 维度 | 含义 | Qwen3-0.6B 值 | Java 类比 |
|:----:|:----:|:-------------:|:---------:|
| `2` | K 和 V 两个缓存 | 2 | `Map<String, Cache>` 的两个 key |
| `num_hidden_layers` | Transformer 层数 | 28 | 28 个独立的缓存实例 |
| `num_blocks` | 物理块数量 | 由显存决定 | 内存池中的页数 |
| `block_size` | 每块包含的 token 数 | 256 | 每页的大小 |
| `num_kv_heads` | KV head 数量 | 2 | 缓存的分区数 |
| `head_dim` | 每个 head 的维度 | 64 | 每条缓存记录的大小 |

### KV Cache 的写入

在 `nanovllm/layers/attention.py` 中，每次前向传播时将新 token 的 K、V 写入缓存：

```python
# attention.py - Attention.forward 方法
def forward(self, q, k, v):
    context = get_context()
    k_cache, v_cache = self.k_cache, self.v_cache

    # 将当前 token 的 K、V 写入 KV Cache 的指定位置
    if k_cache.numel() and v_cache.numel():
        store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
    ...
```

`slot_mapping` 告诉系统每个 token 应该写入 KV Cache 的哪个位置。这个映射由 BlockManager 管理（下一章详解）。

`store_kvcache` 底层调用 vLLM 的 C++ 扩展：

```python
def store_kvcache(k, v, k_cache, v_cache, slot_mapping):
    torch.ops._C_cache_ops.reshape_and_cache_flash(
        k, v, k_cache, v_cache, slot_mapping, "auto"
    )
```

### KV Cache 的读取

读取方式取决于当前是 Prefill 还是 Decode 阶段：

```python
# attention.py - Attention.forward 方法（续）
if context.is_prefill:
    # Prefill 阶段：使用 flash_attn_varlen_func
    # 处理变长序列，一次性计算整个 prompt 的注意力
    o = flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q=context.cu_seqlens_q,
        cu_seqlens_k=context.cu_seqlens_k,
        max_seqlen_q=context.max_seqlen_q,
        max_seqlen_k=context.max_seqlen_k,
        softmax_scale=self.scale,
        causal=True,
        block_table=context.block_tables,  # 分页表
    )
else:
    # Decode 阶段：使用 flash_attn_with_kvcache
    # 从 KV Cache 中读取历史 K、V，与当前 Q 计算注意力
    o = flash_attn_with_kvcache(
        q.unsqueeze(1),           # 当前 token 的 Q [batch, 1, heads, dim]
        k_cache,                   # 缓存的所有历史 K
        v_cache,                   # 缓存的所有历史 V
        cache_seqlens=context.context_lens,  # 每个序列的实际长度
        block_table=context.block_tables,     # 分页表
        softmax_scale=self.scale,
        causal=True,
    )
```

**两个 FlashAttention 函数的区别**：

| 函数 | 阶段 | 输入 Q 长度 | KV 来源 | 特点 |
|:----:|:----:|:----------:|:-------:|:----:|
| `flash_attn_varlen_func` | Prefill | 整个 prompt | 当前计算的 K、V（或 KV Cache） | 支持变长序列批处理 |
| `flash_attn_with_kvcache` | Decode | 1 个 token | KV Cache | 专门优化单 token 查询 |

## 4.4 GQA（Grouped Query Attention）

### 标准 MHA 的显存问题

在标准的 Multi-Head Attention (MHA) 中，Q、K、V 的 head 数量相同。如果有 16 个 attention heads，就需要 16 份 K Cache 和 16 份 V Cache。

### GQA 的解决方案

Grouped Query Attention 让**多个 Q heads 共享一组 K、V heads**：

```
标准 MHA（Multi-Head Attention）：
Q heads:  Q₁  Q₂  Q₃  Q₄  Q₅  Q₆  Q₇  Q₈  Q₉  Q₁₀ Q₁₁ Q₁₂ Q₁₃ Q₁₄ Q₁₅ Q₁₆
KV heads: K₁  K₂  K₃  K₄  K₅  K₆  K₇  K₈  K₉  K₁₀ K₁₁ K₁₂ K₁₃ K₁₄ K₁₅ K₁₆
          V₁  V₂  V₃  V₄  V₅  V₆  V₇  V₈  V₉  V₁₀ V₁₁ V₁₂ V₁₃ V₁₄ V₁₅ V₁₆
→ 16 组 KV Cache

Qwen3-0.6B 的 GQA（8:1 分组）：
Q heads:  Q₁  Q₂  Q₃  Q₄  Q₅  Q₆  Q₇  Q₈ │ Q₉  Q₁₀ Q₁₁ Q₁₂ Q₁₃ Q₁₄ Q₁₅ Q₁₆
KV heads: ←──── K₁, V₁ 共享 ────────────→ │ ←──── K₂, V₂ 共享 ────────────→
→ 只需 2 组 KV Cache，节省 8 倍显存！
```

### 在代码中的体现

```python
# nanovllm/models/qwen3.py - Qwen3Attention
class Qwen3Attention(nn.Module):
    def __init__(self, ...):
        self.num_heads = num_heads          # 16 个 Q heads
        self.num_kv_heads = num_kv_heads    # 2 个 KV heads
        self.q_size = num_heads * head_dim          # 16 × 64 = 1024
        self.kv_size = num_kv_heads * head_dim      # 2 × 64 = 128

        # Q 的投影矩阵比 KV 大 8 倍
        self.qkv_proj = ColumnParallelLinear(
            hidden_size,
            self.q_size + 2 * self.kv_size,  # 1024 + 2×128 = 1280
            ...
        )
```

### GQA 的效果对比

| 指标 | MHA (16 KV heads) | GQA (2 KV heads) | 节省 |
|:----:|:-----------------:|:-----------------:|:----:|
| KV Cache 显存 | 16 × 64 × seq_len | 2 × 64 × seq_len | **8×** |
| KV 投影参数量 | 2 × 16 × 64 × hidden | 2 × 2 × 64 × hidden | **8×** |
| 注意力质量 | 基准 | 几乎无损 | — |

## 4.5 KV Cache 显存占用计算

### 通用公式

```
单个请求的 KV Cache 显存 = 2 × num_layers × seq_len × num_kv_heads × head_dim × dtype_size

其中：
  2           = K 和 V 两份缓存
  num_layers  = Transformer 层数
  seq_len     = 序列长度（prompt + 已生成 token）
  num_kv_heads = KV head 数量（GQA 后）
  head_dim    = 每个 head 的维度
  dtype_size  = 数据类型字节数（float16 = 2 bytes）
```

### Qwen3-0.6B 具体计算

Qwen3-0.6B 配置：`num_layers=28, num_kv_heads=2, head_dim=64, dtype=float16`

```
每个 token 的 KV Cache = 2 × 28 × 1 × 2 × 64 × 2 = 14,336 bytes ≈ 14 KB
```

| 序列长度 | 单请求 KV Cache | 100 并发请求 |
|:--------:|:--------------:|:------------:|
| 256 | 3.5 MB | 350 MB |
| 1,024 | 14 MB | 1.4 GB |
| 4,096 | 56 MB | 5.6 GB |
| 16,384 | 224 MB | 22.4 GB |

可以看到，当并发请求增多、序列变长时，KV Cache 会迅速占满 GPU 显存。这就是为什么需要 PagedAttention（第6章）来高效管理显存。

## 4.6 Hands-on Demo：计算 KV Cache 显存占用

创建以下脚本 `demo_kv_cache_memory.py`：

```python
"""KV Cache 显存占用计算器"""

def calc_kv_cache_bytes(num_layers, seq_len, num_kv_heads, head_dim, dtype_bytes=2):
    """计算单个请求的 KV Cache 显存占用（字节）"""
    return 2 * num_layers * seq_len * num_kv_heads * head_dim * dtype_bytes

# Qwen3-0.6B 配置
CONFIG = {
    "model": "Qwen3-0.6B",
    "num_layers": 28,
    "num_kv_heads": 2,      # GQA: 只有 2 个 KV heads
    "num_q_heads": 16,       # 16 个 Q heads
    "head_dim": 64,
    "dtype": "float16",
    "dtype_bytes": 2,
}

print(f"模型: {CONFIG['model']}")
print(f"层数: {CONFIG['num_layers']}, KV Heads: {CONFIG['num_kv_heads']}, "
      f"Q Heads: {CONFIG['num_q_heads']}, Head Dim: {CONFIG['head_dim']}")
print(f"GQA 分组比: {CONFIG['num_q_heads'] // CONFIG['num_kv_heads']}:1")
print()

# 每个 token 的 KV Cache
per_token = calc_kv_cache_bytes(
    CONFIG["num_layers"], 1, CONFIG["num_kv_heads"],
    CONFIG["head_dim"], CONFIG["dtype_bytes"]
)
print(f"每个 token 的 KV Cache: {per_token:,} bytes ({per_token/1024:.1f} KB)")
print()

# 不同序列长度
print(f"{'序列长度':>8} | {'单请求':>10} | {'10并发':>10} | {'100并发':>10}")
print("-" * 50)
for seq_len in [256, 512, 1024, 2048, 4096, 8192]:
    single = calc_kv_cache_bytes(
        CONFIG["num_layers"], seq_len, CONFIG["num_kv_heads"],
        CONFIG["head_dim"], CONFIG["dtype_bytes"]
    )
    print(f"{seq_len:>8} | {single/1024/1024:>8.1f} MB | "
          f"{single*10/1024/1024:>8.1f} MB | "
          f"{single*100/1024/1024/1024:>8.2f} GB")

# 对比 MHA vs GQA
print(f"\n--- MHA vs GQA 对比 (seq_len=4096) ---")
mha = calc_kv_cache_bytes(28, 4096, 16, 64, 2)  # 16 KV heads
gqa = calc_kv_cache_bytes(28, 4096, 2, 64, 2)   # 2 KV heads
print(f"MHA (16 KV heads): {mha/1024/1024:.1f} MB")
print(f"GQA ( 2 KV heads): {gqa/1024/1024:.1f} MB")
print(f"GQA 节省: {(1 - gqa/mha)*100:.0f}%")
```

### 预期输出

```
模型: Qwen3-0.6B
层数: 28, KV Heads: 2, Q Heads: 16, Head Dim: 64
GQA 分组比: 8:1

每个 token 的 KV Cache: 14,336 bytes (14.0 KB)

  序列长度 |       单请求 |       10并发 |      100并发
--------------------------------------------------
     256 |      3.5 MB |     35.0 MB |     0.34 GB
     512 |      7.0 MB |     70.0 MB |     0.68 GB
    1024 |     14.0 MB |    140.0 MB |     1.37 GB
    2048 |     28.0 MB |    280.0 MB |     2.73 GB
    4096 |     56.0 MB |    560.0 MB |     5.47 GB
    8192 |    112.0 MB |   1120.0 MB |    10.94 GB

--- MHA vs GQA 对比 (seq_len=4096) ---
MHA (16 KV heads): 448.0 MB
GQA ( 2 KV heads): 56.0 MB
GQA 节省: 88%
```

## 4.7 深入学习资源

| 主题 | 资源 | 说明 |
|:----:|:----:|:----:|
| Multi-Query Attention | [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) | MQA 的开创性论文，所有 Q heads 共享 1 组 KV |
| Grouped Query Attention | [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245) | 在 MHA 和 MQA 之间取得平衡 |
| FlashAttention | [FlashAttention: Fast and Memory-Efficient Exact Attention](https://arxiv.org/abs/2205.14135) | 通过 IO 感知的 tiling 优化注意力计算 |
| KV Cache 优化综述 | [A Survey on Efficient Inference for LLMs](https://arxiv.org/abs/2404.14294) | 全面的 LLM 推理优化综述 |

## 4.8 本章小结

KV Cache 是 LLM 推理中**最重要的优化**，没有之一。核心要点：

- **原理**：缓存历史 token 的 K 和 V 向量，避免重复计算，将复杂度从 O(n²) 降到 O(n)
- **实现**：nanovllm 预分配一个大张量 `[2, layers, blocks, block_size, kv_heads, head_dim]`，通过 `slot_mapping` 定位写入位置
- **GQA 优化**：Qwen3-0.6B 用 2 个 KV heads 服务 16 个 Q heads，KV Cache 显存节省 88%
- **显存挑战**：KV Cache 随序列长度线性增长，高并发时成为显存瓶颈

KV Cache 解决了"重复计算"的问题，但引入了新问题——**显存管理**。下一章我们将学习 Prefill 和 Decode 两个阶段的区别，第6章则深入 PagedAttention 如何像操作系统一样高效管理 KV Cache 显存。

---

[⬅️ 上一章：Tokenizer 与采样策略](./03-tokenizer-and-sampling.md) | [📖 目录](../README.md) | [➡️ 下一章：Prefill 与 Decode](./05-prefill-and-decode.md)
