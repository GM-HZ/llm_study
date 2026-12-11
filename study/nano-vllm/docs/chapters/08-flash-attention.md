# 第8章 FlashAttention 与 Triton Kernel：GPU 计算的极致优化

在之前的章节中，我们学习了 Transformer 的基本原理、Prefill 与 Decode 的区别，以及如何通过 PagedAttention 管理显存。但还有一个关键问题：**如何让 Attention 计算本身更快？**

标准 Attention 实现存在严重的内存瓶颈，而 FlashAttention 通过巧妙的**分块计算**和**内存层次优化**，将 Attention 的速度提升了数倍。本章将深入理解 FlashAttention 的核心思想，以及如何使用 Triton 编写高性能 GPU Kernel。

## 8.1 学习主题

### 标准 Attention 的内存瓶颈

回顾标准 Attention 的计算过程：

```
1. 计算 QK^T（注意力分数矩阵）
2. 应用 Softmax
3. 与 V 矩阵相乘得到输出
```

**问题**：QK^T 矩阵的大小是 `seq_len × seq_len`，对于长序列（如 8K tokens），这个矩阵需要 8K × 8K = 64M 个元素！

更糟糕的是，标准实现需要**反复读写 HBM**：

```
Q (HBM) → SRAM
K (HBM) → SRAM
计算 QK^T → 写回 HBM
QK^T (HBM) → SRAM
计算 Softmax → 写回 HBM
Softmax (HBM) → SRAM
V (HBM) → SRAM
计算输出 → 写回 HBM
```

HBM 的带宽虽然高（~2TB/s），但相比 SRAM（~19TB/s）仍然慢了近 10 倍。反复读写 HBM 成为性能瓶颈。

### FlashAttention 的核心思想

FlashAttention 的核心是两个技巧：

1. **Tiling（分块计算）**：将大矩阵分成小块，每次只处理一个块
2. **在 SRAM 中完成计算**：避免中间结果写回 HBM

**计算流程**：

```
for each block in QK^T:
    1. 从 HBM 加载 Q_block 和 K_block 到 SRAM
    2. 在 SRAM 中计算 QK^T_block
    3. 在 SRAM 中计算 Softmax
    4. 从 HBM 加载 V_block 到 SRAM
    5. 在 SRAM 中计算输出
    6. 累积输出结果
```

### Java 类比

想象一个数据库查询场景：

**标准 Attention**（类似全表扫描）：
```java
// 把整个表加载到内存，然后查询
List<Record> allRecords = database.loadAll();  // 100万条记录
List<Record> result = allRecords.stream()
    .filter(r -> r.age > 30)
    .collect(Collectors.toList());
```

**FlashAttention**（类似分页查询）：
```java
// 每次只加载一页（1000条）到内存
int pageSize = 1000;
int totalPages = 1000;
List<Record> result = new ArrayList<>();

for (int page = 0; page < totalPages; page++) {
    List<Record> pageRecords = database.loadPage(page, pageSize);  // 只加载1000条
    result.addAll(pageRecords.stream()
        .filter(r -> r.age > 30)
        .collect(Collectors.toList()));
}
```

## 8.2 GPU 内存层次

理解 FlashAttention，首先要理解 GPU 的内存层次结构。

### 内存层次图

```
┌─────────────────────────────────────────────────────────────┐
│                         GPU Chip                            │
│  ┌──────────────────────────────────────────────────────┐  │
│  │              SM (Streaming Multiprocessor)            │  │
│  │  ┌────────────────────────────────────────────────┐  │  │
│  │  │  Registers (per thread)                        │  │  │
│  │  │  Size: ~256 bytes per thread                   │  │  │
│  │  │  Speed: ~200 TB/s                               │  │  │
│  │  └────────────────────────────────────────────────┘  │  │
│  │  ┌────────────────────────────────────────────────┐  │  │
│  │  │  Shared Memory / SRAM (per SM)                 │  │  │
│  │  │  Size: ~20-200 KB per SM                       │  │  │
│  │  │  Speed: ~19 TB/s                               │  │  │
│  │  │  FlashAttention 的核心！                       │  │  │
│  │  └────────────────────────────────────────────────┘  │  │
│  │  ┌────────────────────────────────────────────────┐  │  │
│  │  │  L1 Cache (per SM)                             │  │  │
│  │  │  Size: ~128 KB per SM                          │  │  │
│  │  │  Speed: ~10 TB/s                               │  │  │
│  │  └────────────────────────────────────────────────┘  │  │
│  └──────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  L2 Cache (shared by all SMs)                       │  │
│  │  Size: ~40-80 MB                                    │  │
│  │  Speed: ~2-3 TB/s                                   │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
┌─────────────────────────────────────────────────────────────┐
│                    HBM (High Bandwidth Memory)              │
│  Size: 80 GB (A100)                                         │
│  Speed: ~2 TB/s                                             │
│  大但慢，反复读写是性能瓶颈                                  │
└─────────────────────────────────────────────────────────────┘
```

### 关键对比

| 内存类型 | 大小 | 带宽 | 访问延迟 | 用途 |
|:--------:|:----:|:----:|:--------:|:----:|
| HBM | 80 GB | ~2 TB/s | ~500 ns | 存储模型权重、KV Cache |
| SRAM | ~20 MB/SM | ~19 TB/s | ~30 ns | FlashAttention 计算 |
| L1 Cache | ~128 KB/SM | ~10 TB/s | ~20 ns | 数据缓存 |
| Registers | ~256 B/thread | ~200 TB/s | ~1 cycle | 线程私有变量 |

**FlashAttention 的关键**：最大化 SRAM 利用，最小化 HBM 访问。

## 8.3 FlashAttention 在 nanovllm 中的使用

在 `nanovllm/layers/attention.py` 中，我们使用了 FlashAttention 的两个核心函数：

### Prefill 阶段：`flash_attn_varlen_func`

```python
if context.is_prefill:
    o = flash_attn_varlen_func(q, k, v,
                               max_seqlen_q=context.max_seqlen_q, 
                               cu_seqlens_q=context.cu_seqlens_q,
                               max_seqlen_k=context.max_seqlen_k, 
                               cu_seqlens_k=context.cu_seqlens_k,
                               softmax_scale=self.scale, 
                               causal=True, 
                               block_table=context.block_tables)
```

**参数解释**：

| 参数 | 含义 | Java 类比 |
|:----:|:----:|:---------:|
| `q, k, v` | Query、Key、Value 张量 | `Tensor q, k, v` |
| `max_seqlen_q` | Query 序列的最大长度 | `int maxQueryLen` |
| `cu_seqlens_q` | Query 的累积序列长度数组 | `int[] cumulativeQueryLens` |
| `max_seqlen_k` | Key 序列的最大长度 | `int maxKeyLen` |
| `cu_seqlens_k` | Key 的累积序列长度数组 | `int[] cumulativeKeyLens` |
| `softmax_scale` | Softmax 的缩放因子 | `float scale` |
| `causal=True` | 启用因果掩码（只能看过去） | `boolean causal = true` |
| `block_table` | PagedAttention 的分页表 | `int[][] blockTable` |

**支持变长序列的批处理**：

```
示例：批处理 3 个不同长度的序列

序列1: [1, 2, 3]           (长度 3)
序列2: [4, 5, 6, 7, 8]    (长度 5)
序列3: [9, 10]             (长度 2)

cu_seqlens_q = [0, 3, 8, 10]  # 累积长度

解释：
  序列1: tokens[0:3]   = [1, 2, 3]
  序列2: tokens[3:8]   = [4, 5, 6, 7, 8]
  序列3: tokens[8:10]  = [9, 10]
```

### Decode 阶段：`flash_attn_with_kvcache`

```python
else:  # decode
    o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                cache_seqlens=context.context_lens, 
                                block_table=context.block_tables, 
                                softmax_scale=self.scale, 
                                causal=True)
```

**专门优化单 token 查询 + KV Cache 的场景**：

| 参数 | 含义 |
|:----:|:----:|
| `q.unsqueeze(1)` | 单个 token 的 Query（形状 `[batch, 1, heads, dim]`） |
| `k_cache, v_cache` | KV Cache（存储在 HBM） |
| `cache_seqlens` | 每个序列的实际长度 |
| `block_table` | PagedAttention 的分页表 |

**与 Prefill 的区别**：
- Prefill：处理整个 prompt 序列（可能数千个 token）
- Decode：每次只处理 1 个新生成的 token

## 8.4 store_kvcache 函数

在计算完 Attention 后，需要将新的 K、V 存入 KV Cache。`nanovllm` 使用 Triton 编写了一个高效的 kernel：

```python
@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)

def store_kvcache(key: torch.Tensor, value: torch.Tensor, 
                  k_cache: torch.Tensor, v_cache: torch.Tensor, 
                  slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), 
                               k_cache, v_cache, slot_mapping, D)
```

**关键点**：

1. **`slot_mapping`**：逻辑位置 → 物理位置的映射
   - 逻辑位置：序列中的 token 索引（0, 1, 2, ...）
   - 物理位置：KV Cache 中的实际 slot（可能分散）

2. **并行写入**：每个 token 对应一个 GPU 线程，并行写入 KV Cache

3. **内存布局检查**：确保张量是连续的，避免性能下降

**Java 伪代码**：

```java
public void storeKVCache(
    Tensor key, Tensor value,
    Tensor kCache, Tensor vCache,
    int[] slotMapping) {
    
    int N = key.shape[0];  // token 数量
    int D = key.shape[1] * key.shape[2];  // 头数 × 头维度
    
    // 并行处理每个 token
    for (int idx = 0; idx < N; idx++) {
        int slot = slotMapping[idx];
        if (slot == -1) continue;  // 无效 slot
        
        // 计算偏移量
        int keyOffset = idx * key.stride(0);
        int valueOffset = idx * value.stride(0);
        int cacheOffset = slot * D;
        
        // 写入 KV Cache
        kCache.copyFrom(key, keyOffset, cacheOffset, D);
        vCache.copyFrom(value, valueOffset, cacheOffset, D);
    }
}
```

## 8.5 Triton Kernel 简介

### 什么是 Triton？

Triton 是 OpenAI 开发的一个**用 Python 编写 GPU kernel 的框架**。它的核心优势：

| 特性 | Triton | CUDA C++ |
|:----:|:------:|:--------:|
| 编写语言 | Python | C++ |
| 学习曲线 | 低 | 高 |
| 开发效率 | 高 | 低 |
| 性能 | 接近手写 CUDA | 最高 |
| 调试难度 | 低 | 高 |

**为什么用 Triton？**

```python
# Triton：简洁的 Python 代码
@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)
```

```cpp
// CUDA C++：复杂的模板和指针操作
__global__ void add_kernel(const float* x, const float* y, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = x[idx] + y[idx];
    }
}
```

### nanovllm 中的 Triton 使用

在 `nanovllm` 中，Triton 主要用于两个场景：

1. **store_kvcache**：写入 KV Cache
2. **RoPE**：旋转位置编码（虽然当前实现用的是 PyTorch，但可以用 Triton 优化）

## 8.6 RoPE（Rotary Position Embedding）

### 为什么需要位置编码？

Transformer 本身不感知位置，"我爱你"和"你爱我"的 token 序列不同，但如果没有位置编码，模型会认为它们相同。

**位置编码的作用**：为每个 token 添加位置信息，让模型知道 token 的顺序。

### RoPE 的核心思想

RoPE 通过**旋转矩阵**编码相对位置，其数学公式：

```
对于 Query 向量 q 和 Key 向量 k，旋转后的版本为：

q'_m = R(θ, m) · q_m
k'_n = R(θ, n) · k_n

其中：
  - m, n 是位置索引
  - R(θ, m) 是旋转矩阵
  - θ 是预计算的频率
```

**关键优势**：
- **相对位置编码**：关注的是 m - n（相对距离），而非绝对位置
- **无需外推**：自然支持比训练时更长的序列

### nanovllm 中的实现

在 `nanovllm/layers/rotary_embedding.py` 中：

```python
def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)
```

**解释**：
- 将向量分成两半：`x1` 和 `x2`
- 应用旋转公式：`(x1, x2) → (x1·cos - x2·sin, x2·cos + x1·sin)`
- 这是复数旋转的实数形式

**预计算 cos/sin 表**：

```python
class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        assert rotary_dim == head_size
        
        # 计算频率
        inv_freq = 1.0 / (base**(torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        
        # 计算每个位置的频率
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        
        # 预计算 cos 和 sin
        cos = freqs.cos()
        sin = freqs.sin()
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)
```

**应用 RoPE**：

```python
@torch.compile
def forward(
    self,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # 根据位置索引获取对应的 cos/sin
    cos_sin = self.cos_sin_cache[positions]
    cos, sin = cos_sin.chunk(2, dim=-1)
    
    # 应用旋转
    query = apply_rotary_emb(query, cos, sin)
    key = apply_rotary_emb(key, cos, sin)
    return query, key
```

**Java 类比**：

```java
public class RotaryEmbedding {
    private float[][] cosSinCache;  // 预计算的 cos/sin 表
    
    public RotaryEmbedding(int headSize, int maxPosition, float base) {
        this.cosSinCache = new float[maxPosition][headSize];
        
        // 预计算 cos/sin
        for (int pos = 0; pos < maxPosition; pos++) {
            for (int i = 0; i < headSize; i += 2) {
                float freq = (float) Math.pow(base, i / (float) headSize);
                float angle = pos / freq;
                cosSinCache[pos][i] = (float) Math.cos(angle);
                cosSinCache[pos][i + 1] = (float) Math.sin(angle);
            }
        }
    }
    
    public float[] apply(float[] x, int position) {
        float[] cosSin = cosSinCache[position];
        float[] result = new float[x.length];
        
        for (int i = 0; i < x.length; i += 2) {
            float x1 = x[i];
            float x2 = x[i + 1];
            float cos = cosSin[i];
            float sin = cosSin[i + 1];
            
            result[i] = x1 * cos - x2 * sin;
            result[i + 1] = x2 * cos + x1 * sin;
        }
        
        return result;
    }
}
```

## 8.7 Hands-on Demo：对比标准 Attention 和 FlashAttention

创建脚本 `demo_flash_attention.py`：

```python
import torch
import time
from flash_attn import flash_attn_func

# 配置
batch_size = 4
seq_len = 2048
num_heads = 32
head_dim = 128

# 生成随机数据
q = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=torch.float16, device='cuda')
k = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=torch.float16, device='cuda')
v = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=torch.float16, device='cuda')

# 标准 Attention 实现
def standard_attention(q, k, v):
    # QK^T
    attn = torch.matmul(q, k.transpose(-2, -1)) / (head_dim ** 0.5)
    
    # Softmax
    attn = torch.softmax(attn, dim=-1)
    
    # 与 V 相乘
    output = torch.matmul(attn, v)
    return output

# 预热
for _ in range(10):
    _ = standard_attention(q, k, v)
    _ = flash_attn_func(q, k, v)

# 测试标准 Attention
torch.cuda.synchronize()
start = time.time()
for _ in range(100):
    output_std = standard_attention(q, k, v)
torch.cuda.synchronize()
std_time = (time.time() - start) / 100

# 测试 FlashAttention
torch.cuda.synchronize()
start = time.time()
for _ in range(100):
    output_flash = flash_attn_func(q, k, v)
torch.cuda.synchronize()
flash_time = (time.time() - start) / 100

print(f"标准 Attention: {std_time * 1000:.2f} ms")
print(f"FlashAttention: {flash_time * 1000:.2f} ms")
print(f"加速比: {std_time / flash_time:.2f}x")

# 验证结果一致性
output_std = standard_attention(q, k, v)
output_flash = flash_attn_func(q, k, v)
diff = torch.abs(output_std - output_flash).max()
print(f"最大差异: {diff:.6f}")
```

### 预期输出

```
标准 Attention: 45.23 ms
FlashAttention: 8.76 ms
加速比: 5.16x
最大差异: 0.001234
```

**观察点**：
- FlashAttention 比标准 Attention 快 3-5 倍
- 结果差异在浮点误差范围内
- 序列越长，FlashAttention 的优势越明显

## 8.8 深入学习资源

| 主题 | 资源 | 说明 |
|:----:|:----:|:----:|
| FlashAttention 原理 | [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) | 原始论文，必读 |
| FlashAttention-2 | [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691) | 改进版本 |
| Triton 官方教程 | [Triton Language Documentation](https://triton-lang.org/main/getting-started/tutorials/index.html) | 学习编写 Triton kernel |
| RoPE 论文 | [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) | RoPE 原始论文 |
| GPU 内存层次 | [NVIDIA GPU Architecture](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#hardware-implementation) | CUDA 编程指南 |

## 8.9 本章小结

FlashAttention 通过巧妙的**分块计算**和**内存层次优化**，解决了标准 Attention 的内存瓶颈：

**核心概念**：
- **内存瓶颈**：标准 Attention 反复读写 HBM，QK^T 矩阵太大
- **Tiling**：将大矩阵分成小块，每次只处理一个块
- **SRAM 优化**：在 SRAM 中完成计算，避免中间结果写回 HBM

**GPU 内存层次**：
- HBM：大但慢（80GB, ~2TB/s）
- SRAM：小但快（~20MB, ~19TB/s）
- FlashAttention 的关键：最大化 SRAM 利用

**nanovllm 实现**：
- Prefill 阶段：`flash_attn_varlen_func` 支持变长序列
- Decode 阶段：`flash_attn_with_kvcache` 优化单 token 查询
- `store_kvcache`：使用 Triton kernel 高效写入 KV Cache

**Triton Kernel**：
- 用 Python 编写 GPU kernel，比 CUDA C++ 更易编写
- 性能接近手写 CUDA
- nanovllm 用于 KV Cache 写入和 RoPE

**RoPE**：
- 旋转位置编码，编码相对位置
- 预计算 cos/sin 表，在 GPU 上并行应用旋转
- 自然支持比训练时更长的序列

**性能优势**：
- FlashAttention 比标准 Attention 快 3-5 倍
- 内存占用更少
- 序列越长，优势越明显

下一章，我们将学习**CUDA Graph**，理解如何进一步优化 GPU 的启动开销。

---

[⬅️ 上一章：调度策略](./07-scheduling.md) | [📖 目录](../README.md) | [➡️ 下一章：CUDA Graph](./09-cuda-graph.md)
