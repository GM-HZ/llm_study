# 第11章 模型架构与权重加载：从 HuggingFace 到 GPU

> **学习目标**：深入理解 Qwen3-0.6B 的完整模型架构，掌握 nanovllm 如何从 HuggingFace 格式加载权重到自定义模型，以及各层组件的实现细节。

---

## 11.1 为什么需要自定义模型实现？

你可能会问：HuggingFace Transformers 已经提供了现成的模型实现，为什么 nanovllm 还要自己写一套？

原因在于推理优化需要**深度定制**：

```
HuggingFace 模型：
  ✅ 通用性强，支持训练和推理
  ❌ 不支持 PagedAttention（KV Cache 分页管理）
  ❌ 不支持张量并行（多 GPU 切分）
  ❌ 不支持 CUDA Graph（需要固定计算图）
  ❌ 不支持 Continuous Batching（动态批处理）

nanovllm 自定义模型：
  ✅ 深度集成 PagedAttention
  ✅ 内置张量并行（ColumnParallel / RowParallel）
  ✅ 兼容 CUDA Graph
  ✅ 支持 Continuous Batching
  ❌ 不支持训练（只做推理）
```

### Java 类比

这就像 Spring Boot 的自动装配（AutoConfiguration）：HuggingFace 提供了"标准组件"（权重文件），nanovllm 提供了"自定义装配逻辑"（自定义模型类），根据配置自动组装出一个高性能的推理引擎。

```java
// HuggingFace = 标准 JAR 包（提供权重和配置）
// nanovllm 模型 = 自定义 @Configuration 类（定义如何组装）
@Configuration
public class Qwen3Config {
    @Bean
    public Qwen3Attention attention() {
        return new Qwen3Attention(
            new ColumnParallelLinear(...),  // 张量并行的 QKV 投影
            new FlashAttention(...),        // 高性能注意力
            new PagedKVCache(...)           // 分页 KV Cache
        );
    }
}
```

## 11.2 Qwen3 模型架构全景

### 层次结构

nanovllm 在 `nanovllm/models/qwen3.py` 中实现了完整的 Qwen3 模型。以下是从外到内的层次结构：

```
Qwen3ForCausalLM                          ← 最外层入口
├── model: Qwen3Model                     ← 模型主体
│   ├── embed_tokens: VocabParallelEmbedding  ← 词嵌入 [151936 × 1024]
│   ├── layers: ModuleList                     ← 28 层 Transformer
│   │   └── Qwen3DecoderLayer × 28
│   │       ├── input_layernorm: RMSNorm
│   │       ├── self_attn: Qwen3Attention
│   │       │   ├── qkv_proj: ColumnParallelLinear  [1024 → 1280]
│   │       │   ├── q_norm: RMSNorm
│   │       │   ├── k_norm: RMSNorm
│   │       │   ├── rotary_emb: RotaryEmbedding
│   │       │   ├── attn: Attention (FlashAttention)
│   │       │   └── o_proj: RowParallelLinear  [1024 → 1024]
│   │       ├── post_attention_layernorm: RMSNorm
│   │       └── mlp: Qwen3MLP
│   │           ├── gate_up_proj: ColumnParallelLinear  [1024 → 6144]
│   │           ├── act_fn: SiluAndMul
│   │           └── down_proj: RowParallelLinear  [3072 → 1024]
│   └── norm: RMSNorm                         ← 最终归一化
├── lm_head: ParallelLMHead                ← 语言模型头 [1024 → 151936]
└── sampler: Sampler                       ← 采样器
```

### Qwen3-0.6B 关键参数

| 参数 | 值 | 说明 |
|:----:|:--:|:----:|
| `vocab_size` | 151,936 | 词表大小 |
| `hidden_size` | 1,024 | 隐藏层维度 |
| `num_hidden_layers` | 28 | Transformer 层数 |
| `num_attention_heads` | 16 | Q heads 数量 |
| `num_key_value_heads` | 2 | KV heads 数量（GQA） |
| `head_dim` | 64 | 每个 head 的维度 |
| `intermediate_size` | 3,072 | MLP 中间层维度 |
| `rms_norm_eps` | 1e-6 | RMSNorm 的 epsilon |
| `rope_theta` | 1,000,000 | RoPE 基础频率 |
| `tie_word_embeddings` | True | 输入/输出共享权重 |
| 总参数量 | ~608M | 约 6 亿参数 |

## 11.3 完整前向传播数据流

```
用户输入: "你好世界"
      ↓ Tokenizer.encode()
input_ids: [29871, 30919, 31010]  (3 个 token)
      ↓
┌─────────────────────────────────────────────────────┐
│ VocabParallelEmbedding                               │
│   input_ids [3] → hidden_states [3, 1024]            │
└─────────────────────────────────────────────────────┘
      ↓
┌─────────────────────────────────────────────────────┐
│ Qwen3DecoderLayer × 28 层（每层结构相同）             │
│                                                      │
│   hidden_states ─────────────────────→ residual_1    │
│         ↓                                            │
│   [input_layernorm: RMSNorm]                         │
│         ↓                                            │
│   ┌─── Qwen3Attention ───────────────────────┐      │
│   │ qkv_proj: [3,1024] → [3,1280]            │      │
│   │ split → Q[3,16,64], K[3,2,64], V[3,2,64] │      │
│   │ q_norm(Q), k_norm(K)                      │      │
│   │ rotary_emb(Q, K, positions)                │      │
│   │ store_kvcache(K, V → KV Cache)             │      │
│   │ FlashAttention(Q, K_cache, V_cache)        │      │
│   │ o_proj: [3,1024] → [3,1024] + AllReduce   │      │
│   └───────────────────────────────────────────┘      │
│         ↓                                            │
│   hidden_states += residual_1  (残差连接)             │
│   hidden_states ─────────────────────→ residual_2    │
│         ↓                                            │
│   [post_attention_layernorm: RMSNorm]                │
│         ↓                                            │
│   ┌─── Qwen3MLP ─────────────────────────────┐      │
│   │ gate_up_proj: [3,1024] → [3,6144]         │      │
│   │ SiluAndMul: [3,6144] → [3,3072]           │      │
│   │ down_proj: [3,3072] → [3,1024] + AllReduce│      │
│   └───────────────────────────────────────────┘      │
│         ↓                                            │
│   hidden_states += residual_2  (残差连接)             │
│                                                      │
└─────────────────────────────────────────────────────┘
      ↓ (经过 28 层后)
┌─────────────────────────────────────────────────────┐
│ RMSNorm (最终归一化)                                  │
│   [3, 1024] → [3, 1024]                              │
└─────────────────────────────────────────────────────┘
      ↓ (只取最后一个 token 的 hidden state)
┌─────────────────────────────────────────────────────┐
│ ParallelLMHead                                       │
│   [1, 1024] → [1, 151936]  (logits)                  │
└─────────────────────────────────────────────────────┘
      ↓
┌─────────────────────────────────────────────────────┐
│ Sampler                                              │
│   logits / temperature → softmax → Gumbel-Max        │
│   → next_token_id: 31234                             │
└─────────────────────────────────────────────────────┘
      ↓ Tokenizer.decode()
输出: "！"
```

## 11.4 各层组件详解

### RMSNorm（Root Mean Square Normalization）

位置：`nanovllm/layers/layernorm.py`

```python
class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x, residual=None):
        if residual is not None:
            # 融合版本：同时做残差连接和归一化
            return fused_add_rms_norm(x, residual, self.weight, self.variance_epsilon)
        else:
            return rms_norm(x, self.weight, self.variance_epsilon)
```

**与 LayerNorm 的区别**：

| 特性 | LayerNorm | RMSNorm |
|:----:|:---------:|:-------:|
| 计算 | 均值 + 方差 + 缩放 + 偏移 | 均方根 + 缩放 |
| 参数 | weight + bias | 只有 weight |
| 速度 | 基准 | **快 10-15%** |
| 效果 | 基准 | 几乎无损 |

**数学公式**：
```
LayerNorm: y = (x - mean) / sqrt(var + eps) * weight + bias
RMSNorm:   y = x / sqrt(mean(x²) + eps) * weight
```

RMSNorm 省去了均值计算和偏移参数，在保持效果的同时提升了速度。

### SiluAndMul（SwiGLU 激活函数）

位置：`nanovllm/layers/activation.py`

```python
class SiluAndMul(nn.Module):
    def forward(self, x):
        # x 的形状: [batch, seq_len, 2 * intermediate_size]
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up
```

**门控机制解析**：

```
输入 x: [batch, seq_len, 6144]
         ↓ chunk(2)
gate: [batch, seq_len, 3072]    up: [batch, seq_len, 3072]
         ↓ SiLU                      ↓ (不变)
SiLU(gate): [batch, seq_len, 3072]
         ↓ 逐元素相乘 ←──────────────┘
输出: [batch, seq_len, 3072]
```

**SiLU 函数**：`SiLU(x) = x × sigmoid(x)`，也叫 Swish 激活函数。

**为什么用门控**？gate 决定"让多少信息通过"，up 提供"实际信息"。这种门控机制让模型能学到更复杂的特征变换，是现代 LLM（LLaMA、Qwen、Mistral）的标配。

### RotaryEmbedding（RoPE 位置编码）

位置：`nanovllm/layers/rotary_embedding.py`

```python
class RotaryEmbedding(nn.Module):
    def __init__(self, head_size, rotary_dim, max_position_embeddings, base):
        # 预计算频率
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2) / rotary_dim))
        t = torch.arange(max_position_embeddings)
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        # 缓存 cos 和 sin 值
        self.register_buffer("cos_sin_cache",
                             torch.cat([freqs.cos(), freqs.sin()], dim=-1))

    @torch.compile
    def forward(self, positions, q, k):
        # 从缓存中取出对应位置的 cos/sin
        cos_sin = self.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        # 应用旋转
        q_embed = (q * cos) + (rotate_half(q) * sin)
        k_embed = (k * cos) + (rotate_half(k) * sin)
        return q_embed, k_embed
```

**RoPE 的核心思想**：通过旋转向量来编码位置信息。位置 m 和位置 n 的 token 之间的注意力分数只取决于它们的**相对距离** m-n，而不是绝对位置。

**为什么用 `@torch.compile`**：RoPE 的计算是纯数学运算（乘法、加法），非常适合被 torch.compile 融合优化。

### EmbeddingHead（权重共享）

位置：`nanovllm/layers/embed_head.py`

```python
class VocabParallelEmbedding(nn.Module):
    """词表并行的嵌入层"""
    def __init__(self, num_embeddings, embedding_dim):
        # 张量并行：每个 GPU 只存储部分词表
        self.num_embeddings_per_partition = num_embeddings // tp_size
        self.weight = nn.Parameter(
            torch.empty(self.num_embeddings_per_partition, embedding_dim)
        )

class ParallelLMHead(nn.Module):
    """语言模型头部"""
    def __init__(self, vocab_size, hidden_size):
        self.weight = nn.Parameter(torch.empty(vocab_size, hidden_size))
```

**权重共享（tie_word_embeddings）**：

当 `config.tie_word_embeddings=True` 时，`lm_head.weight` 和 `embed_tokens.weight` 指向同一块内存。这意味着：
- 输入时：token ID → embedding 向量（查表）
- 输出时：hidden state × embedding 矩阵的转置 → logits（矩阵乘法）

节省参数量：151,936 × 1,024 × 2 bytes ≈ **297 MB**！

## 11.5 权重加载流程

### packed_modules_mapping

nanovllm 将多个 HuggingFace 权重合并为一个大矩阵，减少 kernel launch 次数：

```python
# qwen3.py - Qwen3ForCausalLM
packed_modules_mapping = {
    "q_proj": ("qkv_proj", "q"),     # q_proj → qkv_proj 的 Q 部分
    "k_proj": ("qkv_proj", "k"),     # k_proj → qkv_proj 的 K 部分
    "v_proj": ("qkv_proj", "v"),     # v_proj → qkv_proj 的 V 部分
    "gate_proj": ("gate_up_proj", 0), # gate_proj → gate_up_proj 的前半部分
    "up_proj": ("gate_up_proj", 1),   # up_proj → gate_up_proj 的后半部分
}
```

### load_model 函数（loader.py）

```python
def load_model(model, path):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})

    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                # 检查是否需要合并
                for original_name, (packed_name, shard_id) in packed_modules_mapping.items():
                    if original_name in weight_name:
                        # 合并权重：q_proj → qkv_proj 的对应部分
                        param_name = weight_name.replace(original_name, packed_name)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                else:
                    # 直接加载
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))
```

### 权重名称映射示例

以第 0 层为例，HuggingFace 权重如何映射到 nanovllm 模型：

```
HuggingFace 权重文件中的名称          nanovllm 模型中的位置
─────────────────────────────────    ──────────────────────────────
model.layers.0.self_attn.q_proj.weight  → qkv_proj.weight 的前 1024 行（Q）
model.layers.0.self_attn.k_proj.weight  → qkv_proj.weight 的中间 128 行（K）
model.layers.0.self_attn.v_proj.weight  → qkv_proj.weight 的后 128 行（V）
model.layers.0.self_attn.o_proj.weight  → o_proj.weight（直接映射）
model.layers.0.mlp.gate_proj.weight     → gate_up_proj.weight 的前 3072 行
model.layers.0.mlp.up_proj.weight       → gate_up_proj.weight 的后 3072 行
model.layers.0.mlp.down_proj.weight     → down_proj.weight（直接映射）
model.layers.0.input_layernorm.weight   → input_layernorm.weight（直接映射）
```

### weight_loader 回调

每个并行线性层都有自定义的 `weight_loader` 方法，负责处理张量并行切分：

```python
# linear.py - ColumnParallelLinear 的 weight_loader
def weight_loader(self, param, loaded_weight, shard_id=None):
    if shard_id is not None:
        # 合并权重：将 loaded_weight 放到 param 的对应位置
        shard_size = param.shape[0] // num_shards
        offset = shard_id * shard_size
        param.data[offset:offset + shard_size].copy_(loaded_weight)
    else:
        # 张量并行切分：只取属于当前 GPU 的部分
        shard_size = param.shape[0]
        offset = rank * shard_size
        param.data.copy_(loaded_weight[offset:offset + shard_size])
```

## 11.6 safetensors 格式

nanovllm 使用 HuggingFace 的 **safetensors** 格式加载权重，而非传统的 PyTorch `.bin` 格式：

| 特性 | `.bin` (pickle) | `.safetensors` |
|:----:|:---------------:|:--------------:|
| 安全性 | ❌ 可执行任意代码 | ✅ 纯数据，无代码执行 |
| 加载速度 | 慢（需要反序列化） | **快 2-5 倍**（零拷贝 mmap） |
| 内存占用 | 高（全部加载到内存） | 低（按需加载） |
| 格式 | Python pickle | 自定义二进制格式 |

## 11.7 Hands-on Demo：探索模型结构

```python
"""探索 Qwen3-0.6B 的模型结构"""
from nanovllm import LLM

# 加载模型
llm = LLM("Qwen/Qwen3-0.6B", enforce_eager=True)

# 打印模型结构
print("=== 模型结构 ===")
for name, module in llm.model.named_children():
    print(f"{name}: {type(module).__name__}")
    if hasattr(module, 'named_children'):
        for sub_name, sub_module in module.named_children():
            print(f"  {sub_name}: {type(sub_module).__name__}")

# 统计参数量
total_params = sum(p.numel() for p in llm.model.parameters())
print(f"\n总参数量: {total_params:,} ({total_params/1e9:.2f}B)")

# 各组件参数量
print("\n=== 各组件参数量 ===")
embedding_params = sum(p.numel() for n, p in llm.model.named_parameters()
                       if 'embed' in n)
attention_params = sum(p.numel() for n, p in llm.model.named_parameters()
                       if 'attn' in n)
mlp_params = sum(p.numel() for n, p in llm.model.named_parameters()
                 if 'mlp' in n)
norm_params = sum(p.numel() for n, p in llm.model.named_parameters()
                  if 'norm' in n or 'layernorm' in n)

print(f"Embedding:  {embedding_params:>12,} ({embedding_params/total_params*100:.1f}%)")
print(f"Attention:  {attention_params:>12,} ({attention_params/total_params*100:.1f}%)")
print(f"MLP:        {mlp_params:>12,} ({mlp_params/total_params*100:.1f}%)")
print(f"Norm:       {norm_params:>12,} ({norm_params/total_params*100:.1f}%)")

# 查看单层的权重形状
print("\n=== 第 0 层权重形状 ===")
for name, param in llm.model.named_parameters():
    if 'layers.0.' in name:
        print(f"{name.split('layers.0.')[-1]:40s} {str(list(param.shape)):>20s}")
```

## 11.8 深入学习资源

| 主题 | 资源 | 说明 |
|:----:|:----:|:----:|
| Qwen3 技术报告 | [Qwen Technical Report](https://arxiv.org/abs/2309.16609) | Qwen 系列模型的设计思路 |
| safetensors | [safetensors GitHub](https://github.com/huggingface/safetensors) | 安全高效的模型权重格式 |
| RoPE 论文 | [RoFormer](https://arxiv.org/abs/2104.09864) | 旋转位置编码的数学原理 |
| SwiGLU 激活 | [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) | 门控激活函数的对比研究 |
| RMSNorm | [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) | RMSNorm 的原始论文 |

## 11.9 本章小结

本章我们完整剖析了 Qwen3-0.6B 的模型架构和权重加载流程：

- **模型架构**：Qwen3ForCausalLM → Qwen3Model → 28 × Qwen3DecoderLayer，每层包含 Attention + MLP + 残差连接 + RMSNorm
- **关键组件**：
  - **RMSNorm**：比 LayerNorm 更高效，只做缩放不做偏移
  - **SiluAndMul**：SwiGLU 门控激活，gate 控制信息流通
  - **RotaryEmbedding**：RoPE 位置编码，编码相对位置信息
  - **EmbeddingHead**：输入/输出权重共享，节省 297MB 显存
- **权重加载**：通过 `packed_modules_mapping` 将 HuggingFace 的分散权重合并为大矩阵，配合 `weight_loader` 回调处理张量并行切分
- **safetensors**：比 pickle 更安全、更快速的权重格式

下一章是最后一章——性能调优与 Benchmark 实战，我们将把前 11 章的知识融会贯通，学习如何调优和测试 LLM 推理系统。

---

[⬅️ 上一章：张量并行](./10-tensor-parallel.md) | [📖 目录](../README.md) | [➡️ 下一章：性能调优与 Benchmark](./12-benchmark.md)
