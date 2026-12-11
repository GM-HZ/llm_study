# 第6章 PagedAttention：像操作系统一样管理显存

> **学习目标**：理解传统 KV Cache 的显存浪费问题，掌握 PagedAttention 的分页机制，学习 nanovllm 中 BlockManager 的源码实现。

---

## 6.1 传统 KV Cache 的显存浪费问题

在第4章我们学习了 KV Cache 如何将推理速度提升 10-100 倍。但传统实现有一个致命缺陷：**为每个序列预分配最大长度的连续显存**。

### 问题场景

假设你的模型支持最大长度 8192 tokens，但实际请求的平均长度只有 256 tokens：

```
传统 KV Cache 分配策略：

请求1: "你好" → 预分配 8192 tokens 空间，实际只用 2
请求2: "今天天气怎么样" → 预分配 8192 tokens 空间，实际只用 8
请求3: "写一个快速排序算法" → 预分配 8192 tokens 空间，实际只用 10

显存利用率：~0.1% - 1%  ← 极度浪费！
```

这就像 Java 中的 `ArrayList`——你不知道最终会添加多少元素，所以必须预分配一个足够大的数组。如果预分配太小需要频繁扩容，太大则浪费内存。

### 更严重的问题：碎片化

即使所有请求都用满了预分配的空间，仍然存在**显存碎片化**问题：

```
GPU 显存布局（传统方案）：

┌─────────────────────────────────────────────────────────┐
│ 请求1 (8192 tokens)  │  请求2 (8192 tokens)  │ 空闲  │
├─────────────────────┼──────────────────────┼────────┤
│ 已用 8192           │  已用 4096            │ 8192   │
│                     │  (剩余 4096 无法利用) │        │
└─────────────────────┼──────────────────────┼────────┘
                      ↑
                  无法被其他请求使用！
```

当请求2完成后释放，中间的 4096 tokens 空间无法被新的请求使用，因为新请求需要**连续**的显存空间。这就像磁盘碎片——总空间足够，但没有足够大的连续块。

### Java 类比：从连续数组到分页链表

```
传统 KV Cache  ≈  ArrayList
- 预分配连续数组
- 无法复用已释放空间
- 扩容需要复制整个数组

PagedAttention  ≈  LinkedList + 页表
- 分散存储在多个"页面"（物理块）中
- 页表记录逻辑顺序 → 物理位置的映射
- 可以灵活分配和回收页面
```

## 6.2 PagedAttention 的核心思想

vLLM 提出的 PagedAttention 借鉴了**操作系统虚拟内存的分页机制**，将 KV Cache 切分为固定大小的块（blocks），按需分配。

### 逻辑块 vs 物理块

```
逻辑视图（用户看到的）：
请求1: [token0, token1, token2, token3, token4, token5, token6, token7]
       └────── 逻辑块0 ──────┘ └────── 逻辑块1 ──────┘

物理视图（实际存储）：
GPU 显存:
┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│ 物理块 #3    │  │ 物理块 #7    │  │ 物理块 #15   │
│ [0,1,2,3]    │  │ [4,5,6,7]    │  │  空闲        │
└──────────────┘  └──────────────┘  └──────────────┘

块表（Block Table）：
逻辑块0 → 物理块#3
逻辑块1 → 物理块#7
```

- **逻辑块（Logical Block）**：从序列视角看，第 0、1、2...个块，连续编号
- **物理块（Physical Block）**：实际在 GPU 显存中的位置，分散存储
- **块表（Block Table）**：映射关系，类似操作系统的页表

### ASCII 图示：分页映射关系

```
请求 A: "Hello, how are you today?"
Tokens: [H,e,l,l,o,,, ,h,o,w, ,a,r,e, ,y,o,u, ,t,o,d,a,y,?]
        └───── 块0 ────┘ └───── 块1 ────┘ └───── 块2 ────┘

块表 A:
  逻辑块0 → 物理块#12
  逻辑块1 → 物理块#5
  逻辑块2 → 物理块#23

GPU 显存布局：
┌──────┬──────┬──────┬──────┬──────┬──────┬──────┬──────┐
│ #11  │ #12  │ #13  │ #14  │ #15  │ ...  │ #22  │ #23  │
│ 空闲 │ A块0 │ 空闲 │ 空闲 │ B块0 │ ...  │ 空闲 │ A块2 │
└──────┴──────┴──────┴──────┴──────┴──────┴──────┴──────┘

请求 B: "What is AI?"
Tokens: [W,h,a,t, ,i,s, ,A,I,?]
        └───── 块0 ────┘

块表 B:
  逻辑块0 → 物理块#15
```

### 按需分配的优势

```
传统方案：
请求开始 → 立即分配 8192 tokens 的连续显存
请求结束 → 释放整个 8192 tokens 显存

PagedAttention：
请求开始 → 分配 1 个块（如 16 tokens）
生成第17个token → 分配第 2 个块
请求结束 → 逐个释放块，其他请求可以立即复用
```

这就像动态扩容的链表，而不是预分配的数组。

## 6.3 nanovllm BlockManager 源码解析

让我们深入 `nanovllm/engine/block_manager.py` 的实现。

### 6.3.1 BlockManager.__init__：初始化

```python
class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()
```

**核心数据结构**：

| 字段 | 类型 | 作用 | Java 类比 |
|:-----|:-----|:-----|:---------:|
| `block_size` | int | 每个块包含的 token 数量（如 16） | `PAGE_SIZE` 常量 |
| `blocks` | list[Block] | 所有物理块的列表 | `Block[] blocks = new Block[numBlocks]` |
| `hash_to_block_id` | dict[int, int] | 哈希 → 物理块号的映射（Prefix Caching） | `Map<Integer, Integer> cache` |
| `free_block_ids` | deque[int] | 空闲物理块的双端队列 | `Deque<Integer> freeBlocks` |
| `used_block_ids` | set[int] | 已使用物理块的集合 | `Set<Integer> usedBlocks` |

**Block 类**：

```python
class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []
```

- `ref_count`：引用计数，用于 Prefix Caching。多个请求可以共享同一个物理块
- `hash`：该块内容的哈希值（基于 token IDs 计算）
- `token_ids`：该块包含的 token IDs

### 6.3.2 显存利用率计算：model_runner.py

在 `nanovllm/engine/model_runner.py` 的 `allocate_kv_cache` 方法中：

```python
def allocate_kv_cache(self):
    config = self.config
    hf_config = config.hf_config
    free, total = torch.cuda.mem_get_info()
    used = total - free
    peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
    current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
    
    num_kv_heads = hf_config.num_key_value_heads // self.world_size
    head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
    
    # 计算每个块的字节数
    block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.torch_dtype.itemsize
    
    # 计算可分配的块数
    config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
    
    assert config.num_kvcache_blocks > 0
    
    # 分配 KV Cache 显存
    self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, 
                                self.block_size, num_kv_heads, head_dim)
```

**计算公式**：

```
每块字节数 = 2 (K+V) × 层数 × 块大小 × KV头数 × 头维度 × 数据类型字节数

可分配块数 = floor(总显存 × gpu_memory_utilization - 已用显存 - 峰值显存 + 当前显存) / 每块字节数
```

**参数说明**：
- `gpu_memory_utilization`：默认 0.9，表示使用 90% 的显存用于 KV Cache
- `world_size`：张量并行度，多卡时每卡只存储部分 KV 头

### 6.3.3 allocate(seq)：为新请求分配物理块

```python
def allocate(self, seq: Sequence):
    assert not seq.block_table
    h = -1
    cache_miss = False
    for i in range(seq.num_blocks):
        token_ids = seq.block(i)
        # 计算完整块的哈希（只对满块计算）
        h = self.compute_hash(token_ids, h) if len(token_ids) == self.block_size else -1
        # 查找是否已有相同内容的块（Prefix Caching）
        block_id = self.hash_to_block_id.get(h, -1)
        if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
            cache_miss = True
        if cache_miss:
            # 缓存未命中，分配新块
            block_id = self.free_block_ids[0]
            block = self._allocate_block(block_id)
        else:
            # 缓存命中，复用已有块
            seq.num_cached_tokens += self.block_size
            if block_id in self.used_block_ids:
                block = self.blocks[block_id]
                block.ref_count += 1
            else:
                block = self._allocate_block(block_id)
        if h != -1:
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block_id
        seq.block_table.append(block_id)
```

**流程分解**：

1. **计算需要的块数**：`seq.num_blocks = ceil(len(token_ids) / block_size)`
2. **逐块处理**：
   - 对每个块计算哈希（只对满块计算，最后一个块可能不满）
   - 查找 `hash_to_block_id` 是否已有相同哈希的块
   - 如果找到且 token_ids 匹配，复用该块（Prefix Caching）
   - 否则从 `free_block_ids` 分配新块
3. **建立映射**：将物理块号加入 `seq.block_table`

**Java 伪代码**：

```java
public void allocate(Sequence seq) {
    assert seq.blockTable.isEmpty();
    
    for (int i = 0; i < seq.numBlocks; i++) {
        List<Integer> tokenIds = seq.getBlock(i);
        int hash = tokenIds.size() == blockSize ? computeHash(tokenIds) : -1;
        
        Integer blockId = hashToBlockId.get(hash);
        Block block;
        
        if (blockId == null || !blocks[blockId].tokenIds.equals(tokenIds)) {
            // 缓存未命中，分配新块
            blockId = freeBlockIds.pollFirst();
            block = allocateBlock(blockId);
        } else {
            // 缓存命中，复用已有块
            block = blocks[blockId];
            block.refCount++;
            seq.numCachedTokens += blockSize;
        }
        
        if (hash != -1) {
            block.update(hash, tokenIds);
            hashToBlockId.put(hash, blockId);
        }
        
        seq.blockTable.add(blockId);
    }
}
```

### 6.3.4 can_append(seq)：检查是否需要新块

```python
def can_append(self, seq: Sequence) -> bool:
    return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)
```

**逻辑**：
- 如果 `len(seq) % block_size == 0`，表示当前块刚好满，需要新块
- 检查是否有足够的空闲块

**示例**：

```
block_size = 16
当前序列长度 = 16
16 % 16 == 0 → 需要新块

当前序列长度 = 17
17 % 16 == 1 → 需要新块（因为第17个token需要新块）

当前序列长度 = 15
15 % 16 == 15 → 不需要新块（当前块还能放1个token）
```

### 6.3.5 may_append(seq)：追加新块

```python
def may_append(self, seq: Sequence):
    block_table = seq.block_table
    last_block = self.blocks[block_table[-1]]
    
    if len(seq) % self.block_size == 1:
        # 需要新块
        assert last_block.hash != -1
        block_id = self.free_block_ids[0]
        self._allocate_block(block_id)
        block_table.append(block_id)
    elif len(seq) % self.block_size == 0:
        # 刚好填满最后一个块，计算其哈希
        assert last_block.hash == -1
        token_ids = seq.block(seq.num_blocks-1)
        prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1
        h = self.compute_hash(token_ids, prefix)
        last_block.update(h, token_ids)
        self.hash_to_block_id[h] = last_block.block_id
    else:
        # 当前块未满，无需操作
        assert last_block.hash == -1
```

**三种情况**：

1. **需要新块**（`len % block_size == 1`）：从空闲队列分配新块
2. **刚好填满最后一个块**（`len % block_size == 0`）：计算该块的哈希并注册到缓存
3. **当前块未满**：无需操作

### 6.3.6 deallocate(seq)：释放请求的所有物理块

```python
def deallocate(self, seq: Sequence):
    for block_id in reversed(seq.block_table):
        block = self.blocks[block_id]
        block.ref_count -= 1
        if block.ref_count == 0:
            self._deallocate_block(block_id)
    seq.num_cached_tokens = 0
    seq.block_table.clear()
```

**关键点**：
- **逆序释放**：从最后一个块开始释放
- **引用计数**：只有当 `ref_count == 0` 时才真正释放到空闲队列
- **Prefix Caching**：如果多个请求共享该块，`ref_count > 0`，不会被释放

**Java 伪代码**：

```java
public void deallocate(Sequence seq) {
    // 逆序释放
    for (int i = seq.blockTable.size() - 1; i >= 0; i--) {
        int blockId = seq.blockTable.get(i);
        Block block = blocks[blockId];
        block.refCount--;
        
        if (block.refCount == 0) {
            deallocateBlock(blockId);
        }
    }
    
    seq.numCachedTokens = 0;
    seq.blockTable.clear();
}
```

## 6.4 Prefix Caching（前缀缓存）

Prefix Caching 是 PagedAttention 的杀手级特性，它让**相同前缀的请求共享 KV Cache 物理块**。

### 核心思想

```
场景：多轮对话，系统提示词相同

请求1:
  System: "你是一个AI助手，请用中文回答。"
  User:   "什么是机器学习？"
  AI:     "机器学习是..."

请求2:
  System: "你是一个AI助手，请用中文回答。"  ← 相同前缀！
  User:   "什么是深度学习？"
  AI:     "深度学习是..."

传统方案：
  两个请求各自计算系统提示词的 KV Cache

Prefix Caching：
  请求1计算后缓存
  请求2直接复用，无需重新计算！
```

### 哈希计算

```python
@classmethod
def compute_hash(cls, token_ids: list[int], prefix: int = -1):
    h = xxhash.xxh64()
    if prefix != -1:
        h.update(prefix.to_bytes(8, "little"))
    h.update(np.array(token_ids).tobytes())
    return h.intdigest()
```

**链式哈希**：
- 第一个块：`hash = hash(token_ids[0:16])`
- 第二个块：`hash = hash(hash(block0), token_ids[16:32])`
- 第三个块：`hash = hash(hash(block1), token_ids[32:48])`

这样确保相同前缀的序列产生相同的哈希链。

### 引用计数机制

```python
# 在 allocate 方法中
if cache_miss:
    block_id = self.free_block_ids[0]
    block = self._allocate_block(block_id)
else:
    seq.num_cached_tokens += self.block_size
    if block_id in self.used_block_ids:
        block = self.blocks[block_id]
        block.ref_count += 1  # 增加引用计数
    else:
        block = self._allocate_block(block_id)
```

**示例**：

```
初始状态：
  物理块#5: [系统提示词tokens], ref_count = 0

请求1到达：
  分配物理块#5，ref_count = 1

请求2到达（相同前缀）：
  复用物理块#5，ref_count = 2

请求1完成：
  deallocate → ref_count = 1（不释放，因为请求2还在用）

请求2完成：
  deallocate → ref_count = 0（释放到空闲队列）
```

### 适用场景

1. **系统提示词相同的多轮对话**：最常见的场景
2. **重复的用户查询**：如 FAQ 系统
3. **Few-shot 示例**：相同的示例提示词

## 6.5 Hands-on Demo：观察块分配过程

创建脚本 `demo_block_allocation.py`：

```python
from nanovllm import LLM, SamplingParams

# 初始化模型
llm = LLM("Qwen/Qwen3-0.6B", enforce_eager=True)

# 获取 BlockManager
block_manager = llm.engine.block_manager

print("=" * 60)
print("初始状态")
print("=" * 60)
print(f"总块数: {len(block_manager.blocks)}")
print(f"空闲块数: {len(block_manager.free_block_ids)}")
print(f"已用块数: {len(block_manager.used_block_ids)}")

# 提交请求
prompt1 = "请解释什么是机器学习？"
params = SamplingParams(temperature=0.6, max_tokens=50)

print(f"\n{'=' * 60}")
print(f"提交请求1: '{prompt1}'")
print(f"{'=' * 60}")

output1 = llm.generate([prompt1], params)

print(f"\n请求1完成后:")
print(f"空闲块数: {len(block_manager.free_block_ids)}")
print(f"已用块数: {len(block_manager.used_block_ids)}")
print(f"输出: {output1[0]['text'][:80]}...")

# 提交相同前缀的请求（模拟多轮对话）
prompt2 = "请解释什么是深度学习？"  # 相同的系统提示词

print(f"\n{'=' * 60}")
print(f"提交请求2（相同前缀）: '{prompt2}'")
print(f"{'=' * 60}")

output2 = llm.generate([prompt2], params)

print(f"\n请求2完成后:")
print(f"空闲块数: {len(block_manager.free_block_ids)}")
print(f"已用块数: {len(block_manager.used_block_ids)}")
print(f"输出: {output2[0]['text'][:80]}...")

# 查看块表
print(f"\n{'=' * 60}")
print("块表信息")
print(f"{'=' * 60}")
for seq_id, seq in enumerate(llm.engine.scheduler.waiting + llm.engine.scheduler.running):
    print(f"\n序列 {seq_id}:")
    print(f"  长度: {len(seq)} tokens")
    print(f"  块数: {seq.num_blocks}")
    print(f"  块表: {seq.block_table}")
    print(f"  缓存的tokens: {seq.num_cached_tokens}")
```

### 预期观察

- 请求1提交后，`free_block_ids` 减少，`used_block_ids` 增加
- 请求2提交后，如果触发 Prefix Caching，`used_block_ids` 增加较少（因为复用了部分块）
- 每个序列的 `block_table` 显示其逻辑块到物理块的映射

### 进阶实验：手动观察哈希计算

```python
from nanovllm.engine.block_manager import BlockManager

# 创建 BlockManager
block_manager = BlockManager(num_blocks=100, block_size=16)

# 模拟两个相同前缀的序列
tokens1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
tokens2 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 99, 100]

# 计算哈希
hash1_block0 = BlockManager.compute_hash(tokens1[:16])
hash2_block0 = BlockManager.compute_hash(tokens2[:16])

print(f"序列1第0块哈希: {hash1_block0}")
print(f"序列2第0块哈希: {hash2_block0}")
print(f"哈希相同: {hash1_block0 == hash2_block0}")  # 应该是 True

hash1_block1 = BlockManager.compute_hash(tokens1[16:32], hash1_block0)
hash2_block1 = BlockManager.compute_hash(tokens2[16:32], hash2_block0)

print(f"\n序列1第1块哈希: {hash1_block1}")
print(f"序列2第1块哈希: {hash2_block1}")
print(f"哈希相同: {hash1_block1 == hash2_block1}")  # 应该是 False
```

## 6.6 深入学习资源

| 主题 | 资源 | 说明 |
|:----:|:----:|:----:|
| PagedAttention 原理 | [vLLM: Efficient LLM Inference](https://arxiv.org/abs/2309.06180) | vLLM 原始论文，必读 |
| 操作系统虚拟内存 | [操作系统：虚拟内存](https://www.cs.cmu.edu/~213/schedule.html) | CMU 15-213 课程 |
| 分页机制 | [Paging in Operating Systems](https://www.geeksforgeeks.org/paging-in-operating-system/) | 直观解释 |
| 引用计数 | [Reference Counting](https://en.wikipedia.org/wiki/Reference_counting) | 内存管理技术 |
| 哈希算法 | [xxHash](https://github.com/Cyan4973/xxHash) | nanovllm 使用的快速哈希 |

## 6.7 本章小结

PagedAttention 通过借鉴操作系统的分页机制，彻底解决了传统 KV Cache 的显存浪费和碎片化问题：

**核心概念**：
- **逻辑块 vs 物理块**：逻辑上连续，物理上分散
- **块表（Block Table）**：映射关系，类似操作系统的页表
- **按需分配**：只在需要时分配新块，避免预分配浪费

**nanovllm 实现**：
- `BlockManager` 管理所有物理块
- `allocate` 为新请求分配块，支持 Prefix Caching
- `can_append` 和 `may_append` 动态扩展序列
- `deallocate` 释放块，通过引用计数支持共享

**Prefix Caching**：
- 相同前缀的请求共享 KV Cache 物理块
- 通过链式哈希识别相同前缀
- 引用计数管理共享块的生命周期

**性能优势**：
- 显存利用率从 <1% 提升到 >90%
- 支持动态长度，无需预分配
- Prefix Caching 进一步加速重复请求

下一章，我们将学习**调度策略**，理解如何高效地管理多个并发请求。

---

[⬅️ 上一章：Prefill 与 Decode](./05-prefill-and-decode.md) | [📖 目录](../README.md) | [➡️ 下一章：调度策略](./07-scheduling.md)
