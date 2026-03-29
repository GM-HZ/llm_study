# 第7章 请求调度与 Continuous Batching：让 GPU 永不空闲

## 学习目标

理解 LLM 推理系统如何通过 Continuous Batching 技术，让 GPU 始终满载运行，大幅提升吞吐量。

## 传统 Static Batching 的问题

在早期的 LLM 推理系统中，使用的是 **Static Batching**（静态批处理）策略。它的核心思想是：将一批请求打包在一起，一次性送入 GPU 处理，等待所有请求都完成后，再处理下一批。

### 问题示例

假设有 3 个用户请求：
- 请求 A：需要生成 10 个 token
- 请求 B：需要生成 100 个 token
- 请求 C：需要生成 50 个 token

在 Static Batching 模式下，这三个请求会被打包成一个 batch。GPU 会并行处理它们，但必须等待最长的请求（B，100 个 token）完成后，才能释放显存，处理下一批请求。

**问题**：
1. 请求 A 和 C 早就完成了，但显存还被占用，无法释放
2. GPU 在等待请求 B 完成的过程中，无法处理新请求
3. 显存利用率低，吞吐量受限

### Java 工程师的类比

如果你熟悉 Java 并发编程，可以这样理解：

- **Static Batching** 就像 `CountDownLatch.await()`：所有线程必须全部完成，才能继续执行下一步
- **Continuous Batching** 就像 `ThreadPoolExecutor`：某个线程完成任务后，立即回收，可以立即处理新任务

## Continuous Batching 的核心思想

**Continuous Batching**（连续批处理）的核心思想非常简单：**请求完成即释放，新请求随时加入**。

具体来说：
1. 当某个请求生成完成（遇到 EOS 或达到 max_tokens），立即释放其占用的显存
2. 新请求可以随时加入正在处理的 batch，无需等待整个 batch 完成
3. GPU 始终保持满载，显存得到充分利用

## nanovllm Scheduler 源码解析

让我们深入分析 `nanovllm/engine/scheduler.py` 的实现。

### Scheduler.__init__：初始化调度器

```python
def __init__(self, config: Config):
    self.max_num_seqs = config.max_num_seqs  # 最大并发请求数：512
    self.max_num_batched_tokens = config.max_num_batched_tokens  # 单次调度最大 token 数：16384
    self.eos = config.eos  # 结束符号
    self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
    self.waiting: deque[Sequence] = deque()  # 等待 prefill 的新请求队列
    self.running: deque[Sequence] = deque()  # 正在 decode 的请求队列
```

**关键字段**：
- `waiting`：双端队列，存储等待进行 prefill 的新请求
- `running`：双端队列，存储正在进行 decode 的请求
- `block_manager`：管理 KV Cache 的物理块分配（详见第 6 章）
- `max_num_seqs`：限制同时处理的请求数量，防止 GPU 过载
- `max_num_batched_tokens`：限制单次调用的 token 总数，防止显存溢出

### add(seq)：添加新请求

```python
def add(self, seq: Sequence):
    self.waiting.append(seq)
```

将新请求加入到 `waiting` 队列的尾部，等待调度。

### schedule()：调度方法（核心逻辑）

`schedule()` 方法是整个调度器的核心，它负责决定哪些请求可以进入 GPU 处理。我们分两个阶段来理解。

#### 阶段 1：处理 waiting 队列中的新请求（Prefill）

```python
# prefill 阶段
scheduled_seqs = []
num_seqs = 0
num_batched_tokens = 0

while self.waiting and num_seqs < self.max_num_seqs:
    seq = self.waiting[0]  # 查看队首请求
    
    # 检查约束条件：
    # 1. token 总数不能超过 max_num_batched_tokens
    # 2. 必须有足够的物理块可以分配
    if num_batched_tokens + len(seq) > self.max_num_batched_tokens or not self.block_manager.can_allocate(seq):
        break
    
    # 分配物理块，更新状态
    num_seqs += 1
    self.block_manager.allocate(seq)
    num_batched_tokens += len(seq) - seq.num_cached_tokens  # 只计算需要 prefill 的 token
    seq.status = SequenceStatus.RUNNING
    
    # 从 waiting 移到 running
    self.waiting.popleft()
    self.running.append(seq)
    scheduled_seqs.append(seq)

if scheduled_seqs:
    return scheduled_seqs, True  # True 表示是 prefill 阶段
```

**关键逻辑**：
1. 从 `waiting` 队列头部开始检查
2. 检查是否满足两个约束：
   - 当前 batch 的 token 总数 + 新请求的 token 数 ≤ `max_num_batched_tokens`
   - `block_manager` 有足够的物理块可以分配
3. 如果满足，分配物理块，将请求从 `waiting` 移到 `running`
4. 如果有新请求被调度，立即返回（prefill 优先）

#### 阶段 2：处理 running 队列中的请求（Decode）

```python
# decode 阶段
while self.running and num_seqs < self.max_num_seqs:
    seq = self.running.popleft()  # 取出一个正在运行的请求
    
    # 检查是否可以追加新 token
    while not self.block_manager.can_append(seq):
        if self.running:
            # 显存不足，触发抢占：移除最后一个请求
            self.preempt(self.running.pop())
        else:
            # 没有其他请求可抢占，只能抢占当前请求
            self.preempt(seq)
            break
    else:
        # 可以追加，加入调度列表
        num_seqs += 1
        self.block_manager.may_append(seq)
        scheduled_seqs.append(seq)

# 恢复 running 队列的顺序
assert scheduled_seqs
self.running.extendleft(reversed(scheduled_seqs))
return scheduled_seqs, False  # False 表示是 decode 阶段
```

**关键逻辑**：
1. 遍历 `running` 队列中的所有请求
2. 对每个请求，检查 `block_manager.can_append(seq)`：当前 KV Cache 块是否还能追加新 token
3. 如果不能追加（显存不足），触发 **抢占机制**
4. 将调度成功的请求重新放回 `running` 队列

### postprocess(outputs)：处理模型输出

```python
def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[bool]:
    for seq, token_id in zip(seqs, token_ids):
        # 将新生成的 token 追加到序列
        seq.append_token(token_id)
        
        # 检查是否完成（生成 EOS 或达到 max_tokens）
        if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
            # 标记为完成，释放物理块
            seq.status = SequenceStatus.FINISHED
            self.block_manager.deallocate(seq)
            self.running.remove(seq)
```

**关键逻辑**：
1. 将模型输出的 token 追加到对应序列
2. 检查是否完成（生成结束符或达到最大长度）
3. 如果完成，释放该序列占用的所有物理块，从 `running` 队列移除
4. 释放的显存可以立即用于新请求

## 抢占机制（Preemption）

### 为什么需要抢占？

显存是有限资源。当新请求需要加入，但显存不足时，必须释放一些正在运行的请求的显存。

### 抢占策略：LIFO（后进先出）

```python
def preempt(self, seq: Sequence):
    seq.status = SequenceStatus.WAITING  # 改回等待状态
    self.block_manager.deallocate(seq)   # 释放所有物理块
    self.waiting.appendleft(seq)         # 重新加入 waiting 队列头部
```

**为什么选择 LIFO？**
- 最后加入的请求通常刚刚完成 prefill，已经投入的计算成本较少
- 优先抢占它们，可以最小化计算浪费

**抢占流程**：
1. 从 `running` 队列末尾移除一个请求（`running.pop()`）
2. 将其状态改回 `WAITING`
3. 释放其占用的所有物理块
4. 将其重新加入 `waiting` 队列头部（优先调度）

## Continuous Batching 的优势

| 维度 | Static Batching | Continuous Batching |
|------|----------------|---------------------|
| **显存利用率** | 低（等待最慢的请求） | 高（请求完成即释放） |
| **GPU 利用率** | 低（batch 间隙空闲） | 高（始终满载） |
| **吞吐量** | 受限于最长请求 | 显著提升 |
| **延迟** | 短请求等待长请求 | 短请求快速完成 |
| **实现复杂度** | 简单 | 复杂（需要调度器） |

## Hands-on Demo

创建一个脚本，提交多个不同长度的请求，观察调度行为：

```python
# demo_scheduling.py
from nanovllm import LLM
from nanovllm.sampling_params import SamplingParams

# 初始化模型
llm = LLM(model="Qwen/Qwen2.5-0.5B-Instruct")

# 创建不同长度的请求
prompts = [
    "写一个一句话的简介。",          # 短请求
    "写一个 500 字的 Python 教程。",  # 中等请求
    "写一个 2000 字的技术博客。",     # 长请求
    "用一句话总结机器学习。",        # 短请求
]

# 设置不同的最大生成长度
sampling_params_list = [
    SamplingParams(max_tokens=20),   # 短请求
    SamplingParams(max_tokens=500),  # 中等请求
    SamplingParams(max_tokens=2000), # 长请求
    SamplingParams(max_tokens=20),   # 短请求
]

# 提交请求
outputs = llm.generate(prompts, sampling_params_list)

# 打印结果
for output in outputs:
    print(f"Prompt: {output.prompt}")
    print(f"Output: {output.outputs[0].text}")
    print(f"Generated {len(output.outputs[0].token_ids)} tokens\n")
```

**观察点**：
- 短请求会快速完成，释放显存
- 长请求继续运行，不会阻塞新请求
- GPU 始终保持满载

## 深入学习

1. **Orca 论文**：Continuous Batching 的开创性工作
   - 论文：[Orca: A Distributed Serving System for Large-Scale Transformer Models](https://arxiv.org/abs/2308.16368)
   - 核心贡献：首次提出 Continuous Batching 概念

2. **vLLM 论文**：PagedAttention + Continuous Batching 的完整实现
   - 论文：[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
   - 核心贡献：PagedAttention + Continuous Batching 的完整系统

## 总结

Continuous Batching 是 LLM 推理系统的核心技术之一，它通过动态管理请求的生命周期，让 GPU 始终满载运行。关键要点：

1. **Static Batching**：所有请求必须等最长的完成，GPU 利用率低
2. **Continuous Batching**：请求完成即释放，新请求随时加入
3. **Scheduler**：负责调度请求，管理显存分配
4. **抢占机制**：LIFO 策略，最小化计算浪费
5. **优势**：显著提升吞吐量和 GPU 利用率

---

[⬅️ 上一章：PagedAttention显存管理](./06-paged-attention.md) | [📖 目录](../README.md) | [➡️ 下一章：FlashAttention与Triton Kernel](./08-flash-attention.md)
