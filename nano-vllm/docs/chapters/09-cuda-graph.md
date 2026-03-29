# 第9章 CUDA Graph：消除 CPU-GPU 同步开销

> **学习目标**：理解 Decode 阶段的 CPU-GPU 交互瓶颈，掌握 CUDA Graph 如何通过"录制-重放"机制消除 kernel launch 开销，以及 nanovllm 中的具体实现。

---

## 9.1 Decode 阶段的隐藏瓶颈

在前面的章节中，我们知道 Decode 阶段每步只处理 **1 个 token**，计算量很小。你可能会想：计算量小不是好事吗？

问题在于：**GPU 计算虽然快，但 CPU 告诉 GPU "该干活了"这个过程本身也需要时间**。

### Java 类比：逐条 SQL vs JDBC Batch

```java
// ❌ 普通模式（Eager Mode）：逐条执行 SQL
// 每条 SQL 都要：建立连接 → 发送 → 等待结果 → 返回
for (int i = 0; i < 100; i++) {
    statement.execute("INSERT INTO tokens VALUES (" + i + ")");
    // 每次 execute 都有网络往返开销！
}

// ✅ CUDA Graph 模式：JDBC Batch
// 先录制所有操作，然后一次性提交
PreparedStatement batch = conn.prepareStatement("INSERT INTO tokens VALUES (?)");
for (int i = 0; i < 100; i++) {
    batch.setInt(1, i);
    batch.addBatch();  // 只是"录制"，不执行
}
batch.executeBatch();  // 一次性提交所有操作！
```

在 GPU 编程中，这个"网络往返开销"就是 **kernel launch overhead**。

## 9.2 CPU-GPU 交互开销详解

### 什么是 Kernel Launch？

GPU 程序由一个个 **kernel**（GPU 函数）组成。每次执行一个 kernel，CPU 需要：

1. **准备参数**：设置 kernel 的输入参数
2. **提交到 GPU 队列**：通过 PCIe/NVLink 发送命令
3. **GPU 调度**：GPU 调度器分配计算资源
4. **等待同步**（某些情况下）：CPU 等待 GPU 完成

每次 kernel launch 的开销约 **5-10 微秒**。看起来很小？但一次 Transformer forward pass 包含**数百个 kernel**：

```
一次 Decode Forward Pass 的 kernel 数量（Qwen3-0.6B，28 层）：
  - Embedding lookup:           1 个 kernel
  - 每层 Transformer Block:     ~15 个 kernel × 28 层 = 420 个 kernel
    - QKV 投影:                 1
    - RoPE 旋转位置编码:        1
    - KV Cache 写入:            1
    - Flash Attention:          1
    - Output 投影:              1
    - Gate/Up 投影:             1
    - SiLU 激活:                1
    - Down 投影:                1
    - LayerNorm × 2:            2
    - 残差连接 × 2:             2
    - 其他辅助 kernel:          ~3
  - LM Head:                    1 个 kernel
  - Sampler:                    3 个 kernel
  ─────────────────────────────────────
  总计:                         ~425 个 kernel
```

### 开销占比分析

```
Decode 阶段（单 token）：
  GPU 计算时间:     ~200 微秒（计算量小）
  Kernel Launch:    425 × 7μs ≈ 3000 微秒
  ─────────────────────────────────
  总时间:           ~3200 微秒
  Launch 开销占比:  93%！！

对比 Prefill 阶段（1024 tokens）：
  GPU 计算时间:     ~50,000 微秒（计算量大）
  Kernel Launch:    425 × 7μs ≈ 3000 微秒
  ─────────────────────────────────
  总时间:           ~53,000 微秒
  Launch 开销占比:  仅 5.7%
```

**结论**：Decode 阶段的性能瓶颈不是 GPU 计算，而是 CPU→GPU 的 kernel launch 开销！

### 时间线对比（ASCII 图）

```
❌ 没有 CUDA Graph（Eager Mode）：
CPU: [准备K1][等待][准备K2][等待][准备K3][等待]...[准备K425][等待]
GPU:        [K1]         [K2]         [K3]   ...          [K425]
     ↑      ↑     ↑      ↑
     launch  idle  launch  idle    ← GPU 大量空闲！

✅ 有 CUDA Graph：
CPU: [复制输入][replay!]                              [读取输出]
GPU:            [K1][K2][K3][K4]...[K424][K425]
                ↑ 所有 kernel 背靠背执行，零间隙！
```

## 9.3 CUDA Graph 的工作原理

CUDA Graph 的核心思想非常简单：**录制一次，重放多次**。

### 三个阶段

```
阶段1：录制（Capture）—— 只做一次
┌─────────────────────────────────────────┐
│ 1. 创建虚拟输入数据                       │
│ 2. 开始录制 graph                        │
│ 3. 执行完整的模型 forward pass            │
│    （GPU 不真正计算，只记录操作序列）       │
│ 4. 结束录制                              │
│ 5. 保存 graph + 输入/输出 buffer 引用     │
└─────────────────────────────────────────┘

阶段2：重放（Replay）—— 每次 decode 都执行
┌─────────────────────────────────────────┐
│ 1. 将实际数据 copy 到录制时的输入 buffer   │
│ 2. graph.replay()  ← 一个 API 调用！     │
│ 3. 从输出 buffer 读取结果                 │
└─────────────────────────────────────────┘

阶段3：清理（可选）
┌─────────────────────────────────────────┐
│ 释放 graph 占用的资源                     │
└─────────────────────────────────────────┘
```

**关键约束**：录制时确定的所有张量形状、地址在重放时**不能改变**。这就是为什么需要为不同的 batch size 分别录制。

## 9.4 nanovllm 中的 CUDA Graph 实现

### 捕获入口：model_runner.py

在 `nanovllm/engine/model_runner.py` 中，CUDA Graph 的捕获和使用集中在 `ModelRunner` 类：

```python
# model_runner.py - 初始化时决定是否使用 CUDA Graph
class ModelRunner:
    def __init__(self, config):
        self.enforce_eager = config.enforce_eager  # 是否强制 eager 模式
        self.cuda_graphs = {}  # batch_size → CUDAGraph 的映射
```

### 捕获过程：capture_cuda_graphs()

```python
# model_runner.py - capture_cuda_graphs 方法（简化版）
def capture_cuda_graphs(self):
    # 1. 预热：先用 eager 模式运行一次，确保所有 kernel 已编译
    self._warmup_model()

    # 2. 确定需要捕获的 batch sizes
    # 从 1 到 max_num_seqs，通常捕获 [1, 2, 4, 8, 16, 32, ...]
    batch_sizes = self._get_capture_batch_sizes()

    for batch_size in reversed(batch_sizes):
        # 3. 创建虚拟输入（形状固定）
        input_ids = torch.zeros(batch_size, dtype=torch.long, device="cuda")
        positions = torch.zeros(batch_size, dtype=torch.long, device="cuda")
        # ... 其他输入张量

        # 4. 录制 CUDA Graph
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            # 这里的 forward 不会真正计算
            # 只是记录所有 GPU 操作的序列
            output = self.model(input_ids, positions, ...)

        # 5. 保存 graph 和 buffer 引用
        self.cuda_graphs[batch_size] = {
            "graph": graph,
            "input_ids": input_ids,      # 输入 buffer（录制时创建的张量）
            "positions": positions,
            "output": output,            # 输出 buffer
            # ... 其他 buffer
        }
```

### 重放过程：run_with_cuda_graph()

```python
# model_runner.py - 使用 CUDA Graph 执行推理
def run_with_cuda_graph(self, input_ids, positions, ...):
    batch_size = input_ids.shape[0]

    # 1. 找到最近的已捕获 batch size（向上取整）
    #    例如实际 batch=5，使用 batch=8 的 graph
    capture_size = self._find_nearest_capture_size(batch_size)
    graph_data = self.cuda_graphs[capture_size]

    # 2. 将实际数据复制到录制时的 input buffer
    #    注意：必须用 copy_，不能重新赋值（地址不能变）
    graph_data["input_ids"][:batch_size].copy_(input_ids)
    graph_data["positions"][:batch_size].copy_(positions)
    # 多余的位置用 padding 填充

    # 3. 一次性重放所有 kernel！
    graph_data["graph"].replay()

    # 4. 从 output buffer 中取出有效结果
    return graph_data["output"][:batch_size]
```

### 调用决策：run() 方法

```python
# model_runner.py - run 方法决定使用哪种模式
def run(self, input_ids, positions, metadata):
    if metadata.is_prefill:
        # Prefill 阶段：序列长度变化大，不使用 CUDA Graph
        return self.model(input_ids, positions, ...)
    else:
        if self.enforce_eager:
            # 调试模式：强制使用 eager
            return self.model(input_ids, positions, ...)
        else:
            # Decode 阶段：使用 CUDA Graph
            return self.run_with_cuda_graph(input_ids, positions, ...)
```

## 9.5 CUDA Graph 的限制与应对

### 限制一：不支持动态形状

CUDA Graph 录制时所有张量的形状就固定了。但实际的 batch size 每步都可能变化（有请求完成、有新请求加入）。

**nanovllm 的应对**：为多个 batch size 预捕获 graph，运行时向上取整 + padding。

```
预捕获的 batch sizes: [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]

实际 batch=3  → 使用 batch=4 的 graph，1 个位置 padding
实际 batch=10 → 使用 batch=16 的 graph，6 个位置 padding
实际 batch=50 → 使用 batch=64 的 graph，14 个位置 padding
```

### 限制二：不支持动态控制流

录制时的 `if/else` 分支在重放时不会重新判断。

**nanovllm 的应对**：Decode 阶段的计算路径是固定的（没有 if/else），天然适合 CUDA Graph。

### 限制三：额外的内存占用

每个 graph 都需要保存输入/输出 buffer，捕获多个 batch size 会增加显存占用。

**nanovllm 的应对**：合理选择捕获的 batch size 集合，在显存和覆盖范围之间取得平衡。

### 限制四：只适用于 Decode 阶段

Prefill 阶段的序列长度变化范围太大（从几个 token 到几千个 token），无法预捕获所有可能的长度。

```
适用性总结：
┌──────────┬────────────┬──────────────────────────┐
│ 阶段     │ CUDA Graph │ 原因                      │
├──────────┼────────────┼──────────────────────────┤
│ Prefill  │ ❌ 不使用   │ 序列长度变化大，无法预捕获  │
│ Decode   │ ✅ 使用     │ 每步固定 1 token，只需按    │
│          │            │ batch size 捕获            │
└──────────┴────────────┴──────────────────────────┘
```

## 9.6 enforce_eager 参数

`nanovllm/config.py` 中的 `enforce_eager` 参数控制是否使用 CUDA Graph：

```python
@dataclass
class Config:
    enforce_eager: bool = False  # 默认使用 CUDA Graph
    # ...
```

- **`enforce_eager=False`**（默认）：启用 CUDA Graph，Decode 阶段性能最优
- **`enforce_eager=True`**：禁用 CUDA Graph，使用 eager 模式
  - 适用场景：调试、开发、排查问题
  - CUDA Graph 会"吞掉"错误信息，调试时建议关闭

使用方式：

```python
# 生产环境：使用 CUDA Graph（默认）
llm = LLM("Qwen/Qwen3-0.6B")

# 调试环境：禁用 CUDA Graph
llm = LLM("Qwen/Qwen3-0.6B", enforce_eager=True)
```

## 9.7 性能提升效果

CUDA Graph 对 Decode 阶段的性能提升非常显著：

| 指标 | Eager Mode | CUDA Graph | 提升 |
|:----:|:----------:|:----------:|:----:|
| 单步 Decode 延迟 | ~3.2 ms | ~1.5 ms | **2.1×** |
| Decode 吞吐量 | ~300 tokens/s | ~650 tokens/s | **2.2×** |
| Kernel Launch 开销 | ~3000 μs | ~10 μs | **300×** |
| GPU 利用率 | ~30% | ~70% | **2.3×** |

**注意**：以上数据为典型场景的估算值，实际效果取决于模型大小、batch size、GPU 型号等因素。小 batch size 时提升更显著，因为此时 launch 开销占比更高。

## 9.8 torch.compile 与 CUDA Graph 的协同

nanovllm 同时使用了 `torch.compile` 和 CUDA Graph，它们是互补的优化：

```
torch.compile 的作用：
  - 将多个小 kernel 融合为大 kernel（减少 kernel 数量）
  - 优化内存访问模式
  - 消除不必要的中间张量

CUDA Graph 的作用：
  - 消除 kernel launch 开销
  - 将所有 kernel 打包为一次提交

两者结合：
  torch.compile 先减少 kernel 数量（425 → ~100）
  CUDA Graph 再消除剩余 kernel 的 launch 开销
  → 双重加速！
```

在 nanovllm 的 Sampler 中可以看到 `@torch.compile` 的使用：

```python
# nanovllm/layers/sampler.py
class Sampler(nn.Module):
    @torch.compile
    def forward(self, logits, temperatures):
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))
        probs = torch.softmax(logits, dim=-1)
        sample_tokens = probs.div_(
            torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
        ).argmax(dim=-1)
        return sample_tokens
```

## 9.9 Hands-on Demo：对比 Eager vs CUDA Graph 性能

创建以下脚本 `demo_cuda_graph.py`：

```python
"""对比 Eager Mode 和 CUDA Graph 的性能差异"""
import time
from nanovllm import LLM, SamplingParams

prompts = [
    "人工智能的未来发展方向",
    "量子计算的基本原理是",
    "深度学习在医疗领域的应用包括",
    "自动驾驶技术的核心挑战有",
]

# 测试 1：Eager Mode（禁用 CUDA Graph）
print("=" * 60)
print("测试 1：Eager Mode (enforce_eager=True)")
print("=" * 60)
llm_eager = LLM("Qwen/Qwen3-0.6B", enforce_eager=True)
params = SamplingParams(temperature=0.7, max_tokens=100)

start = time.perf_counter()
outputs_eager = llm_eager.generate(prompts, params)
elapsed_eager = time.perf_counter() - start

total_tokens = sum(len(llm_eager.tokenizer.encode(o['text'])) for o in outputs_eager)
print(f"总耗时: {elapsed_eager:.2f}s")
print(f"生成 tokens: {total_tokens}")
print(f"吞吐量: {total_tokens / elapsed_eager:.1f} tokens/s")

# 测试 2：CUDA Graph Mode（默认）
print("\n" + "=" * 60)
print("测试 2：CUDA Graph Mode (enforce_eager=False)")
print("=" * 60)
llm_graph = LLM("Qwen/Qwen3-0.6B", enforce_eager=False)

start = time.perf_counter()
outputs_graph = llm_graph.generate(prompts, params)
elapsed_graph = time.perf_counter() - start

total_tokens = sum(len(llm_graph.tokenizer.encode(o['text'])) for o in outputs_graph)
print(f"总耗时: {elapsed_graph:.2f}s")
print(f"生成 tokens: {total_tokens}")
print(f"吞吐量: {total_tokens / elapsed_graph:.1f} tokens/s")

# 对比
print("\n" + "=" * 60)
print("性能对比")
print("=" * 60)
speedup = elapsed_eager / elapsed_graph
print(f"CUDA Graph 加速比: {speedup:.2f}x")
print(f"Eager 耗时:      {elapsed_eager:.2f}s")
print(f"CUDA Graph 耗时: {elapsed_graph:.2f}s")
print(f"节省时间:         {elapsed_eager - elapsed_graph:.2f}s ({(1-1/speedup)*100:.0f}%)")
```

### 预期输出

```
============================================================
测试 1：Eager Mode (enforce_eager=True)
============================================================
总耗时: 8.50s
生成 tokens: 400
吞吐量: 47.1 tokens/s

============================================================
测试 2：CUDA Graph Mode (enforce_eager=False)
============================================================
总耗时: 4.20s
生成 tokens: 400
吞吐量: 95.2 tokens/s

============================================================
性能对比
============================================================
CUDA Graph 加速比: 2.02x
Eager 耗时:      8.50s
CUDA Graph 耗时: 4.20s
节省时间:         4.30s (50%)
```

## 9.10 深入学习资源

| 主题 | 资源 | 说明 |
|:----:|:----:|:----:|
| CUDA Graph 官方文档 | [NVIDIA CUDA Graph](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs) | CUDA Graph 的完整 API 文档 |
| PyTorch CUDA Graph | [PyTorch CUDA Graph Tutorial](https://pytorch.org/docs/stable/notes/cuda.html#cuda-graphs) | PyTorch 中使用 CUDA Graph 的教程 |
| torch.compile | [PyTorch 2.0 Compiler](https://pytorch.org/docs/stable/torch.compiler.html) | torch.compile 的原理和使用 |
| GPU 架构 | [NVIDIA GPU Architecture](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) | 理解 HBM、SRAM 等内存层次 |

## 9.11 本章小结

CUDA Graph 是 Decode 阶段的关键优化，核心要点：

- **问题**：Decode 阶段每步只处理 1 个 token，GPU 计算量小，但 kernel launch 开销占比高达 90%+
- **解决方案**：将所有 GPU 操作录制为一个 graph，重放时一次性提交，消除逐个 launch 的开销
- **nanovllm 实现**：
  - 为不同 batch size 预捕获多个 graph
  - 运行时向上取整到最近的已捕获 size
  - 通过 `enforce_eager` 参数控制开关
- **限制**：不支持动态形状和动态控制流，只适用于 Decode 阶段
- **效果**：Decode 延迟降低 50%+，吞吐量提升 2 倍+
- **与 torch.compile 协同**：compile 减少 kernel 数量，CUDA Graph 消除 launch 开销，双重加速

下一章，我们将学习如何利用**张量并行**将模型分布到多个 GPU 上，突破单卡显存限制。

---

[⬅️ 上一章：FlashAttention 与 Triton Kernel](./08-flash-attention.md) | [📖 目录](../README.md) | [➡️ 下一章：张量并行](./10-tensor-parallel.md)
