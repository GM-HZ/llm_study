# 第12章 性能调优与 Benchmark 实战：从理论到实践

## 学习主题

本章将带你深入了解 LLM 推理系统的性能优化，从理论指标到实战调优，全面掌握如何让 nanovllm 在生产环境中发挥最佳性能。我们将学习：

- **LLM 推理的关键性能指标**：理解 TTFT、TPOT、Throughput 等核心指标的含义和影响因素
- **如何使用 nanovllm 的 bench.py 进行性能测试**：通过实际代码解析，掌握性能测试的方法论
- **调优参数的最佳实践**：针对不同场景选择最优的配置参数

## 关键性能指标

在 LLM 推理系统中，我们需要关注以下核心性能指标：

### 1. TTFT（Time To First Token）

**定义**：从用户发起请求到系统返回第一个 token 的时间延迟。

**影响因素**：
- 主要由 **Prefill 阶段**决定
- 输入 prompt 的长度
- Prefill 的批处理大小
- GPU 的计算能力

**优化方向**：
- 使用 CUDA Graph 加速 Prefill
- 合理设置 `max_num_batched_tokens`
- 优化 attention 算法（如 Flash Attention）

### 2. TPOT（Time Per Output Token）

**定义**：生成每个输出 token 的平均延迟。

**影响因素**：
- 主要由 **Decode 阶段**决定
- KV Cache 的访问效率
- Decode 的 batch size
- 采样策略的复杂度

**优化方向**：
- 增大 `max_num_seqs` 以提高 batch size
- 优化 KV Cache 的内存布局
- 使用高效的采样算法

### 3. Throughput（吞吐量）

**定义**：系统每秒处理的 token 数量（tokens/second）。

**影响因素**：
- 整体系统的处理能力
- 批处理效率
- GPU 利用率

**优化方向**：
- 最大化 GPU 利用率
- 合理调整批处理参数
- 减少内存碎片

### 4. Latency（端到端延迟）

**定义**：从请求发起到完成所有输出生成的总时间。

**影响因素**：
- TTFT + TPOT × 输出长度
- 调度器的排队时间
- 网络传输延迟

**优化方向**：
- 降低 TTFT 和 TPOT
- 优化调度策略
- 减少不必要的等待

### 性能指标对比表

| 指标 | 含义 | 主要影响因素 | 优化方向 | 适用场景 |
|------|------|-------------|----------|----------|
| **TTFT** | 首个 token 延迟 | Prefill 阶段、输入长度 | CUDA Graph、Flash Attention | 在线对话、实时交互 |
| **TPOT** | 单 token 延迟 | Decode 阶段、batch size | 增大 batch、优化 KV Cache | 流式生成、长文本 |
| **Throughput** | 吞吐量 | GPU 利用率、批处理 | 最大化 GPU 利用率 | 离线批处理、高并发 |
| **Latency** | 端到端延迟 | TTFT + TPOT × 输出长度 | 综合优化所有指标 | 对延迟敏感的场景 |

## bench.py 源码解析

让我们深入分析 nanovllm 的 benchmark 脚本，理解性能测试的核心逻辑。

### 完整代码结构

```python
import os
import time
from random import randint, seed
from nanovllm import LLM, SamplingParams

def main():
    seed(0)  # 固定随机种子，确保结果可复现
    
    # 测试参数配置
    num_seqs = 256              # 并发请求数
    max_input_len = 1024        # 最大输入长度
    max_ouput_len = 1024        # 最大输出长度
    
    # 初始化 LLM 引擎
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    llm = LLM(path, enforce_eager=False, max_model_len=4096)
    
    # 构造测试请求：随机生成 prompt token IDs
    prompt_token_ids = [
        [randint(0, 10000) for _ in range(randint(100, max_input_len))] 
        for _ in range(num_seqs)
    ]
    
    # 构造采样参数
    sampling_params = [
        SamplingParams(
            temperature=0.6, 
            ignore_eos=True,  # 关键：忽略 EOS token
            max_tokens=randint(100, max_ouput_len)
        ) 
        for _ in range(num_seqs)
    ]
    
    # 预热：先运行一次请求，避免冷启动影响测试结果
    llm.generate(["Benchmark: "], SamplingParams())
    
    # 正式测试：记录开始时间
    t = time.time()
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    t = (time.time() - t)  # 计算总耗时
    
    # 计算吞吐量
    total_tokens = sum(sp.max_tokens for sp in sampling_params)
    throughput = total_tokens / t
    
    # 输出结果
    print(f"Total: {total_tokens}tok, Time: {t:.2f}s, Throughput: {throughput:.2f}tok/s")

if __name__ == "__main__":
    main()
```

### 核心逻辑解析

#### 1. 如何构造测试请求

bench.py 使用**随机生成的 token IDs** 来模拟真实请求：

```python
prompt_token_ids = [
    [randint(0, 10000) for _ in range(randint(100, max_input_len))] 
    for _ in range(num_seqs)
]
```

- **输入长度随机化**：每个请求的输入长度在 100 到 `max_input_len` 之间随机
- **Token IDs 随机化**：使用 0-10000 范围内的随机 token ID
- **并发请求数**：`num_seqs` 控制并发级别

这种设计能够模拟真实场景中请求的多样性，避免因固定输入导致的性能偏差。

#### 2. 如何测量吞吐量

吞吐量的计算公式非常简单直观：

```python
total_tokens = sum(sp.max_tokens for sp in sampling_params)
throughput = total_tokens / t
```

- **total_tokens**：所有请求生成的输出 token 总数
- **t**：实际运行时间（秒）
- **throughput**：每秒处理的 token 数量

#### 3. ignore_eos=True 的作用

这是 benchmark 脚本中的一个关键参数：

```python
SamplingParams(ignore_eos=True, max_tokens=randint(100, max_ouput_len))
```

**作用**：
- **强制生成固定长度的输出**：即使模型生成了 EOS（End of Sequence）token，也不会停止
- **确保测试公平性**：所有请求都生成相同数量的 token，便于性能对比
- **避免早期终止**：防止某些请求因生成 EOS 而提前结束，影响吞吐量计算

**原理**：
- 在正常推理中，模型生成 EOS token 后会停止生成
- 设置 `ignore_eos=True` 后，采样器会忽略 EOS token，继续生成直到达到 `max_tokens`
- 这确保了每个请求都生成精确的 `max_tokens` 个输出 token

#### 4. 预热的重要性

```python
llm.generate(["Benchmark: "], SamplingParams())
```

在正式测试前运行一次请求，目的是：
- **避免冷启动影响**：CUDA Graph 的编译、内存分配等初始化操作
- **预热 GPU**：让 GPU 达到稳定工作状态
- **确保结果准确**：排除初始化开销，测量的是稳定状态下的性能

## 关键调优参数

nanovllm 提供了多个关键配置参数，通过 `config.py` 进行管理。理解这些参数的作用是性能调优的基础。

### 1. gpu_memory_utilization（默认 0.9）

**定义**：控制 KV Cache 可用的 GPU 显存比例。

**作用机制**：
- nanovllm 会预留部分显存用于模型权重和中间计算结果
- 剩余显存用于 KV Cache，支持更多并发请求
- 计算公式：`KV Cache 显存 = 总显存 × gpu_memory_utilization - 模型权重显存`

**调优建议**：
- **生产环境**：0.85-0.90，在稳定性和性能之间平衡
- **开发调试**：0.80-0.85，留出更多显存用于调试工具
- **极端场景**：
  - 设太高（>0.95）：可能导致 OOM（Out of Memory）
  - 设太低（<0.80）：浪费显存，降低并发能力

**示例**：
```python
config = Config(
    model="~/models/Qwen3-0.6B",
    gpu_memory_utilization=0.85  # 生产环境推荐值
)
```

### 2. max_num_batched_tokens（默认 16384）

**定义**：单次调度中允许的最大 token 数量。

**作用机制**：
- 限制 Prefill 阶段的批处理大小
- 调度器会确保每次调度的总 token 数不超过此值
- 影响内存占用和计算效率

**调优建议**：
- **低延迟场景**：较小的值（4096-8192），减少单次 Prefill 的计算量
- **高吞吐场景**：较大的值（16384-32768），提高批处理效率
- **长文本场景**：需要足够大以容纳长输入

**权衡**：
- 设太大：增加 TTFT，单次 Prefill 耗时更长
- 设太小：降低吞吐量，无法充分利用 GPU

### 3. max_num_seqs（默认 512）

**定义**：最大并发请求数。

**作用机制**：
- 限制同时处理的请求数量
- 影响 Decode 阶段的 batch size
- 受限于 GPU 显存（每个请求需要独立的 KV Cache）

**调优建议**：
- **在线服务**：较小的值（64-256），优先保证低延迟
- **离线批处理**：较大的值（512-1024），最大化吞吐量
- **显存受限**：根据 `gpu_memory_utilization` 调整

**计算参考**：
```
max_num_seqs ≈ (GPU 显存 × gpu_memory_utilization) / (单个请求的 KV Cache 大小)
```

### 4. kvcache_block_size（默认 256）

**定义**：KV Cache 物理块的大小（token 数）。

**作用机制**：
- KV Cache 以块为单位分配和管理
- 影响显存碎片率和 Prefix Caching 效率
- 必须是 256 的倍数

**调优建议**：
- **默认值（256）**：适用于大多数场景
- **短文本场景**：可以设为 128，减少浪费
- **长文本场景**：保持 256 或更大

**影响**：
- 块太大：显存浪费，碎片率高
- 块太小：管理开销增加

### 5. enforce_eager（默认 False）

**定义**：是否禁用 CUDA Graph，使用 eager 模式执行。

**作用机制**：
- CUDA Graph：预先记录和执行计算图，减少 kernel 启动开销
- Eager 模式：逐个执行操作，便于调试

**调优建议**：
- **生产环境**：False（启用 CUDA Graph），提升性能
- **开发调试**：True（禁用 CUDA Graph），便于调试
- **性能测试**：False，确保测试结果反映真实性能

**性能影响**：
- 禁用 CUDA Graph 可能导致性能下降 20%-40%

### 6. tensor_parallel_size（默认 1）

**定义**：多 GPU 并行度，用于张量并行。

**作用机制**：
- 将模型权重和计算分布到多个 GPU
- 支持运行更大的模型

**调优建议**：
- **单 GPU**：1
- **大模型**：2、4、8，根据模型大小和 GPU 数量
- **性能考虑**：张量并行会引入通信开销

## 性能调优最佳实践

根据不同的应用场景，我们需要选择不同的调优策略。以下是针对常见场景的配置建议：

### 场景配置对比表

| 场景 | 特点 | 推荐配置 | 核心优化目标 |
|------|------|----------|-------------|
| **低延迟在线服务** | 实时对话、交互式应用 | <br>• `max_num_seqs`: 64-128<br>• `max_num_batched_tokens`: 4096-8192<br>• `gpu_memory_utilization`: 0.85<br>• `enforce_eager`: False | 最小化 TTFT 和 TPOT |
| **高吞吐离线处理** | 批量生成、后台任务 | <br>• `max_num_seqs`: 512-1024<br>• `max_num_batched_tokens`: 16384-32768<br>• `gpu_memory_utilization`: 0.90<br>• `enforce_eager`: False | 最大化 Throughput |
| **长文本生成** | 文档生成、代码补全 | <br>• `max_num_seqs`: 128-256<br>• `max_num_batched_tokens`: 8192-16384<br>• `gpu_memory_utilization`: 0.90-0.95<br>• `kvcache_block_size`: 256 | 支持长上下文，平衡延迟和吞吐 |
| **多轮对话** | 聊天机器人、客服系统 | <br>• `max_num_seqs`: 256-512<br>• `max_num_batched_tokens`: 8192<br>• `gpu_memory_utilization`: 0.85-0.90<br>• **启用 Prefix Caching** | 重用历史对话，降低重复计算 |

### 配置示例

#### 低延迟在线服务配置
```python
from nanovllm import LLM

llm = LLM(
    model="~/models/Qwen3-0.6B",
    max_num_seqs=128,              # 限制并发
    max_num_batched_tokens=8192,   # 适中批处理
    gpu_memory_utilization=0.85,   # 保守显存使用
    enforce_eager=False            # 启用 CUDA Graph
)
```

#### 高吞吐离线处理配置
```python
from nanovllm import LLM

llm = LLM(
    model="~/models/Qwen3-0.6B",
    max_num_seqs=1024,             # 高并发
    max_num_batched_tokens=32768,  # 大批处理
    gpu_memory_utilization=0.90,   # 最大化显存利用
    enforce_eager=False            # 启用 CUDA Graph
)
```

## Hands-on Demo

让我们通过实际操作来掌握性能调优的技巧。

### 1. 运行基准测试

首先运行默认配置的 benchmark：

```bash
cd /Users/gongmeng/dev/code/nano-vllm
python bench.py
```

预期输出：
```
Total: 131072tok, Time: 12.34s, Throughput: 10622.34tok/s
```

### 2. 修改参数观察性能变化

#### 测试低延迟配置

创建 `bench_low_latency.py`：

```python
import os
import time
from random import randint, seed
from nanovllm import LLM, SamplingParams

def main():
    seed(0)
    num_seqs = 64              # 减少并发
    max_input_len = 512        # 减少输入长度
    max_ouput_len = 512        # 减少输出长度

    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    llm = LLM(
        path, 
        enforce_eager=False, 
        max_model_len=4096,
        max_num_seqs=64,           # 低并发
        max_num_batched_tokens=4096,  # 小批处理
        gpu_memory_utilization=0.85
    )

    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(50, max_input_len))] for _ in range(num_seqs)]
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(50, max_ouput_len)) for _ in range(num_seqs)]

    llm.generate(["Benchmark: "], SamplingParams())
    t = time.time()
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    t = (time.time() - t)
    total_tokens = sum(sp.max_tokens for sp in sampling_params)
    throughput = total_tokens / t
    print(f"Low Latency Config - Total: {total_tokens}tok, Time: {t:.2f}s, Throughput: {throughput:.2f}tok/s")

if __name__ == "__main__":
    main()
```

运行测试：
```bash
python bench_low_latency.py
```

#### 测试高吞吐配置

创建 `bench_high_throughput.py`：

```python
import os
import time
from random import randint, seed
from nanovllm import LLM, SamplingParams

def main():
    seed(0)
    num_seqs = 512             # 高并发
    max_input_len = 1024
    max_ouput_len = 1024

    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    llm = LLM(
        path, 
        enforce_eager=False, 
        max_model_len=4096,
        max_num_seqs=512,          # 高并发
        max_num_batched_tokens=32768,  # 大批处理
        gpu_memory_utilization=0.90
    )

    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(100, max_input_len))] for _ in range(num_seqs)]
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, max_ouput_len)) for _ in range(num_seqs)]

    llm.generate(["Benchmark: "], SamplingParams())
    t = time.time()
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    t = (time.time() - t)
    total_tokens = sum(sp.max_tokens for sp in sampling_params)
    throughput = total_tokens / t
    print(f"High Throughput Config - Total: {total_tokens}tok, Time: {t:.2f}s, Throughput: {throughput:.2f}tok/s")

if __name__ == "__main__":
    main()
```

运行测试：
```bash
python bench_high_throughput.py
```

#### 对比禁用 CUDA Graph 的性能

创建 `bench_eager.py`：

```python
import os
import time
from random import randint, seed
from nanovllm import LLM, SamplingParams

def main():
    seed(0)
    num_seqs = 256
    max_input_len = 1024
    max_ouput_len = 1024

    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    llm = LLM(
        path, 
        enforce_eager=True,   # 禁用 CUDA Graph
        max_model_len=4096
    )

    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(100, max_input_len))] for _ in range(num_seqs)]
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, max_ouput_len)) for _ in range(num_seqs)]

    llm.generate(["Benchmark: "], SamplingParams())
    t = time.time()
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    t = (time.time() - t)
    total_tokens = sum(sp.max_tokens for sp in sampling_params)
    throughput = total_tokens / t
    print(f"Eager Mode - Total: {total_tokens}tok, Time: {t:.2f}s, Throughput: {throughput:.2f}tok/s")

if __name__ == "__main__":
    main()
```

运行测试：
```bash
python bench_eager.py
```

### 3. 创建自定义 Benchmark 脚本

创建一个更完善的 benchmark 脚本，支持多组配置对比：

```python
import os
import time
from random import randint, seed
from nanovllm import LLM, SamplingParams
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class BenchmarkConfig:
    name: str
    num_seqs: int
    max_input_len: int
    max_output_len: int
    llm_config: Dict[str, Any]

def run_benchmark(config: BenchmarkConfig):
    seed(0)
    
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    llm = LLM(path, **config.llm_config)
    
    prompt_token_ids = [
        [randint(0, 10000) for _ in range(randint(100, config.max_input_len))] 
        for _ in range(config.num_seqs)
    ]
    sampling_params = [
        SamplingParams(
            temperature=0.6, 
            ignore_eos=True, 
            max_tokens=randint(100, config.max_output_len)
        ) 
        for _ in range(config.num_seqs)
    ]
    
    # 预热
    llm.generate(["Benchmark: "], SamplingParams())
    
    # 测试
    t = time.time()
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    elapsed = time.time() - t
    
    total_tokens = sum(sp.max_tokens for sp in sampling_params)
    throughput = total_tokens / elapsed
    
    print(f"{config.name}:")
    print(f"  Total: {total_tokens}tok, Time: {elapsed:.2f}s, Throughput: {throughput:.2f}tok/s")
    print(f"  Config: {config.llm_config}")
    print()
    
    return throughput

def main():
    configs = [
        BenchmarkConfig(
            name="Default",
            num_seqs=256,
            max_input_len=1024,
            max_output_len=1024,
            llm_config={}
        ),
        BenchmarkConfig(
            name="Low Latency",
            num_seqs=64,
            max_input_len=512,
            max_output_len=512,
            llm_config={
                "max_num_seqs": 64,
                "max_num_batched_tokens": 4096,
                "gpu_memory_utilization": 0.85
            }
        ),
        BenchmarkConfig(
            name="High Throughput",
            num_seqs=512,
            max_input_len=1024,
            max_output_len=1024,
            llm_config={
                "max_num_seqs": 512,
                "max_num_batched_tokens": 32768,
                "gpu_memory_utilization": 0.90
            }
        ),
    ]
    
    print("=" * 60)
    print("Benchmark Results")
    print("=" * 60)
    
    results = {}
    for config in configs:
        results[config.name] = run_benchmark(config)
    
    print("=" * 60)
    print("Summary")
    print("=" * 60)
    for name, throughput in results.items():
        print(f"{name}: {throughput:.2f} tok/s")

if __name__ == "__main__":
    main()
```

运行自定义 benchmark：
```bash
python bench_custom.py
```

## 全书总结

恭喜你完成了 nanovllm 教程的全部 12 章学习！让我们回顾一下整个知识体系。

### 12 章核心要点回顾

**第1章 - LLM 推理概述**：介绍了 LLM 推理的基本概念、挑战和优化方向，建立了对推理系统的整体认知。

**第2章 - 自回归生成**：深入讲解了 Transformer 的自回归生成机制，理解了为什么 LLM 需要逐个生成 token。

**第3章 - Tokenizer 和采样**：学习了文本到 token 的转换过程，以及温度、top-k、top-p 等采样策略。

**第4章 - KV Cache**：掌握了 KV Cache 的核心原理，理解了如何通过缓存中间结果避免重复计算。

**第5章 - Prefill 和 Decode**：区分了推理的两个阶段，理解了它们的不同特性和优化方向。

**第6章 - Paged Attention**：学习了 vLLM 的核心创新，理解了如何通过分页内存管理解决显存碎片问题。

**第7章 - 调度器**：掌握了请求调度、批处理和连续批处理的核心逻辑，理解了如何高效管理并发请求。

**第8章 - Flash Attention**：深入了解了 attention 计算的优化技术，理解了如何通过 IO 感知的计算提升性能。

**第9章 - 模型架构**：学习了 Qwen3 等现代 LLM 的架构设计，理解了模型结构对推理性能的影响。

**第10章 - 采样器**：掌握了采样算法的实现细节，理解了如何高效地生成下一个 token。

**第11章 - 完整数据流**：串联了所有组件，理解了从用户输入到模型输出的完整链路。

**第12章 - 性能调优**：学会了如何通过 benchmark 测试和参数调优，让系统在生产环境中发挥最佳性能。

### nanovllm 完整数据流图

```
用户请求
   ↓
[LLM.generate()]
   ↓
[Scheduler.add_request()]
   ↓
[Scheduler.schedule()]
   ├─ 选择等待中的请求
   ├─ 构造 Prefill Batch
   └─ 构造 Decode Batch
   ↓
[ModelRunner.execute_model()]
   ├─ Prefill 阶段
   │  ├─ Embedding Lookup
   │  ├─ Transformer Layers
   │  │  ├─ RMSNorm
   │  │  ├─ QKV Projection
   │  │  ├─ Paged Attention (Flash Attention)
   │  │  ├─ O Projection
   │  │  └─ MLP
   │  └─ 生成 KV Cache
   │
   └─ Decode 阶段
      ├─ 从 KV Cache 读取历史
      ├─ Embedding Lookup
      ├─ Transformer Layers
      │  └─ (同上，但使用 KV Cache)
      └─ 更新 KV Cache
   ↓
[Sampler.sample()]
   ├─ 计算 Logits
   ├─ 应用温度
   ├─ Top-K / Top-P 过滤
   └─ 采样下一个 token
   ↓
[Sequence.update()]
   ├─ 更新输出序列
   ├─ 检查是否完成
   └─ 释放或保留 KV Cache
   ↓
返回生成结果
```

### 进阶学习路线

完成本教程后，你可以继续深入学习以下内容：

#### 1. vLLM 源码深度剖析
- **官方文档**：https://docs.vllm.ai/
- **GitHub 仓库**：https://github.com/vllm-project/vllm
- **重点关注**：
  - 更高级的调度策略（如 Chunked Prefill）
  - Speculative Decoding（投机解码）
  - Multi-LoRA Serving

#### 2. SGLang
- **特点**：结构化生成语言，支持复杂的生成约束
- **GitHub**：https://github.com/sgl-project/sglang
- **学习重点**：
  - Radix Attention
  - 有限状态机（FSM）引导生成
  - 高性能推理框架设计

#### 3. TensorRT-LLM
- **特点**：NVIDIA 官方优化库，极致性能
- **文档**：https://nvidia.github.io/TensorRT-LLM/
- **学习重点**：
  - TensorRT 优化技术
  - FP8/INT4 量化
  - Inflight Batching

#### 4. LLM 推理优化综述
- **论文**：《Efficient Large-Scale Language Model Inference on GPUs》
- **论文**：《vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention》
- **论文**：《FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness》

### 推荐开源项目和社区资源

#### 开源项目
- **vLLM**：https://github.com/vllm-project/vllm
- **SGLang**：https://github.com/sgl-project/sglang
- **TensorRT-LLM**：https://github.com/NVIDIA/TensorRT-LLM
- **TGI (Text Generation Inference)**：https://github.com/huggingface/text-generation-inference
- **LM Sys**：https://github.com/lm-sys/FastChat

#### 社区资源
- **Hugging Face**：https://huggingface.co/
- **Papers with Code**：https://paperswithcode.com/
- **arXiv**：https://arxiv.org/list/cs.CL/recent
- **Reddit r/LocalLLaMA**：https://www.reddit.com/r/LocalLLaMA/

### 深入学习链接

- **vLLM Benchmark 文档**：https://docs.vllm.ai/en/latest/serving/benchmarks.html
- **LLM 推理优化综述论文**：https://arxiv.org/abs/2310.06817
- **Flash Attention 论文**：https://arxiv.org/abs/2205.14135
- **PagedAttention 论文**：https://arxiv.org/abs/2309.06180

---

[⬅️ 上一章：模型架构与权重加载](./11-model-architecture.md) | [📖 目录](../README.md)
