# 第1章 LLM 推理全景：从训练到服务

## 学习主题介绍

欢迎来到 Nano-vLLM 教程！作为一名熟悉 Transformer 架构的 Java 工程师，你可能已经了解了注意力机制、多头注意力等核心概念。但如何将这些模型高效地部署到生产环境，实现高并发、低延迟的推理服务，是另一个完全不同的挑战。

本教程将通过 Nano-vLLM——一个精简版 vLLM 实现，带你深入理解 LLM 推理系统的核心原理。Nano-vLLM 保留了 vLLM 的关键设计（如 PagedAttention、KV Cache 管理），但代码量仅约 2000 行，非常适合学习。

通过本教程，你将学会：
- 理解 LLM 推理面临的性能挑战
- 掌握 vLLM 的核心架构设计
- 阅读和修改 Nano-vLLM 源码
- 优化推理系统的性能

## LLM 推理面临的三大挑战

### 1. 计算密集（Compute-Intensive）

**挑战**：LLM 的前向传播涉及大量矩阵乘法运算，计算量巨大。

**Java 类比**：想象一个 Java 应用中有一个 `MatrixMultiplicationService`，每次请求都需要执行 70B 参数的矩阵乘法。这相当于在 JVM 中同时运行数千个 `Stream.parallel()` 操作，每个操作都涉及 4096×4096 的矩阵运算。即使使用 GPU 加速，单次推理仍需数百毫秒。

**影响**：高延迟导致用户体验差，无法满足实时对话需求。

### 2. 内存密集（Memory-Intensive）

**挑战**：70B 参数的模型需要约 140GB 显存，加上 KV Cache，内存需求更大。

**Java 类比**：这就像在 Java 中加载一个 140GB 的 `HashMap<String, Object>`，并且每个请求都需要动态分配额外的内存来存储中间状态。如果使用传统的 JVM 堆内存管理，很快就会遇到 `OutOfMemoryError`。

**Nano-vLLM 的解决方案**：使用 PagedAttention 技术，将 KV Cache 分页管理，类似操作系统的虚拟内存机制，提高内存利用率。

### 3. 自回归特性（Autoregressive Nature）

**挑战**：LLM 逐词生成，每个词的生成都依赖于之前所有词，无法并行化。

**Java 类比**：这就像一个递归算法：

```java
String generate(String prompt, int maxTokens) {
    if (prompt.length() >= maxTokens) return prompt;
    String nextToken = predictNext(prompt);  // 依赖之前的所有内容
    return generate(prompt + nextToken, maxTokens);  // 串行执行
}
```

每个 `predictNext()` 调用都需要完整的前向传播，无法像传统 Web 服务那样批量处理请求。

**影响**：吞吐量受限，难以服务大量并发用户。

## Nano-vLLM 架构总览

Nano-vLLM 采用分层架构，各组件协同工作实现高效推理。下面用 Java 概念类比：

```
┌─────────────────────────────────────────────────────────────┐
│                        LLM (Controller)                      │
│  用户接口层，提供 generate() 方法，类似 Spring @RestController │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│                    LLMEngine (Service)                       │
│  核心服务层，协调各组件，类似 Spring @Service                 │
│  - 创建 Scheduler、ModelRunner、Tokenizer                     │
│  - 实现 generate() 的主循环逻辑                              │
└──┬─────────────────┬─────────────────┬──────────────────────┘
   │                 │                 │
┌──▼──────────┐  ┌───▼────────────┐  ┌─▼──────────────────────┐
│ Scheduler   │  │  ModelRunner   │  │   BlockManager         │
│ (调度器)    │  │  (模型执行器)  │  │   (内存管理器)         │
│ 类似        │  │  类似          │  │   类似                 │
│ ThreadPool  │  │  Worker线程    │  │   DirectByteBuffer     │
│ Executor    │  │  执行任务      │  │   管理器               │
└─────────────┘  └────────────────┘  └───────────────────────┘
```

### 组件详解（Java 类比）

- **LLM（Controller 层）**
  - 职责：提供简洁的 API 接口
  - Java 类比：`@RestController`，接收用户请求，委托给 Service 层处理
  - 源码：`nanovllm/llm.py`
  ```python
  class LLM(LLMEngine):
      pass  # 简单继承，暴露用户友好的接口
  ```

- **LLMEngine（Service 层）**
  - 职责：协调整个推理流程
  - Java 类比：`@Service`，管理生命周期，协调各组件
  - 源码：`nanovllm/engine/llm_engine.py`
  - 初始化时创建关键组件：
  ```python
  def __init__(self, model, **kwargs):
      config = Config(model, **config_kwargs)
      self.model_runner = ModelRunner(config, 0, self.events)
      self.tokenizer = AutoTokenizer.from_pretrained(config.model)
      self.scheduler = Scheduler(config)
  ```

- **Scheduler（调度器）**
  - 职责：管理请求队列，决定哪些请求可以执行
  - Java 类比：`ThreadPoolExecutor`，管理任务队列和线程调度
  - 源码：`nanovllm/engine/scheduler.py`

- **ModelRunner（模型执行器）**
  - 职责：执行实际的模型推理
  - Java 类比：Worker 线程，执行计算密集型任务
  - 源码：`nanovllm/engine/model_runner.py`

- **BlockManager（内存管理器）**
  - 职责：管理 KV Cache 的内存分配
  - Java 类比：`DirectByteBuffer` 管理器，高效管理堆外内存
  - 源码：`nanovllm/engine/block_manager.py`

## 核心源码文件列表和职责说明

| 文件路径 | 职责 | Java 类比 |
|---------|------|----------|
| `nanovllm/llm.py` | 用户接口层 | `@RestController` |
| `nanovllm/engine/llm_engine.py` | 核心引擎，协调各组件 | `@Service` |
| `nanovllm/engine/scheduler.py` | 请求调度和序列管理 | `ThreadPoolExecutor` |
| `nanovllm/engine/model_runner.py` | 模型前向传播执行 | Worker 线程 |
| `nanovllm/engine/block_manager.py` | KV Cache 内存管理 | `DirectByteBuffer` 管理器 |
| `nanovllm/engine/sequence.py` | 序列状态管理 | 请求对象 |
| `nanovllm/config.py` | 配置管理 | `application.yml` |
| `nanovllm/sampling_params.py` | 采样参数 | 请求 DTO |
| `nanovllm/layers/` | 模型层实现 | 业务逻辑层 |

### 配置参数详解

`Config` dataclass 定义了系统的关键参数：

```python
@dataclass
class Config:
    model: str                              # 模型路径
    max_num_batched_tokens: int = 16384     # 批处理最大 token 数
    max_num_seqs: int = 512                 # 最大并发序列数
    max_model_len: int = 4096               # 模型最大长度
    gpu_memory_utilization: float = 0.9     # GPU 内存利用率
    tensor_parallel_size: int = 1           # 张量并行度
    enforce_eager: bool = False             # 是否强制使用 eager 模式
    kvcache_block_size: int = 256           # KV Cache 块大小
```

这些参数类似 Spring Boot 的 `application.properties`，决定了系统的性能和行为。

## Hands-on Demo：快速开始

### 步骤 1：安装依赖

```bash
# 克隆仓库
git clone https://github.com/your-repo/nano-vllm.git
cd study/nano-vllm

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install -e .
```

### 步骤 2：下载模型

```bash
# 使用 HuggingFace 下载 Qwen3-0.6B 模型
# 确保已安装 huggingface-cli
pip install huggingface_hub

# 下载模型到 ~/huggingface/Qwen3-0.6B/
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct \
  --local-dir ~/huggingface/Qwen3-0.6B/
```

**注意**：Qwen3-0.6B 是一个约 6 亿参数的小型模型，适合在单张 GPU 上运行。生产环境通常使用 7B、70B 等更大模型。

### 步骤 3：运行示例

创建 `demo.py`：

```python
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer

# 初始化模型
model_path = "~/huggingface/Qwen3-0.6B/"
llm = LLM(model_path, enforce_eager=True, tensor_parallel_size=1)

# 配置采样参数
sampling_params = SamplingParams(
    temperature=0.6,      # 控制随机性，0.0 表示确定性生成
    max_tokens=256        # 最大生成 token 数
)

# 准备提示词
prompts = [
    "请用中文介绍你自己",
    "列出100以内的所有质数",
]

# 应用聊天模板（类似 Java 的模板引擎）
tokenizer = AutoTokenizer.from_pretrained(model_path)
prompts = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    for prompt in prompts
]

# 执行推理
outputs = llm.generate(prompts, sampling_params)

# 打印结果
for prompt, output in zip(prompts, outputs):
    print(f"\nPrompt: {prompt}")
    print(f"Completion: {output['text']}")
```

运行示例：

```bash
python demo.py
```

**预期输出**：

```
Generating: 100%|████████████| 2/2 [00:05<00:00,  2.50s/it, Prefill=1200tok/s, Decode=45tok/s]

Prompt: <|im_start|>user
请用中文介绍你自己<|im_end|>
<|im_start|>assistant
Completion: 我是一个基于Qwen架构的大型语言模型，由阿里云开发。我能够理解和生成自然语言文本，回答问题，提供信息和建议...

Prompt: <|im_start|>user
列出100以内的所有质数<|im_end|>
<|im_start|>assistant
Completion: 100以内的质数有：2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97。
```

### 性能指标说明

运行时会显示两个关键指标：

- **Prefill（预填充）**：处理输入 prompt 的速度，单位为 tokens/秒
  - Java 类比：类似批量处理请求的吞吐量
  - 典型值：1000-5000 tok/s

- **Decode（解码）**：生成输出 token 的速度，单位为 tokens/秒
  - Java 类比：类似流式处理的速度
  - 典型值：30-100 tok/s（受自回归特性限制）

### 故障排查

**问题 1：CUDA Out of Memory**

```bash
# 减小 batch size 或 max_model_len
llm = LLM(model_path, max_num_seqs=128, max_model_len=2048)
```

**问题 2：推理速度慢**

```bash
# 启用 CUDA 图优化（默认）
llm = LLM(model_path, enforce_eager=False)
```

**问题 3：多 GPU 加速**

```bash
# 使用张量并行
llm = LLM(model_path, tensor_parallel_size=4)
```

## 深入学习链接

### 核心论文

1. **vLLM 原论文**：[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
   - 重点阅读：PagedAttention 机制、Continuous Batching

2. **Transformer 原论文**：[Attention Is All You Need](https://arxiv.org/abs/1706.03762)
   - 重点阅读：自注意力机制、多头注意力

3. **GPT 系列**：
   - [GPT-3](https://arxiv.org/abs/2005.14165)：理解大规模语言模型
   - [GPT-4](https://arxiv.org/abs/2303.08774)：了解推理能力

### 实用资源

1. **HuggingFace 文档**：[Transformers 库文档](https://huggingface.co/docs/transformers/)
   - 学习模型加载、Tokenizer 使用

2. **vLLM 官方文档**：[vllm.readthedocs.io](https://vllm.readthedocs.io/)
   - 生产环境部署最佳实践

3. **PyTorch 文档**：[pytorch.org](https://pytorch.org/docs/)
   - CUDA 编程、模型优化

### Java 开发者补充资源

如果你对 Java 生态中的类似技术感兴趣：

- **Deep Java Library (DJL)**：Java 深度学习框架
- **ONNX Runtime**：跨平台推理引擎
- **TensorFlow Java**：TensorFlow 的 Java 绑定

## 下一章

现在你已经了解了 Nano-vLLM 的整体架构和基本使用。下一章我们将深入探讨 **自回归生成的核心机制**，包括：

- KV Cache 的工作原理
- Continuous Batching 如何提升吞吐量
- 源码级别的实现细节

---

[📖 目录](../README.md) | [➡️ 下一章：自回归生成](./02-autoregressive-generation.md)
