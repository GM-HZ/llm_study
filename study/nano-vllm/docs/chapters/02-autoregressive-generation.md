# 第2章 自回归生成：LLM 是如何"说话"的

## 学习目标

理解大语言模型在推理时的自回归生成机制，掌握从 Prompt 到完整回答的完整流程。我们将深入分析 nano-vllm 中 `LLMEngine` 和 `Sequence` 的核心实现，揭示 LLM "逐字逐句"生成文本的底层原理。

## 训练 vs 推理：并行与串行的本质差异

作为 Java 工程师，我们可以用**编译期 vs 运行期**的类比来理解训练和推理的区别：

### 训练阶段：编译期的并行优化
- **并行计算**：Transformer 的注意力机制允许一次性处理整个序列
- **目标**：学习 token 之间的关联关系，优化模型参数
- **特点**：所有位置的计算可以同时进行，类似编译期静态分析

### 推理阶段：运行期的串行生成
- **串行计算**：必须逐个生成 token，每个 token 都依赖于前面的所有 token
- **目标**：根据给定的上下文，预测下一个最可能的 token
- **特点**：类似运行时的动态执行，每一步都基于前一步的结果

这种差异导致推理时无法利用训练时的并行优势，这也是 LLM 推理速度慢的根本原因之一。

## 自回归的数学本质

自回归生成的核心思想是：**下一个 token 的概率分布依赖于之前所有生成的 token**。

数学表达式：
```
P(x_{n+1} | x_1, x_2, ..., x_n)
```

其中：
- `x_1, x_2, ..., x_n` 是已经生成的 token 序列
- `x_{n+1}` 是要预测的下一个 token
- `P(·)` 表示概率分布

这个过程会不断重复，直到生成特殊的结束 token（如 `<EOS>`）或达到最大长度限制。

## 生成循环的具体步骤

让我们用一个具体的例子来说明自回归生成的完整流程：

假设我们要让 LLM 回答 "What is AI?"，生成过程如下：

### 第1步：输入 Prompt
```
输入: "What is AI?"
Token IDs: [1234, 5678, 9012]
```

### 第2步：获取概率分布
模型根据输入的 token 序列，预测下一个 token 的概率分布：
```
概率分布: {
  "is": 0.35,
  "was": 0.15,
  "means": 0.10,
  ...
}
```

### 第3步：采样 Token
从概率分布中选择一个 token（可以是概率最高的，也可以按概率采样）：
```
采样结果: "is"
Token ID: 3456
```

### 第4步：追加并重复
将新 token 追加到序列中，重复上述过程：
```
新序列: [1234, 5678, 9012, 3456]
```

继续循环，直到生成完整答案：
```
"What is AI? is artificial intelligence..."
```

## LLMEngine.generate 源码解析

让我们深入 nano-vllm 的核心代码，看看生成循环是如何实现的：

```python
# nanovllm/engine/llm_engine.py

class LLMEngine:

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        """
        批量生成文本的主入口
        """
        # 1. 添加所有请求到调度器
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        
        # 2. 生成循环
        outputs = {}
        while not self.is_finished():
            # 每次迭代生成一个 token
            output, num_tokens = self.step()
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
        
        # 3. 解码并返回生成的文本
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), 
                    "token_ids": token_ids} 
                   for token_ids in outputs]
        return outputs
    
    def step(self):
        """
        单步生成：处理所有活跃请求，生成下一个 token
        """
        # 步骤1: 调度器选择要处理的序列
        seqs, is_prefill = self.scheduler.schedule()
        
        # 步骤2: 模型推理
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        
        # 步骤3: 后处理（更新序列状态、采样等）
        self.scheduler.postprocess(seqs, token_ids)
        
        # 返回完成的序列
        outputs = [(seq.seq_id, seq.completion_token_ids) 
                   for seq in seqs if seq.is_finished]
        return outputs, num_tokens
    
    def add_request(self, prompt: str | list[int], 
                   sampling_params: SamplingParams):
        """添加新的生成请求"""
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)
```

### 关键点解析

1. **while 循环**：`while not self.is_finished()` 确保所有请求都完成才退出
2. **step() 方法**：每步只生成一个 token，这是自回归的核心
3. **批量处理**：虽然每个序列是串行生成，但多个序列可以并行处理
4. **is_prefill 标志**：区分首次处理（prefill）和后续生成（decode）

## LLMEngine.step 的三步流程详解

### 步骤1: scheduler.schedule()
调度器的职责是决定哪些序列应该被处理，并区分 prefill 和 decode 阶段：

```python
# nanovllm/engine/scheduler.py

class Scheduler:

    def schedule(self) -> tuple[list[Sequence], bool]:
        """
        选择要处理的序列，返回 (序列列表, 是否为prefill阶段)
        """
        scheduled_seqs = []
        num_seqs = 0
        num_batched_tokens = 0
        
        # prefill 阶段：处理新请求
        while self.waiting and num_seqs < self.max_num_seqs:
            seq = self.waiting[0]
            if (num_batched_tokens + len(seq) > self.max_num_batched_tokens 
                or not self.block_manager.can_allocate(seq)):
                break
            num_seqs += 1
            self.block_manager.allocate(seq)
            num_batched_tokens += len(seq) - seq.num_cached_tokens
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            self.running.append(seq)
            scheduled_seqs.append(seq)
        
        if scheduled_seqs:
            return scheduled_seqs, True  # prefill 阶段

        # decode 阶段：处理运行中的请求
        while self.running and num_seqs < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                num_seqs += 1
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False  # decode 阶段
```

**调度策略**：
- **Prefill 阶段**：处理 WAITING 状态的新请求，一次性处理整个 prompt
- **Decode 阶段**：处理 RUNNING 状态的请求，每次只生成一个 token
- **抢占机制**：资源不足时，将 RUNNING 状态的序列重新放回 WAITING

### 步骤2: model_runner.call("run")
模型推理器执行实际的 Transformer 前向传播：

```python
# nanovllm/engine/model_runner.py

class ModelRunner:
    def call(self, method: str, sequences: List[Sequence], 
             is_prefill: bool) -> List[int]:
        """
        执行模型推理，返回采样后的 token IDs
        """
        if method == "run":
            # 1. 准备输入数据
            input_ids = self._prepare_input_ids(sequences, is_prefill)
            attention_mask = self._prepare_attention_mask(sequences)
            
            # 2. 执行前向传播
            logits = self.model(input_ids, attention_mask)
            
            # 3. 采样下一个 token
            token_ids = self._sample(logits, sequences)
            
            return token_ids
```

**关键技术点**：
- **KV Cache**：prefill 时计算并缓存，decode 时复用，避免重复计算
- **Attention Mask**：确保每个 token 只关注之前生成的 token
- **批量推理**：多个序列可以组成 batch 一起处理

### 步骤3: scheduler.postprocess()
后处理负责更新序列状态和检查完成条件：

```python
# nanovllm/engine/scheduler.py

class Scheduler:
    def postprocess(self, seqs: list[Sequence], 
                   token_ids: list[int]) -> list[bool]:
        """
        处理模型输出，更新序列状态
        """
        for seq, token_id in zip(seqs, token_ids):
            # 1. 追加新 token
            seq.append_token(token_id)
            
            # 2. 检查是否完成
            if ((not seq.ignore_eos and token_id == self.eos) 
                or seq.num_completion_tokens == seq.max_tokens):
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
```

## Sequence 类详解

`Sequence` 类是表示单个生成请求的核心数据结构：

```python
# nanovllm/engine/sequence.py

from enum import Enum, auto
from itertools import count
import copy
from typing import List

class SequenceStatus(Enum):
    WAITING = auto()      # 等待处理
    RUNNING = auto()      # 正在生成
    FINISHED = auto()     # 已完成

class Sequence:
    block_size = 256
    counter = count()

    def __init__(self, token_ids: list[int], 
                 sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0
        self.block_table = []
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def append_token(self, token_id: int):
        """追加新 token"""
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    @property
    def is_finished(self):
        """检查是否完成"""
        return self.status == SequenceStatus.FINISHED

    @property
    def completion_token_ids(self):
        """获取生成的 token IDs（不包括 prompt）"""
        return self.token_ids[self.num_prompt_tokens:]
```

### 状态机转换

```
        ┌─────────┐
        │ WAITING │
        └────┬────┘
             │ schedule() [prefill]
             ▼
        ┌─────────┐    抢占
        │ RUNNING │◄────────┐
        └────┬────┘         │
             │ 完成         │
             ▼             │
        ┌─────────┐         │
        │FINISHED │         │
        └─────────┘         │
                           │
                    schedule() [decode]
```

**状态转换规则**：
1. **WAITING → RUNNING**：调度器选中该序列进行 prefill
2. **RUNNING → FINISHED**：生成结束 token 或达到最大长度
3. **RUNNING → WAITING**：被抢占（资源不足时）

### 关键字段说明

- **seq_id**：全局唯一的序列标识符，使用计数器生成
- **token_ids**：动态增长的 token 序列，包含 prompt 和生成的 token
- **block_table**：KV Cache 的块索引表，用于管理显存中的缓存数据
- **num_cached_tokens**：已缓存的 token 数量（用于 KV Cache）
- **temperature**、**max_tokens**：采样参数

## Hands-on Demo：观察逐 Token 生成

让我们创建一个脚本来观察 LLM 逐个 token 生成文本的过程：

```python
# demo_token_generation.py

from nanovllm import LLM
from nanovllm.sampling_params import SamplingParams

# 初始化模型
llm = LLM(model="Qwen/Qwen2.5-0.5B-Instruct")

# 设置采样参数
sampling_params = SamplingParams(
    temperature=0.7,
    max_tokens=20
)

# 生成文本
prompt = "What is AI?"
print(f"Prompt: {prompt}")
print("-" * 60)

# 执行生成
outputs = llm.generate(
    prompts=[prompt],
    sampling_params=sampling_params,
    use_tqdm=False
)

# 解析输出
result = outputs[0]
print(f"Generated text: {result['text']}")
print(f"Token IDs: {result['token_ids']}")

# 打印每个 token
tokenizer = llm.tokenizer
print("\nToken by token breakdown:")
for i, token_id in enumerate(result['token_ids']):
    token_text = tokenizer.decode([token_id])
    print(f"Step {i + 1}: Token ID={token_id}, Text='{token_text}'")
```

**预期输出示例**：
```
Prompt: What is AI?
------------------------------------------------------------
Generated text: What is AI? It is artificial intelligence...
Token IDs: [1234, 5678, 9012, 3456, 7890, 1122, 3344, ...]

Token by token breakdown:
Step 1: Token ID=1234, Text='What'
Step 2: Token ID=5678, Text=' is'
Step 3: Token ID=9012, Text=' AI'
Step 4: Token ID=3456, Text='?'
Step 5: Token ID=7890, Text=' It'
Step 6: Token ID=1122, Text=' is'
Step 7: Token ID=3344, Text=' artificial'
...
```

### 关键观察点

1. **逐字生成**：每步只生成一个 token
2. **上下文累积**：每步都基于之前所有 token
3. **不确定性**：相同 prompt 可能生成不同结果（取决于采样参数）

### 进阶：手动模拟生成过程

如果你想更深入地理解，可以手动模拟生成过程：

```python
# demo_manual_generation.py

from nanovllm import LLM
from nanovllm.sampling_params import SamplingParams

llm = LLM(model="Qwen/Qwen2.5-0.5B-Instruct")
sampling_params = SamplingParams(temperature=0.7, max_tokens=5)

# 手动添加请求
prompt = "Hello"
llm.add_request(prompt, sampling_params)

print(f"Initial prompt: {prompt}")
print("-" * 60)

# 手动执行每一步
step = 0
while not llm.is_finished():
    step += 1
    outputs, num_tokens = llm.step()
    
    # 打印当前步骤的信息
    for seq_id, token_ids in outputs:
        text = llm.tokenizer.decode(token_ids)
        print(f"Step {step}: Generated '{text}'")
        print(f"  Token IDs: {token_ids}")
        print(f"  Sequence finished: {llm.scheduler.is_finished()}")
    
    if step >= 10:  # 防止无限循环
        break

print("-" * 60)
print("Generation complete!")
```

## 深入学习资源

如果你想更深入地理解自回归生成，推荐以下资源：

1. **[Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)**
   - 可视化解释 GPT-2 的工作原理
   - 详细展示自回归生成的每个步骤

2. **[Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY)**
   - Andrej Karpathy 的经典教程
   - 从零实现 GPT，深入理解自回归机制

3. **[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)**
   - Transformer 架构的可视化解释
   - 理解注意力机制如何支持自回归生成

## 总结

本章我们深入理解了 LLM 的自回归生成机制：

- **核心概念**：训练并行 vs 推理串行，条件概率链式法则
- **实现流程**：Prompt → 概率分布 → 采样 → 追加 → 重复
- **代码分析**：`LLMEngine.generate` 的主循环和 `step()` 的三步流程
- **数据结构**：`Sequence` 类的状态机和字段设计
- **实践观察**：通过 Demo 逐 token 观察生成过程

自回归生成是 LLM 推理的核心，理解它对于优化推理性能和解决实际问题至关重要。

---

[⬅️ 上一章：LLM推理全景概览](./01-llm-inference-overview.md) | [📖 目录](../README.md) | [➡️ 下一章：Tokenizer与采样策略](./03-tokenizer-and-sampling.md)