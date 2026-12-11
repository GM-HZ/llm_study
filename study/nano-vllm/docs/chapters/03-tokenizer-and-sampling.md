# 第3章 Tokenizer 与采样策略：从概率到文字

> **学习目标**：理解 LLM 如何将人类文字转换为数字、如何从概率分布中选择下一个 Token，以及 nanovllm 中高效采样的实现技巧。

---

## 3.1 为什么需要 Tokenizer？

作为 Java 工程师，你一定熟悉字符编码——`UTF-8` 将每个字符映射为 1-4 个字节。LLM 的 Tokenizer 扮演着类似但更智能的角色：它将文本切分为**子词单元（subword tokens）**，每个 token 对应词表中的一个整数 ID。

```
Java 类比：
UTF-8:     "Hello" → [72, 101, 108, 108, 111]        // 逐字符编码
Tokenizer: "Hello" → [9707]                           // 整词作为一个 token
           "unhappiness" → [359, 71194, 2617]          // 拆分为 "un" + "happi" + "ness"
```

为什么不直接用字符？因为 LLM 需要在**语义粒度**和**词表大小**之间取得平衡：
- 逐字符：词表小（~256），但序列太长，注意力计算量爆炸
- 逐单词：序列短，但词表巨大（几百万），嵌入矩阵放不下
- **子词（BPE）**：折中方案，常见词保持完整，罕见词拆分为子词片段

## 3.2 BPE 算法原理

**Byte Pair Encoding（BPE）** 是现代 LLM 最常用的分词算法。它的核心思想非常直觉——**反复合并出现频率最高的字符对**：

### 训练过程（离线，一次性）

```
初始词表：所有单个字符 {'a', 'b', 'c', ..., 'z', ' ', ...}

语料库中的词频统计：
  "low"    出现 5 次 → ['l', 'o', 'w']
  "lower"  出现 2 次 → ['l', 'o', 'w', 'e', 'r']
  "newest" 出现 6 次 → ['n', 'e', 'w', 'e', 's', 't']

第1轮：统计相邻字符对频率
  ('e', 'w') 出现 6 次 ← 最高！
  合并 → 新 token 'ew'
  词表新增：'ew'

第2轮：重新统计
  ('n', 'ew') 出现 6 次 ← 最高！
  合并 → 新 token 'new'

... 重复直到词表达到目标大小（如 151936）
```

### 推理过程（在线，每次请求）

```python
# 输入文本
text = "The newest model"

# BPE 分词结果
tokens = ["The", " new", "est", " model"]
token_ids = [785, 502, 478, 1646]
```

用 Java 类比：BPE 就像一个**自适应的 HashMap**，它不是用固定规则映射，而是通过统计学习找到最优的"压缩编码"。

### Qwen3-0.6B 的词表

nanovllm 使用的 Qwen3-0.6B 模型词表大小为 **151,936**，这意味着：
- 嵌入矩阵形状：`[151936, 1024]`（1024 是隐藏维度）
- 模型输出的 logits 形状：`[batch_size, 151936]`——每个位置输出 15 万多个概率值！

## 3.3 Tokenizer 在 nanovllm 中的使用

在 `nanovllm/engine/llm_engine.py` 中，Tokenizer 的初始化和使用非常简洁：

```python
# LLMEngine.__init__ 中初始化
self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
```

`use_fast=True` 使用 Rust 实现的快速 Tokenizer，编码速度比纯 Python 版本快 10-100 倍。

当用户提交请求时，`add_request` 方法负责编码：

```python
def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
    if isinstance(prompt, str):
        prompt = self.tokenizer.encode(prompt)   # 文字 → token IDs
    seq = Sequence(prompt, sampling_params)
    self.scheduler.add(seq)
```

注意这里支持两种输入：
- **字符串**：自动调用 `tokenizer.encode()` 编码
- **整数列表**：直接作为 token IDs 使用（适合已经预处理过的输入）

生成完成后，`generate` 方法负责解码：

```python
# 在 generate() 中将 token IDs 解码回文字
text = self.tokenizer.decode(seq.output_ids, skip_special_tokens=True)
```

## 3.4 采样策略：从 15 万个概率中选一个

模型每一步输出一个 `[151936]` 维的向量（logits），代表每个 token 的"原始分数"。如何从中选出下一个 token？这就是**采样策略**的核心问题。

### 完整流程

```
模型输出 logits: [2.1, -0.5, 3.8, 0.2, ..., 1.1]   # 151936 个原始分数
        ↓
Temperature 缩放: logits / temperature                 # 调整分布的"尖锐程度"
        ↓
Softmax 归一化:  [0.02, 0.001, 0.15, 0.005, ..., 0.008]  # 转为概率分布（和为1）
        ↓
采样:            选择 token_id = 2                      # 从概率分布中随机选一个
```

### Temperature 参数的影响

Temperature 是控制生成多样性的关键旋钮。它通过缩放 logits 来改变概率分布的形状：

| Temperature | 数学效果 | 生成风格 | 生动类比 | 适用场景 |
|:-----------:|:--------:|:--------:|:--------:|:--------:|
| **0.1** | 分布极度尖锐，最高概率 token 几乎必选 | 高度确定、重复性强 | 🧑‍💼 像一位严谨的工程师，永远选最安全的方案 | 代码生成、数学推理 |
| **0.6** | 分布适度集中，兼顾质量和多样性 | 流畅自然、偶有惊喜 | 🎨 像一位有创意的同事，专业又不失灵感 | 日常对话、内容创作 |
| **1.0** | 保持模型原始分布 | 模型的"本色演出" | 🤖 标准 AI 助手，展现训练时学到的分布 | 默认设置 |
| **1.5** | 分布被拉平，低概率 token 也有机会 | 天马行空、可能跑偏 | 🍺 像喝醉的诗人，创意无限但可能胡言乱语 | 头脑风暴、创意写作 |

**直觉理解**：Temperature 就像调节水龙头——
- 低温 = 细流：水（概率）集中流向最低点（最高概率 token）
- 高温 = 洪水：水均匀铺开，哪里都可能流到

## 3.5 Gumbel-Max 采样：nanovllm 的高效技巧

这是 nanovllm 中最精妙的优化之一。让我们看 `nanovllm/layers/sampler.py` 的核心代码：

```python
class Sampler(nn.Module):
    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        # 第1步：Temperature 缩放
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))

        # 第2步：Softmax 归一化
        probs = torch.softmax(logits, dim=-1)

        # 第3步：Gumbel-Max 采样（替代传统的 torch.multinomial）
        sample_tokens = probs.div_(
            torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
        ).argmax(dim=-1)

        return sample_tokens
```

### 为什么不用 `torch.multinomial`？

传统的多项式采样 `torch.multinomial(probs, 1)` 内部需要：
1. 计算累积分布函数（CDF）
2. 生成均匀随机数
3. 二分查找定位 token

这个过程**无法被 `torch.compile` 优化**，因为它包含数据依赖的控制流。

### Gumbel-Max 的数学原理

Gumbel-Max 技巧基于一个优美的数学定理：

> 如果 \( g_i \sim \text{Gumbel}(0, 1) \)，那么 \( \arg\max_i (\log p_i + g_i) \) 的分布等价于从 \( p \) 中进行多项式采样。

而 Gumbel(0,1) 分布可以通过 \( -\log(-\log(U)) \) 生成（U 是均匀分布），进一步简化后：

```
argmax(log(p_i) + g_i)
= argmax(log(p_i) - log(Exp_i))     // Exp_i ~ Exponential(1)
= argmax(log(p_i / Exp_i))
= argmax(p_i / Exp_i)               // log 是单调函数，不影响 argmax
```

这就是代码中 `probs.div_(exponential).argmax()` 的由来！

### 性能优势

| 方法 | 操作 | torch.compile 友好 | 性能 |
|:----:|:----:|:------------------:|:----:|
| `torch.multinomial` | CDF + 二分查找 | ❌ 不支持 | 基准 |
| **Gumbel-Max** | 除法 + argmax | ✅ 完全支持 | **快 2-5 倍** |

关键在于：`div_` 和 `argmax` 都是简单的逐元素操作和归约操作，可以被 `torch.compile` 融合为一个高效的 CUDA kernel，消除中间内存分配。

用 Java 类比：这就像把 `Collections.sort() + binarySearch()` 替换为 `Stream.max()`——结果相同，但实现更简洁、JIT 编译器更容易优化。

## 3.6 SamplingParams 配置详解

`nanovllm/sampling_params.py` 定义了采样参数：

```python
@dataclass
class SamplingParams:
    temperature: float = 1.0      # 控制随机性，越低越确定
    max_tokens: int = 64          # 最大生成 token 数
    ignore_eos: bool = False      # 是否忽略结束符

    def __post_init__(self):
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
```

### 参数说明

- **`temperature`**：如前所述，控制生成的随机性。注意 nanovllm **禁止贪婪采样**（temperature=0），因为 Gumbel-Max 技巧在 temperature→0 时数值不稳定。如果你需要近似贪婪效果，可以设置 `temperature=0.01`。

- **`max_tokens`**：限制单次生成的最大 token 数量。当生成的 token 数达到此限制时，即使模型还想继续生成，也会被强制停止。默认 64 个 token 大约对应 30-50 个英文单词。

- **`ignore_eos`**：默认情况下，模型生成 EOS（End of Sequence）token 时会停止。设置为 `True` 可以强制模型继续生成到 `max_tokens`，这在 benchmark 测试中很有用（确保每次生成固定长度）。

## 3.7 Hands-on Demo：观察 Temperature 的影响

创建以下脚本 `demo_temperature.py`，体验不同温度的效果：

```python
from nanovllm import LLM, SamplingParams

# 初始化模型（首次运行需要下载模型）
llm = LLM("Qwen/Qwen3-0.6B", enforce_eager=True)

prompt = "人工智能的未来发展方向包括"

print("=" * 60)
print(f"Prompt: {prompt}")
print("=" * 60)

# 对比三种温度
for temp in [0.1, 0.6, 1.5]:
    params = SamplingParams(temperature=temp, max_tokens=80)
    output = llm.generate([prompt], params)
    print(f"\n🌡️  Temperature = {temp}")
    print(f"{'─' * 50}")
    print(output[0]['text'])

# 观察同一温度下多次生成的差异
print("\n\n" + "=" * 60)
print("同一 prompt，temperature=0.6，生成 3 次：")
print("=" * 60)
for i in range(3):
    params = SamplingParams(temperature=0.6, max_tokens=50)
    output = llm.generate([prompt], params)
    print(f"\n第 {i+1} 次：{output[0]['text']}")
```

### 预期观察

- **temperature=0.1**：每次生成几乎相同，内容保守、结构化
- **temperature=0.6**：每次略有不同，内容流畅自然
- **temperature=1.5**：每次差异很大，可能出现不连贯的内容

### 进阶实验：观察采样过程

```python
import torch
from nanovllm import LLM, SamplingParams

llm = LLM("Qwen/Qwen3-0.6B", enforce_eager=True)

# 编码 prompt
prompt = "今天天气"
token_ids = llm.tokenizer.encode(prompt)
print(f"Prompt tokens: {token_ids}")
print(f"Prompt 解码验证: '{llm.tokenizer.decode(token_ids)}'")
print(f"词表大小: {llm.tokenizer.vocab_size}")

# 查看特殊 token
print(f"\nEOS token ID: {llm.tokenizer.eos_token_id}")
print(f"EOS token: '{llm.tokenizer.eos_token}'")

# 用不同温度生成，观察输出 token 数量
for temp in [0.01, 0.5, 1.0, 2.0]:
    params = SamplingParams(temperature=temp, max_tokens=30, ignore_eos=True)
    output = llm.generate([prompt], params)
    generated_ids = llm.tokenizer.encode(output[0]['text'])
    print(f"\nTemp={temp}: 生成了 {len(generated_ids)} 个 tokens")
    print(f"  文本: {output[0]['text'][:80]}...")
```

## 3.8 深入学习资源

| 主题 | 资源 | 说明 |
|:----:|:----:|:----:|
| BPE 算法 | [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) | BPE 在 NLP 中的开创性论文 |
| HuggingFace Tokenizers | [Tokenizers 文档](https://huggingface.co/docs/tokenizers) | 工业级 Tokenizer 库的完整指南 |
| Gumbel-Max 技巧 | [Gumbel-Max Trick](https://lips.cs.princeton.edu/the-gumbel-max-trick/) | 数学原理的直觉解释 |
| Nucleus Sampling | [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) | Top-p 采样的经典论文 |
| 分词可视化 | [Tiktokenizer](https://tiktokenizer.vercel.app/) | 在线体验不同模型的分词效果 |

## 3.9 本章小结

本章我们学习了 LLM 推理中"文字↔数字"转换的完整链路：

```
用户输入 "Hello world"
    ↓ Tokenizer.encode()
Token IDs [9707, 1879]
    ↓ 模型前向传播
Logits [151936 维向量]
    ↓ Temperature 缩放
缩放后 Logits
    ↓ Softmax
概率分布
    ↓ Gumbel-Max 采样
下一个 Token ID: 382
    ↓ Tokenizer.decode()
输出文字 "!"
```

**核心要点**：
- **BPE Tokenizer** 通过统计学习找到最优的子词切分方案
- **Temperature** 控制生成的确定性 vs 多样性
- **Gumbel-Max** 将采样转化为 `argmax`，让 `torch.compile` 可以深度优化
- nanovllm 的采样实现仅用 **4 行代码**，却蕴含了深刻的数学洞察

下一章，我们将进入 LLM 推理优化的核心——**KV Cache**，理解为什么它能将推理速度提升 10-100 倍。

---

[⬅️ 上一章：自回归生成](./02-autoregressive-generation.md) | [📖 目录](../README.md) | [➡️ 下一章：KV Cache 核心优化](./04-kv-cache.md)
