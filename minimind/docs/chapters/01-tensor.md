# 第01章：张量、向量、矩阵与广播

本章目标：初学者能够读懂 MiniMind 中的张量维度转换、Attention 点积、next-token loss 和一次参数更新。高级目标：区分数学计算与内存布局变化，并能独立验证 shape 和梯度。

前置知识：Python 基本语法即可。建议在终端运行 [基础实验源码](../../examples/fundamentals.py) 的 `lab01`、`split_heads`、`attention_scores`、`next_token_loss` 和 `train_one_step` 并逐步打印中间量。真实源码参考 [Attention.forward / MiniMindForCausalLM.forward](../../upstream/model/model_minimind.py)。

## 1. 从一个数字到模型

标量（scalar）是单个值；向量是一维有序数列；矩阵是二维表；张量是通用多维数组。这里不涉及数学中更严格的张量变换定义。

- scalar: 3，shape=()。
- vector: [1,2,3]，shape=(3,)。
- matrix: 两行三列，shape=(2,3)。
- LLM hidden states: [B,T,D]，B 条样本、每条 T 个 token、每 token D 个特征。

词 ID 是类别索引，不表示词之间的数值距离。Embedding 将 int64 ID 查表得到浮点向量。模型中的参数是浮点张量；loss 是标量，反向传播为各可训练参数计算同形梯度。

## 2. reshape、transpose、broadcast 解决不同问题

用 x = arange(24).reshape(1,3,8) 表示 1 条样本、3 个 token、每个 token 8 个特征。若要拆为 2 个 head，每个 head 有 4 个特征：

```python
hidden_states: torch.Tensor = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
query_states: torch.Tensor = hidden_states.reshape(1, 3, 2, 4).transpose(1, 2)
# [1,3,8] -> [1,3,2,4] -> [1,2,3,4]
```

第1个 token（索引0）的两个 head 分别为 [0,1,2,3] 和 [4,5,6,7]；第2个 token 的第二个 head 为 [12,13,14,15]。直接 reshape 为 [1,2,3,4] 会错误地将 token 与 head 的排列混合。元素数量相等不代表语义正确。

reshape 改变分组，transpose 交换轴，通常只是改变 stride（相邻逻辑元素在底层存储中的间隔），不是数值计算。view 要求满足相容 stride；reshape 可能复制，contiguous 可能分配新内存。broadcast 在兼容的大小1轴上逻辑扩展，例如 [T,Dh] → [T,1,Dh] 再与 [B,T,H,Dh] 相乘，不需要手动逐 token 循环。加法/乘法的输出 shape 不能仅根据元素个数判断。

### 补充：布局与实际元素

以 [B=1,T=3,D=8] 的连续张量为例，底层顺序是 0…23；拆成两个 head 后，实际内容为：

| token | head 0 | head 1 |
|---|---|---|
| 0 | [0,1,2,3] | [4,5,6,7] |
| 1 | [8,9,10,11] | [12,13,14,15] |
| 2 | [16,17,18,19] | [20,21,22,23] |

原 shape [1,3,8] 的 stride=(24,8,1)；reshape [1,3,2,4] 后为 (24,8,4,1)，transpose 得 [1,2,3,4]、stride=(24,4,8,1)。head 0 的三个 token 仍需每次跨8个元素访问，不能把 shape 相等误当存储顺序相等。若合头，先交换回 T/H 再 reshape。连续性与实际拷贝使用 stride/is_contiguous 观察，而不是根据算子名称猜测。

广播的具体数值：列 [[1],[2]] [2,1] 加行 [[10,20,30]] [1,3]，结果 [[11,21,31],[12,22,32]] [2,3]；维度从右向左对齐，只有相同或大小1可广播。广播与矩阵乘法不同，后者会收缩特征轴。

```python
hidden_states: torch.Tensor = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
query_states: torch.Tensor = split_heads(hidden_states, 2)
print(query_states.shape, query_states.stride(), query_states[0, 1, 1])
```

`split_heads`、`attention_scores`、`next_token_loss`、`reference_cross_entropy` 均位于 [fundamentals.py](../../examples/fundamentals.py)，第13章详解 CE 的独立实现。以上数值为可手算预期，V2 实际输出以运行结果为准。

## 3. 点积与矩阵乘法

点积把两个同长度向量逐元素乘再求和。例如 q=[1,2]，k1=[3,4]，k2=[5,6]。

q·k1 = 1×3 + 2×4 = 11；q·k2 = 1×5 + 2×6 = 17。

将两个 key 堆为 K=[[3,4],[5,6]]，用 QK^T 同时算出 [11,17]。缩放点积为 [11,17]/sqrt(2)。除以 sqrt(Dh) 的目的，是在常见独立同尺度输入假设下控制点积的方差，避免 softmax 过饱和。不是为了保证每个值落在 0 到 1。

对批量 head，Q=[B,H,Tq,Dh]，K=[B,H,Tk,Dh]；K^T=[B,H,Dh,Tk]，scores=[B,H,Tq,Tk]。Dh 是被收缩的特征轴。标准 attention 再沿 Tk 做 softmax，得到对 key 的权重，乘 V 时收缩 Tk。真实 MiniMind 使用 GQA，先让较少的 KV head 对应较多的 Q head；详细形状见 [张量契约](../tensor-shapes.md)。

## 4. Next Token Prediction：为什么需要移位？

假设词表只有4个 token，输入 ID=[0,1,2,3]，labels=[0,1,2,-100]。位置0用 token 0 预测 1，位置1用 token 1 预测 2，位置2的目标被忽略，位置3没有下一目标。

模型输出 logits [1,4,4]，四个位置各有4个未归一化类别分数。训练对 logits[:, :-1, :] 和 labels[:, 1:]，得到3个候选目标位置，实际有效目标数2。-100 是 loss 忽略索引，不是词表中的 token。训练位置的 label 不是直接读取当前位置输入；若标签提前移位再让模型内部移位，监督目标会错位。

对单个目标类别 y：

p_j = exp(z_j)/sum_k exp(z_k)

CE = -log(p_y) = logsumexp(z) - z_y。

实际实现使用稳定 log-softmax/交叉熵，不应先手算 exp 导致数值溢出。若4个 logits 都为0，则每类概率1/4，CE=ln(4)≈1.386294。两个有效位置平均仍为 ln(4)。梯度为 (p_j - 1[j=y])/2，目标类别为 -0.375，其他为0.125；被忽略位置梯度全0。

## 5. 从 loss 到参数更新

示例用 nn.Embedding(4,4) 作为 bigram 条件 logits 表，而不是完整 Transformer。权重人为初始化为0，便于手算。SGD 更新 W <- W - learning_rate * grad，学习率0.5；第一步改变被监督的参数行，loss 降低到约1.204893。真实 MiniMind 使用多层模型及 AdamW，且 from_weight=none 时不加载已有权重。

```mermaid
sequenceDiagram
    participant I as input IDs
    participant E as logits table
    participant L as next_token_loss
    participant O as SGD
    I->>E: lookup [1,4] -> [1,4,4]
    E->>L: logits + labels
    L-->>E: backward gradient
    E->>O: parameter gradients
    O->>E: update weight
```

## 6. 执行与验证

在 minimind/ 运行：

```bash
python -m examples.course_labs --chapter 1
python -m unittest discover -s tests -v
```

[合并前的实际实验记录](../../experiments/001-tensor-basics.md) 保留环境、历史命令与数值。原有五项测试已迁入 [统一课程测试](../../tests/test_course_labs.py)，合并后待本地重跑；分别验证 head 元素位置、点积手算、交叉熵及被遮蔽梯度、全忽略输入的显式拒绝、SGD 后 loss 降低。

## 7. 专家进阶问题

- 为什么 transpose 后 view 可能失败？何时需要 contiguous？
- 若每个 microbatch 的有效 token 数不同，直接平均 microbatch loss 与按有效 token 加权有什么差异？
- fp16 matmul 在何处可能溢出？为何 cast 到 FP32 的位置影响数值？
- 显式 attention scores 消耗 O(B·H·Tq·Tk) 空间；为什么序列长度翻倍会使同长 attention 的 scores 大小变为四倍？
- 自己打印梯度，验证 mask、shape 与数学公式；进一步改变 B/T/H/Dh，不要仅检查程序能运行。

**练习与答案。** 先预测 [2,1,4] 与 [1,3,4] 相加的 shape，再验证；答案 [2,3,4]。若 [2,3,4] 与 [2,4,3] 逐元素相加，末轴4与3不兼容。再试将 [1,3,8] 直接 reshape 为 [1,2,3,4]，检查 head 1、token 1 不是 [12,13,14,15]，因为只重分组而没交换 T/H。验收：能独立写出 split/merge 的布局与点积手算，并通过原有五项回归。

> V2：正文和代码已改写；当前版本待本地运行。实验001仅保留历史实测。

下一章：[计算图、链式法则和 Autograd](02-autograd.md)。先独立解释本章中的每一步形状变化和梯度。
