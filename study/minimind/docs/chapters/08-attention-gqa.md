# 第08章：MHA、GQA、Causal Attention 与 KV Cache

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

自注意力决定 token 如何使用历史上下文。训练时未来不可见，生成时缓存历史 K/V 能避免每步重算旧 token。

前置知识：矩阵乘法、softmax、RoPE、[B,T,H,Dh] 与 [B,H,T,Dh] 布局。

## 2. 直觉、数学与手算

s[b,h,i,j]=Σ_d Q[b,h,i,d]K[b,h,j,d]/√Dh，沿 j softmax，输出 o_i=Σ_j p_ij V_j。B=1,Hq=4,Hkv=2,T=4,Dh=4，K/V repeat 后 [1,4,4,4]，scores [1,4,4,4]。decode T=1,S=3 时 scores [1,4,1,4]；缓存仍只存 [1,4,2,4]（上游序列轴在前）。

## 3. 从手算到具体实现

配套源码：[model_architecture.py](../../examples/model_architecture.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 完整小矩阵：分数、Mask、权重与输出

令 B=1,Hq=2,Hkv=1,T=2,Dh=2；所有 Q/K 为0，唯一 KV head 的 V=[[2,4],[6,8]]。repeat KV 后两个 Q head 使用同一 V。

| 阶段（单个 Q head） | 实际矩阵 |
|---|---|
| QKᵀ / √2 | [[0,0],[0,0]] |
| 因果 mask 后 | [[0,−∞],[0,0]] |
| softmax 沿 key 轴 | [[1,0],[.5,.5]] |
| weights·V | [[2,4],[4,6]] |

两个 head 输出相同。L=sum(output) 时，每个 head 对第一行 V 的梯度 1+.5=1.5，对第二行 .5；共享 KV 汇总两 head 得 [[3,3],[1,1]]。这体现 repeat 的反向累积。一般非零 Q/K 的 score 由特征轴 Dh 点积，softmax 概率沿 Tk 归一。

```python
query_states: torch.Tensor = torch.zeros(1, 2, 2, 2)
key_states: torch.Tensor = torch.zeros(1, 1, 2, 2)
value_states: torch.Tensor = torch.tensor([[[[2.,4.],[6.,8.]]]])
attention_output: torch.Tensor = gqa(query_states, key_states, value_states)
```

decode 时若 S=3,T=1，当前 query 绝对位置3，key positions=0…3，全部可见；不能对 [1,4] 直接套左上角等长 causal mask。lab08 比较实际 hand case、PyTorch SDPA、full/decode 与因果性。GQA 函数只消费完整 K/V，不负责真实缓存分配；真实 MiniMind cache smoke 另验。

## 4. 真实源码定位

- [`model/model_minimind.py`](../../study/model/model_minimind.py)：Attention.forward、repeat_kv、apply_rotary_pos_emb。原始对照：[upstream](../../upstream/model/model_minimind.py)。
- [`model/model_minimind.py`](../../study/model/model_minimind.py)：MiniMindForCausalLM.generate：past_len、追加 token、EOS。原始对照：[upstream](../../upstream/model/model_minimind.py)。

## 5. 工程实现与边界

因果 mask 对 query 绝对位置 i+S 屏蔽 j>i+S；padding mask 不等于 loss mask。显式 scores 空间 O(BHqTTk)，SDPA 可能选择 fused kernel；不能把 API 名称当作 FlashAttention 已启用。transpose 多为 view、repeat/reshape 可能复制。上游 cache 用 cat 扩容，不是 paged cache。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 8
```

完整实现：[examples/model_architecture.py](../../examples/model_architecture.py) 中的 `lab08`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab08 检查 full/decode 一致和未来 V 改动不影响过去；真实 MiniMind smoke 检查每层 KV layout 与 logits。

## 7. 专家进阶与独立练习

计算每层 KV bytes≈2·B·Tk·Hkv·Dh·dtype_bytes，乘 L；与 nano-vllm 的 PagedAttention 对照。

**练习与答案。** Hq=8,Hkv=2，每个 KV head 对应4个 Q head。B=1,L=8,Tk=128,Dh=96,FP16 时持久 KV bytes=2×1×8×128×2×96×2=786432 bytes（768KiB），不含 allocator。若重复到 Hq 后持久存储则变4倍。验收：手算 mask、权重、V 梯度并复现 library 对照。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
