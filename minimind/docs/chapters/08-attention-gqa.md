# 第08章：MHA、GQA、Causal Attention 与 KV Cache

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

自注意力决定 token 如何使用历史上下文。训练时未来不可见，生成时缓存历史 K/V 能避免每步重算旧 token。

前置知识：矩阵乘法、softmax、RoPE、[B,T,H,Dh] 与 [B,H,T,Dh] 布局。

## 2. 直觉、数学与手算

s[b,h,i,j]=Σ_d Q[b,h,i,d]K[b,h,j,d]/√Dh，沿 j softmax，输出 o_i=Σ_j p_ij V_j。B=1,Hq=4,Hkv=2,T=4,Dh=4，K/V repeat 后 [1,4,4,4]，scores [1,4,4,4]。decode T=1,S=3 时 scores [1,4,1,4]；缓存仍只存 [1,4,2,4]（上游序列轴在前）。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
from examples.course_labs import gqa
q = torch.randn(1,4,4,4)
k = torch.randn(1,2,4,4); v = torch.randn_like(k)
y = gqa(q,k,v)
last = gqa(q[:,:,-1:,:],k,v,past=3)
```

## 4. 真实源码定位

- [`model/model_minimind.py`](../../study/model/model_minimind.py)：Attention.forward、repeat_kv、apply_rotary_pos_emb。原始对照：[upstream](../../upstream/model/model_minimind.py)。
- [`model/model_minimind.py`](../../study/model/model_minimind.py)：MiniMindForCausalLM.generate：past_len、追加 token、EOS。原始对照：[upstream](../../upstream/model/model_minimind.py)。

## 5. 工程实现与边界

因果 mask 对 query 绝对位置 i+S 屏蔽 j>i+S；padding mask 不等于 loss mask。显式 scores 空间 O(BHqTTk)，SDPA 可能选择 fused kernel；不能把 API 名称当作 FlashAttention 已启用。transpose 多为 view、repeat/reshape 可能复制。上游 cache 用 cat 扩容，不是 paged cache。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 8
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab08`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab08 检查 full/decode 一致和未来 V 改动不影响过去；真实 MiniMind smoke 检查每层 KV layout 与 logits。

## 7. 专家进阶与独立练习

计算每层 KV bytes≈2·B·Tk·Hkv·Dh·dtype_bytes，乘 L；与 nano-vllm 的 PagedAttention 对照。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
