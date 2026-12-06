# 第07章：Embedding 与旋转位置编码 RoPE

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

ID 不自带语义距离或位置信息；Embedding 提供可学习向量，RoPE 让 Q/K 点积感知相对位置。

前置知识：第01章矩阵，二维旋转 sin/cos，内积。

## 2. 直觉、数学与手算

Embedding W∈R^(V×D)，ids [B,T] 查行→[B,T,D]。ID重复两次，梯度累加到同一行。RoPE 对二维对 (a,b) 旋转：(a cosφ−b sinφ,b cosφ+a sinφ)；φ=p·ω。若 p=0 则不变，范数保持。MiniMind 将最后轴前/后半配对而非相邻交错。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
ids = torch.tensor([[2,2,3]])
e = torch.nn.Embedding(8,4)
y = e(ids)  # [1,3,4]
y.sum().backward()  # e.weight.grad[2] 为四个2
```

## 4. 真实源码定位

- [`model/model_minimind.py`](../../study/model/model_minimind.py)：MiniMindModel.embed_tokens / precompute_freqs_cis / apply_rotary_pos_emb。原始对照：[upstream](../../upstream/model/model_minimind.py)。
- [`model/model_minimind.py`](../../study/model/model_minimind.py)：MiniMindModel.forward：start_pos 与频率表切片；MiniMindForCausalLM.tie_word_embeddings。原始对照：[upstream](../../upstream/model/model_minimind.py)。

## 5. 工程实现与边界

频率表 [max_pos,Dh] 是 buffer，不是训练参数；切片 [S:S+T]→[T,Dh]，unsqueeze head 轴后广播 [B,T,H,Dh]。Dh 为偶数。GQA 的 Q/K head 数不同但使用同一位置角。KV cache 中历史 K 已经旋转，不能再次旋转。YaRN 只改变位置外推配方，不保证长文本能力。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 7
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab07`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab07 验证重复 ID 梯度、RoPE 范数和位置0；真实 smoke 验证缓存位置对齐。

## 7. 专家进阶与独立练习

推导 R(p)^T R(q)=R(q−p)，比较 absolute embedding、ALiBi 与 RoPE；查上游 rope_theta=1e6 的含义。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
