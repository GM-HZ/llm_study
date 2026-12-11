# 第07章：Embedding 与旋转位置编码 RoPE

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

ID 不自带语义距离或位置信息；Embedding 提供可学习向量，RoPE 让 Q/K 点积感知相对位置。

前置知识：第01章矩阵，二维旋转 sin/cos，内积。

## 2. 直觉、数学与手算

Embedding W∈R^(V×D)，ids [B,T] 查行→[B,T,D]。ID重复两次，梯度累加到同一行。RoPE 对二维对 (a,b) 旋转：(a cosφ−b sinφ,b cosφ+a sinφ)；φ=p·ω。若 p=0 则不变，范数保持。MiniMind 将最后轴前/后半配对而非相邻交错。

## 3. 从手算到具体实现

配套源码：[model_architecture.py](../../examples/model_architecture.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 从查表到二维旋转

词表权重 [V,D]，input_ids=[2,2,3]；取三行得到 [1,3,D]。若 loss=sum(embedding)，ID2 的行被用两次，每个特征梯度2；ID3 梯度1，未使用行0。整数索引本身不求梯度。

RoPE: 对二维 (a,b)，R(φ)=[[cosφ,−sinφ],[sinφ,cosφ]]，RᵀR=I。取 (1,2)、位置1、逆频率1：输出 (cos1−2sin1, sin1+2cos1)≈(−1.14264,1.92208)，范数²仍5。Dh=4 时频率索引 [0,2]、base=10000，逆频率 [1,.01]；对每个位置 p 生成 [p,.01p]，复制到两半 [T,Dh] 以配对前后半特征。

推导相对位置：Q'=R(p)Q、K'=R(q)K，Q'ᵀK'=QᵀR(p)ᵀR(q)K=QᵀR(q−p)K。由于同一二维频率的旋转相加，相对差保留；不是直接把绝对位置 ID 加到 embedding。lab07 比较 p=2,q=5 与相对3的点积。

```python
head_states: torch.Tensor = torch.tensor([[[[1.,2.]]]])
positions: torch.Tensor = torch.tensor([1])
rotated_states: torch.Tensor = rope(head_states, positions)
```

教学 base=10000，与固定 MiniMind 实际 rope_theta 配置区分；上游布局 [B,T,H,Dh]，这里 [B,H,T,Dh]，通过对应 transpose 理解而非照搬。

## 4. 真实源码定位

- [`model/model_minimind.py`](../../study/model/model_minimind.py)：MiniMindModel.embed_tokens / precompute_freqs_cis / apply_rotary_pos_emb。原始对照：[upstream](../../upstream/model/model_minimind.py)。
- [`model/model_minimind.py`](../../study/model/model_minimind.py)：MiniMindModel.forward：start_pos 与频率表切片；MiniMindForCausalLM.tie_word_embeddings。原始对照：[upstream](../../upstream/model/model_minimind.py)。

## 5. 工程实现与边界

频率表 [max_pos,Dh] 是 buffer，不是训练参数；切片 [S:S+T]→[T,Dh]，unsqueeze head 轴后广播 [B,T,H,Dh]。Dh 为偶数。GQA 的 Q/K head 数不同但使用同一位置角。KV cache 中历史 K 已经旋转，不能再次旋转。YaRN 只改变位置外推配方，不保证长文本能力。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 7
```

完整实现：[examples/model_architecture.py](../../examples/model_architecture.py) 中的 `lab07`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab07 验证重复 ID 梯度、RoPE 范数和位置0；真实 smoke 验证缓存位置对齐。

## 7. 专家进阶与独立练习

推导 R(p)^T R(q)=R(q−p)，比较 absolute embedding、ALiBi 与 RoPE；查上游 rope_theta=1e6 的含义。

**练习与答案。** 位置0 的旋转为 I；位置差为0 时内积等于原始 QᵀK。为何缓存 K 不再旋转？它已经使用原绝对位置编码，重新旋转会改变相对角度。验收：独立推导 R(p)ᵀR(q)，并解释 Dh 为偶数。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
