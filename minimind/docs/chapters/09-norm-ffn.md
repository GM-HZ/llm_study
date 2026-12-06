# 第09章：RMSNorm、SiLU、SwiGLU 与 FFN

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

Attention 跨 token 混合信息，FFN 在每个 token 上变换特征，Norm 稳定信号尺度；三个组件职责不同。

前置知识：均方根、激活函数、线性层、逐元素乘法。

## 2. 直觉、数学与手算

RMSNorm(x)=w⊙x/√(mean(x²)+ε)。x=[3,4]、w=1、ε=0，RMS=√12.5，输出约[.8485,1.1314]。SiLU(x)=xσ(x)。SwiGLU: W_down(SiLU(W_gate x)⊙W_up x)。两路 [B,T,I] 逐元素相乘，再映射回 D。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
from examples.course_labs import RMS, SwiGLU
x = torch.tensor([[3.,4.]])
y = SwiGLU(2,6)(RMS(2)(x))
# [1,2] -> [1,6] -> [1,2]
```

## 4. 真实源码定位

- [`model/model_minimind.py`](../../study/model/model_minimind.py)：RMSNorm.norm/forward、FeedForward.forward。原始对照：[upstream](../../upstream/model/model_minimind.py)。
- [`model/model_minimind.py`](../../study/model/model_minimind.py)：MiniMindConfig.intermediate_size、MiniMindBlock.forward。原始对照：[upstream](../../upstream/model/model_minimind.py)。

## 5. 工程实现与边界

RMSNorm 不减均值，参数 [D] 广播最后轴；上游先 FP32 归一化后 cast 回输入 dtype。gated FFN 需三张矩阵，参数约3DI（无 bias），计算约6BTDI FLOPs（不计激活）。默认 D=768、I=2432，不能把 I 当成 head_dim。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 9
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab09`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab09 用手算对照 RMSNorm，再验证 FFN 输出 shape 与有限梯度。

## 7. 专家进阶与独立练习

对比 LayerNorm/RMSNorm、GELU/SwiGLU；说明 FFN 宽度和 gating 如何改变参数、训练 FLOPs 与端侧延迟。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
