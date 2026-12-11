# 第09章：RMSNorm、SiLU、SwiGLU 与 FFN

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

Attention 跨 token 混合信息，FFN 在每个 token 上变换特征，Norm 稳定信号尺度；三个组件职责不同。

前置知识：均方根、激活函数、线性层、逐元素乘法。

## 2. 直觉、数学与手算

RMSNorm(x)=w⊙x/√(mean(x²)+ε)。x=[3,4]、w=1、ε=0，RMS=√12.5，输出约[.8485,1.1314]。SiLU(x)=xσ(x)。SwiGLU: W_down(SiLU(W_gate x)⊙W_up x)。两路 [B,T,I] 逐元素相乘，再映射回 D。

## 3. 从手算到具体实现

配套源码：[model_architecture.py](../../examples/model_architecture.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 拆解真实计算

RMSNorm 输入 [3,4]，均方=(9+16)/2=12.5，逆 RMS≈0.282843，归一化为 [0.848528,1.131371]（ε=0、weight=1）。LayerNorm 还减均值，RMSNorm 不做中心化。若输入全零，ε=0 会除零，正式实现 ε>0。

SwiGLU 用三张矩阵。手算简化 D=I=2，gate/up/down 均为 I₂，输入 [1,2]。gate=[1,2]；SiLU=[1σ(1),2σ(2)]≈[.731059,1.761594]；up=[1,2]；逐元素相乘得 [.731059,3.523188]，down 不变。不是将两张 [B,T,I] 矩阵相乘。

```python
gate_states: torch.Tensor = gate_projection(hidden_states)  # [...,D] -> [...,I]
activated_gate_states: torch.Tensor = gate_states * gate_states.sigmoid()
up_projected_states: torch.Tensor = up_projection(hidden_states)
gated_states: torch.Tensor = activated_gate_states * up_projected_states
output_states: torch.Tensor = down_projection(gated_states)
```

该片段对应 SwiGLU.forward 的具名中间变量。lab09 将权重设为单位阵，与 F.silu 和手算对照，检查三路有限梯度。实际 MiniMind 默认 intermediate_size 与教程不同，见 [真实张量契约](../tensor-shapes.md)。

## 4. 真实源码定位

- [`model/model_minimind.py`](../../study/model/model_minimind.py)：RMSNorm.norm/forward、FeedForward.forward。原始对照：[upstream](../../upstream/model/model_minimind.py)。
- [`model/model_minimind.py`](../../study/model/model_minimind.py)：MiniMindConfig.intermediate_size、MiniMindBlock.forward。原始对照：[upstream](../../upstream/model/model_minimind.py)。

## 5. 工程实现与边界

RMSNorm 不减均值，参数 [D] 广播最后轴；上游先 FP32 归一化后 cast 回输入 dtype。gated FFN 需三张矩阵，参数约3DI（无 bias），计算约6BTDI FLOPs（不计激活）。默认 D=768、I=2432，不能把 I 当成 head_dim。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 9
```

完整实现：[examples/model_architecture.py](../../examples/model_architecture.py) 中的 `lab09`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab09 用手算对照 RMSNorm，再验证 FFN 输出 shape 与有限梯度。

## 7. 专家进阶与独立练习

对比 LayerNorm/RMSNorm、GELU/SwiGLU；说明 FFN 宽度和 gating 如何改变参数、训练 FLOPs 与端侧延迟。

**练习与答案。** D=4,I=8，三个无 bias 矩阵共3×4×8=96参数。对于 x=0 且正 ε，RMSNorm 输出0；weight 仍是可训练参数。验收：逐步写出 gate/up/down shape 与权重维度，解释逐元素门控及残差同形。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
