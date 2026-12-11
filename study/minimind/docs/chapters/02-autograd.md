# 第02章：自动微分、计算图与反向传播

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

训练的核心不是调用 backward，而是知道 loss 如何沿每条依赖边影响共享参数。推理只需要前向，训练还要保留反向所需中间值。

前置知识：标量导数、函数复合；若不熟悉导数，先把它理解为输入微小变化引起的输出变化。

## 2. 直觉、数学与手算

设 u=wx+b，L=u²。链式法则 ∂L/∂w=2u·x，∂L/∂b=2u。取 w=2,x=3,b=1，则 u=7、L=49、dw=42、db=14。对张量，反向传播是向量-雅可比积而非显式构造完整 Jacobian。

## 3. 从手算到具体实现

配套源码：[fundamentals.py](../../examples/fundamentals.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 逐边推导

前向：weight=2,input=3,bias=1，乘法=6，加法=7，平方=49。反向从标量 loss 的种子梯度1开始；平方局部导数14，加法对两个输入的导数各1，乘法对 weight 的局部导数3。因此 weight 的总梯度为 1×14×1×3=42，bias 梯度14。

| 节点 | forward | backward（上游梯度） |
|---|---:|---:|
| loss | 49 | 1 |
| linear_output | 7 | 14 |
| weight | 2 | 42 |
| bias | 1 | 14 |

数值差分 [L(w+ε)−L(w−ε)]/(2ε)，ε=1e−5，在 FP64 下应接近42。差分不等同实际反向传播，步长太小会受浮点舍入影响；只用于小规模参考。重新 forward 后再 backward 且不清零，weight.grad 变84，不是42；同一图重复反传另需 retain_graph，不应混淆。

```python
weight: torch.Tensor = torch.tensor(2., requires_grad=True)
linear_output: torch.Tensor = weight * 3 + 1
loss: torch.Tensor = linear_output.square()
manual_gradient: float = 2 * linear_output.item() * 3
loss.backward()
```

`lab02` 对照手动梯度、有限差分与 autograd；实际 MiniMind 在 train_epoch 中由 CE 的标量反传到整个网络。残差 y=x+f(x) 的梯度含恒等路径 I+J_f，不能说梯度只走 FFN。

## 4. 真实源码定位

- [`trainer/train_pretrain.py`](../../study/trainer/train_pretrain.py)：train_epoch：scaler.scale(loss).backward() 与 optimizer.zero_grad。原始对照：[upstream](../../upstream/trainer/train_pretrain.py)。
- [`model/model_minimind.py`](../../study/model/model_minimind.py)：MiniMindBlock.forward：两条 residual 路径；LM loss 经所有层回传。原始对照：[upstream](../../upstream/model/model_minimind.py)。

## 5. 工程实现与边界

叶子参数 .grad 默认累加；非叶子激活需 retain_grad 才直接观察。detach 切断当前 tensor 的计算图但可能共享存储；no_grad 控制上下文记录，inference_mode 更严格，不能将其 tensor 随意混入需要保存的训练图。原地修改可能破坏版本计数；训练显存包含保存的激活。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 2
```

完整实现：[examples/fundamentals.py](../../examples/fundamentals.py) 中的 `lab02`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab02 检查 L、dw、db 和中间 u.grad 的手算值；再连续调用两次独立 forward/backward，不 zero_grad 应观察梯度累加。

## 7. 专家进阶与独立练习

解释 residual 的恒等梯度路径；比较 activation checkpoint 重算与保存激活的取舍。

**练习与答案。** 将 bias 改为−1，手算 loss、dw、db。答案 u=5，L=25，dw=30，db=10。用两次新 forward 观察 dw=60；再清理 grad 观察回到30。进阶：解释 detach 后哪条边断开，为什么保留中间激活会占内存。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
