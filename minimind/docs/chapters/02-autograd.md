# 第02章：自动微分、计算图与反向传播

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

训练的核心不是调用 backward，而是知道 loss 如何沿每条依赖边影响共享参数。推理只需要前向，训练还要保留反向所需中间值。

前置知识：标量导数、函数复合；若不熟悉导数，先把它理解为输入微小变化引起的输出变化。

## 2. 直觉、数学与手算

设 u=wx+b，L=u²。链式法则 ∂L/∂w=2u·x，∂L/∂b=2u。取 w=2,x=3,b=1，则 u=7、L=49、dw=42、db=14。对张量，反向传播是向量-雅可比积而非显式构造完整 Jacobian。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
w = torch.tensor(2., requires_grad=True)
u = w * 3 + 1
loss = u.square()
loss.backward()
# w.grad == 42；u 是非叶子，默认不保存 u.grad。
```

## 4. 真实源码定位

- [`trainer/train_pretrain.py`](../../study/trainer/train_pretrain.py)：train_epoch：scaler.scale(loss).backward() 与 optimizer.zero_grad。原始对照：[upstream](../../upstream/trainer/train_pretrain.py)。
- [`model/model_minimind.py`](../../study/model/model_minimind.py)：MiniMindBlock.forward：两条 residual 路径；LM loss 经所有层回传。原始对照：[upstream](../../upstream/model/model_minimind.py)。

## 5. 工程实现与边界

叶子参数 .grad 默认累加；非叶子激活需 retain_grad 才直接观察。detach 切断当前 tensor 的计算图但可能共享存储；no_grad 控制上下文记录，inference_mode 更严格，不能将其 tensor 随意混入需要保存的训练图。原地修改可能破坏版本计数；训练显存包含保存的激活。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 2
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab02`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab02 检查 L、dw、db 和中间 u.grad 的手算值；再连续调用两次独立 forward/backward，不 zero_grad 应观察梯度累加。

## 7. 专家进阶与独立练习

解释 residual 的恒等梯度路径；比较 activation checkpoint 重算与保存激活的取舍。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
