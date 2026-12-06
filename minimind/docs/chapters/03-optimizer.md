# 第03章：SGD、AdamW 与学习率调度

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

梯度指出局部下降方向，但实际更新量由优化器、学习率、动量与正则决定。相同模型和数据更换 optimizer 后训练轨迹也会改变。

前置知识：第02章，向量逐元素运算、指数滑动平均。

## 2. 直觉、数学与手算

SGD: θ←θ−ηg。Adam: m_t=β₁m_{t−1}+(1−β₁)g_t，v_t=β₂v_{t−1}+(1−β₂)g_t²，经偏差校正后用 m̂/(√v̂+ε) 更新。AdamW 将 weight decay 与梯度更新分开。取 θ=2、L=(θ−1)²、η=.1，SGD 得1.8；AdamW 首步 β=.9/.999、decay=.1 得约1.88。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
opt.zero_grad(set_to_none=True)
loss.backward()
opt.step()
```

## 4. 真实源码定位

- [`trainer/trainer_utils.py`](../../study/trainer/trainer_utils.py)：get_lr：线性 warmup 可选，cosine 衰减最低0.1×峰值。原始对照：[upstream](../../upstream/trainer/trainer_utils.py)。
- [`trainer/train_pretrain.py`](../../study/trainer/train_pretrain.py)：train_epoch：修改 param_group lr，unscale、clip、step、update。原始对照：[upstream](../../upstream/trainer/train_pretrain.py)。

## 5. 工程实现与边界

AdamW 的 m/v 通常与参数同形；以 FP32 粗估两个 moment 额外8字节/参数，实际依 optimizer dtype/分片而变。学习率调度计数要区分 microstep 与 optimizer step。梯度裁剪在 unscale 之后；权重衰减对 norm/bias 是否应用是配方选择。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 3
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab03`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab03 检查 SGD/AdamW 首步及 cosine 端点；将 lr 改大观察震荡但不要以单样本收敛速度推断模型质量。

## 7. 专家进阶与独立练习

对比 AdamW、Muon、SGD 的状态量、通信和收敛；定义相同 token 预算而非相同墙钟时间的实验。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
