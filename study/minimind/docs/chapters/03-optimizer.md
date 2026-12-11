# 第03章：SGD、AdamW 与学习率调度

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

梯度指出局部下降方向，但实际更新量由优化器、学习率、动量与正则决定。相同模型和数据更换 optimizer 后训练轨迹也会改变。

前置知识：第02章，向量逐元素运算、指数滑动平均。

## 2. 直觉、数学与手算

SGD: θ←θ−ηg。Adam: m_t=β₁m_{t−1}+(1−β₁)g_t，v_t=β₂v_{t−1}+(1−β₂)g_t²，经偏差校正后用 m̂/(√v̂+ε) 更新。AdamW 将 weight decay 与梯度更新分开。取 θ=2、L=(θ−1)²、η=.1，SGD 得1.8；AdamW 首步 β=.9/.999、decay=.1 得约1.88。

## 3. 从手算到具体实现

配套源码：[fundamentals.py](../../examples/fundamentals.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### AdamW 的逐步数值（第一步）

取标量 θ=2，g=2，m₀=v₀=0，β₁=.9、β₂=.999，η=.1，λ=.1。逐步计算：

| 步骤 | 公式 | 数值 |
|---|---|---:|
| 一阶矩 | .9×0+.1×2 | 0.2 |
| 二阶矩 | .999×0+.001×4 | 0.004 |
| 一阶偏差校正 | .2/(1−.9¹) | 2 |
| 二阶偏差校正 | .004/(1−.999¹) | 4 |
| 解耦衰减 | 2×(1−.1×.1) | 1.98 |
| 自适应更新 | .1×2/(√4+ε) | 约0.1 |
| 参数 | 1.98−更新量 | 约1.88 |

后续步骤的 m/v 不归零；bias correction 随 step 改变，step 必须从1起。AdamW 的 decay 直接作用参数，而不是在 moment 前把 λθ 加入梯度。通常不对 optimizer 更新本身求梯度。

```python
parameter: torch.Tensor = torch.tensor([2.], dtype=torch.float64)
gradient: torch.Tensor = torch.tensor([2.], dtype=torch.float64)
first_moment: torch.Tensor = torch.zeros_like(parameter)
second_moment: torch.Tensor = torch.zeros_like(parameter)
updated_parameter, first_moment, second_moment = adamw_reference_update(
    parameter, gradient, first_moment, second_moment, step=1, learning_rate=.1
)
```

参考函数显式拆出各矩和更新；lab03 使用相同的三组固定梯度对照实际 torch.optim.AdamW，不依赖一次近似巧合。真实调度见 trainer_utils.get_lr；第14章区分 microstep 与 optimizer update。

## 4. 真实源码定位

- [`trainer/trainer_utils.py`](../../study/trainer/trainer_utils.py)：get_lr：线性 warmup 可选，cosine 衰减最低0.1×峰值。原始对照：[upstream](../../upstream/trainer/trainer_utils.py)。
- [`trainer/train_pretrain.py`](../../study/trainer/train_pretrain.py)：train_epoch：修改 param_group lr，unscale、clip、step、update。原始对照：[upstream](../../upstream/trainer/train_pretrain.py)。

## 5. 工程实现与边界

AdamW 的 m/v 通常与参数同形；以 FP32 粗估两个 moment 额外8字节/参数，实际依 optimizer dtype/分片而变。学习率调度计数要区分 microstep 与 optimizer step。梯度裁剪在 unscale 之后；权重衰减对 norm/bias 是否应用是配方选择。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 3
```

完整实现：[examples/fundamentals.py](../../examples/fundamentals.py) 中的 `lab03`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab03 检查 SGD/AdamW 首步及 cosine 端点；将 lr 改大观察震荡但不要以单样本收敛速度推断模型质量。

## 7. 专家进阶与独立练习

对比 AdamW、Muon、SGD 的状态量、通信和收敛；定义相同 token 预算而非相同墙钟时间的实验。

**练习与答案。** θ=2、g=2，若 weight_decay=0，则首步参数约1.9；SGD 同梯度更新到1.8。为什么两者不同？AdamW 首步校正后的梯度被 RMS 缩放，SGD 直接乘梯度。独立写出 reference update，验证三步而非仅第一步。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
