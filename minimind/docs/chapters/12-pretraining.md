# 第12章：参数初始化与 Next Token Prediction 预训练

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

从随机初始化学习条件分布是基础模型形成的过程。小模型训练跑通和大规模语言能力形成是不同目标。

前置知识：模型、Loss、优化器、Dataset。

## 2. 直觉、数学与手算

最大似然目标 L=−Σ_t log pθ(x_{t+1}|x_{≤t})/N_valid。均匀词表 V=6400 时参考 CE≈ln6400≈8.76；真实初始化不必均匀。Dense 预训练粗略算量 C≈6ND（这里 N 为参数、D 为 token 数，不同于 hidden D）。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
from examples.course_labs import train_tiny
model,losses = train_tiny(24)
print(losses[0],losses[-1])
# 零预训练权重；固定合成数据，仅验证过拟合。
```

## 4. 真实源码定位

- [`trainer/trainer_utils.py`](../../study/trainer/trainer_utils.py)：init_model：from_weight=none 不加载已有权重。原始对照：[upstream](../../upstream/trainer/trainer_utils.py)。
- [`trainer/train_pretrain.py`](../../study/trainer/train_pretrain.py)：配置、训练循环与保存。原始对照：[upstream](../../upstream/trainer/train_pretrain.py)。
- [`model/model_minimind.py`](../../study/model/model_minimind.py)：MiniMindForCausalLM.__init__ / post_init。原始对照：[upstream](../../upstream/model/model_minimind.py)。

## 5. 工程实现与边界

注意随机 seed、初始化方差、权重绑定与精度。数据 token 预算决定训练资源，不能只用 epoch 衡量；短序列 padding 还会浪费计算。先用几十条数据验证 CE 下降、参数更新、loss finite，再扩大数据。真正效果要看独立验证集，而不是训练集过拟合。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 12
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab12`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab12 完整训练独立 TinyLM；真实 stage pretrain 用固定词表与合成 JSONL，从 none 权重开始生成 .pth。

## 7. 专家进阶与独立练习

固定模型改 token 数、固定 token 改参数量；记录 loss、tokens/s、FLOPs、有效监督 token 与 wall time。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
