# 第10章：Decoder-only Transformer 完整结构

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

把独立算子连接为端到端语言模型；掌握残差、层重复、共享权重和 logits 的位置。

前置知识：第07–09章。

## 2. 直觉、数学与手算

x₀=Embedding(ids)，u=x+Attn(Norm(x))，x'=u+FFN(Norm(u))；重复 L 层。logits=Norm(x_L)W_vocab^T，形状[B,T,V]。若 V=16,D=32，tied head 与 embedding 共用512个参数，而非1024。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
from examples.course_labs import TinyLM
m = TinyLM(vocab=16,d=32,layers=2)
ids = torch.tensor([[1,3,4,2]])
logits = m(ids)  # [1,4,16]
```

## 4. 真实源码定位

- [`model/model_minimind.py`](../../study/model/model_minimind.py)：MiniMindConfig → MiniMindForCausalLM → MiniMindModel → MiniMindBlock。原始对照：[upstream](../../upstream/model/model_minimind.py)。
- [`model/model_minimind.py`](../../study/model/model_minimind.py)：lm_head、weight tying、MoeCausalLMOutputWithPast。原始对照：[upstream](../../upstream/model/model_minimind.py)。

## 结构导航

见 [架构图](../architecture.md) 与 [张量契约](../tensor-shapes.md)，按 embedding → block×L → norm → LM head 逐个追踪。

## 5. 工程实现与边界

pre-norm 在子层前归一化，残差必须同形。模型返回 logits 而非直接返回 token；训练通过 labels 算 loss，推理选择最后位置采样。教学 TinyLM 缺少上游 Q/K RMSNorm、MoE、持久 cache 等细节，不可直接加载 MiniMind 权重。真实 smoke 使用原版类。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 10
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab10`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab10 改最后一个 token，验证更早 logits 不变；运行 python -m examples.minimind_smoke 检查真实模型。

## 7. 专家进阶与独立练习

逐层记录参数量、激活、attention/FFN FLOPs；研究增加深度和宽度的不同瓶颈。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
