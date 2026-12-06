# 第11章：MoE、专家路由与负载均衡

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

稀疏激活使总参数量与每 token 激活参数量可以分离，但会引入路由、负载偏斜与跨设备通信问题。

前置知识：FFN、softmax、topk、索引、scatter/gather。

## 2. 直觉、数学与手算

x [B,T,D] flatten→[N,D]；gate logits [N,E]，top-k 权重/索引[N,K]。若三个概率 [.6,.3,.1]、K=2，选中归一化权重[2/3,1/3]，输出为两个 expert 输出加权和。load-balancing 可用 E·Σ_e f_e p_e（不同实现的 slot 归约有区别）。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
gate = torch.nn.Linear(4,3,bias=False)
experts = torch.nn.ModuleList([torch.nn.Linear(4,4) for _ in range(3)])
from examples.course_labs import sparse_moe
y,aux = sparse_moe(torch.randn(6,4),gate,experts,k=2)
```

## 4. 真实源码定位

- [`model/model_minimind.py`](../../study/model/model_minimind.py)：MOEFeedForward.forward：topk、index_add_、aux_loss、top1 straight-through。原始对照：[upstream](../../upstream/model/model_minimind.py)。
- [`trainer/trainer_utils.py`](../../study/trainer/trainer_utils.py)：get_model_params：总参数与 active 参数估算。原始对照：[upstream](../../upstream/trainer/trainer_utils.py)。

## 5. 工程实现与边界

topk 索引不可微，选中概率可微。上游 top1 特殊直通权重前向为1而反向保留 router 梯度；教学 k>=2 路径不等价该策略。空 expert 零依赖用于减少 DDP unused 参数问题；实际 expert parallel 涉及 all-to-all、capacity 与负载。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 11
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab11`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab11 检查 router 梯度和输出 shape；真实 smoke 同时构造 MoE 小模型，检查 aux_loss/梯度。

## 7. 专家进阶与独立练习

统计每 expert token count、最大/均值负载和路由熵；比较 dense 与 MoE 的总/激活参数、真实吞吐。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
