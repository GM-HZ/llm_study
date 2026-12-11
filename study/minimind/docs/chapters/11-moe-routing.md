# 第11章：MoE、专家路由与负载均衡

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

稀疏激活使总参数量与每 token 激活参数量可以分离，但会引入路由、负载偏斜与跨设备通信问题。

前置知识：FFN、softmax、topk、索引、scatter/gather。

## 2. 直觉、数学与手算

x [B,T,D] flatten→[N,D]；gate logits [N,E]，top-k 权重/索引[N,K]。若三个概率 [.6,.3,.1]、K=2，选中归一化权重[2/3,1/3]，输出为两个 expert 输出加权和。load-balancing 可用 E·Σ_e f_e p_e（不同实现的 slot 归约有区别）。

## 3. 从手算到具体实现

配套源码：[model_architecture.py](../../examples/model_architecture.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 确定性路由、加权输出和均衡梯度

N=1,D=2,E=3,K=2。输入 [1,0]，router logits=[ln.6,ln.3,ln.1]，softmax 概率 [.6,.3,.1]。三个 expert 设为 I、2I、3I，输出分别 [1,0]、[2,0]、[3,0]。选前两名，归一权重 [.6/.9,.3/.9]=[2/3,1/3]，合并输出 [4/3,0]。top-k indices=[0,1]（[N,K]），专家 token gather 后加权，通过 index_add 回原 token 行。

教学 load f=[.5,.5,0]（按所有选中槽位平均），p=[.6,.3,.1]，aux=EΣfp=3×(.3+.15)=1.35。上游可能按 slot 归约，必须核对实际实现系数。若总参数较大而每 token 只激活 K 个专家，计算不必随 E 等比增加，但仍要存所有 expert，且路由/通信有额外开销。

```python
combined_states, auxiliary_loss = sparse_moe(
    hidden_states, gate, experts, experts_per_token=2
)
training_loss: torch.Tensor = combined_states.square().mean() + .01 * auxiliary_loss
training_loss.backward()
```

lab11 用固定权重检查输出、aux 和非零 router 梯度。离散选中索引不可直接求导；softmax 及选中权重可微。K=1 再归一化为1会丢失权重梯度，上游 top1 straight-through 是另一路径，教学参考不假装覆盖。

## 4. 真实源码定位

- [`model/model_minimind.py`](../../study/model/model_minimind.py)：MOEFeedForward.forward：topk、index_add_、aux_loss、top1 straight-through。原始对照：[upstream](../../upstream/model/model_minimind.py)。
- [`trainer/trainer_utils.py`](../../study/trainer/trainer_utils.py)：get_model_params：总参数与 active 参数估算。原始对照：[upstream](../../upstream/trainer/trainer_utils.py)。

## 5. 工程实现与边界

topk 索引不可微，选中概率可微。上游 top1 特殊直通权重前向为1而反向保留 router 梯度；教学 k>=2 路径不等价该策略。空 expert 零依赖用于减少 DDP unused 参数问题；实际 expert parallel 涉及 all-to-all、capacity 与负载。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 11
```

完整实现：[examples/model_architecture.py](../../examples/model_architecture.py) 中的 `lab11`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab11 检查 router 梯度和输出 shape；真实 smoke 同时构造 MoE 小模型，检查 aux_loss/梯度。

## 7. 专家进阶与独立练习

统计每 expert token count、最大/均值负载和路由熵；比较 dense 与 MoE 的总/激活参数、真实吞吐。

**练习与答案。** 如果 top2 权重变为相等，输出 [1.5,0]；若 K=1 且输出为 expert0，则 [1,0]。为什么不应只看 aux loss？它只表示一种负载均衡约束，不能证明语言质量或真实吞吐。验收：手算 expert 输出、selected weights、index_add 和 router 梯度存在。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
