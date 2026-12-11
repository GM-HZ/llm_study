# 第13章：Cross Entropy、Mask 与梯度

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

交叉熵是预训练/SFT 的核心监督信号，最常见错误是标签错位、错误 reduction 或把 pad 当目标。

前置知识：第01章 softmax，概率与对数。

## 2. 直觉、数学与手算

单位置 CE=logsumexp(z)−z_y；梯度 p−one_hot(y)，再除有效目标数。logits [1,4,4] 均0，labels=[0,1,-100,2]，shift 后有效目标2，CE=ln4；预测索引2的 label（-100）的 logits 位置1被忽略，最后 logits 无下一目标。

## 3. 从手算到具体实现

配套源码：[pretraining.py](../../examples/pretraining.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 从概率定义推导稳定交叉熵

对预测行 z=[z₀,…,zᵥ₋₁]，pⱼ=exp(zⱼ)/Σexp(zₖ)。真实目标 y 的 NLL=−ln p_y=lnΣexp(zₖ)−z_y。为防止溢出，令 m=max(z)，可等价写成 log(Σexp(zₖ−m))−(z_y−m)。所有指数 ≤1，避免显式计算 exp(1001)；直接对平移后目标相减还可减少大数消减误差。

取3行 logits，标签分别1、−100、0：

| 行 | logits | CE |
|---|---|---|
| 0 | [0,0,0] | ln3≈1.098612 |
| 1 | [4,−2,1] | 忽略 |
| 2 | [1001,1000,999] | ln(1+e⁻¹+e⁻²)≈0.407606 |

两行平均≈0.753109。梯度 ∂CE/∂zⱼ=pⱼ−1[j=y]，再除2；行0梯度 [1/6,−1/3,1/6]，行1全0，行2约[−.16738,.12236,.04502]。对 causal LM 先在 B/T 轴完成 shift，再展平 [N,V]，不能沿 V 移位。

```python
logits: torch.Tensor = torch.tensor([[1001.,1000.,999.]])
target_ids: torch.Tensor = torch.tensor([0], dtype=torch.long)
loss: torch.Tensor = reference_cross_entropy(logits, target_ids)
```

独立实现位于 [fundamentals.py](../../examples/fundamentals.py)，显式 max→exp→sum→log→gather→mean；lab13 与库 CE 在 FP64 上比较前向、梯度、忽略位置与大 logits。训练主线仍使用库 CE，无需为数学学习替换正式 trainer。

## 4. 真实源码定位

- [`model/model_minimind.py`](../../study/model/model_minimind.py)：MiniMindForCausalLM.forward：logits[:-1] 与 labels[1:]、ignore_index=-100。原始对照：[upstream](../../upstream/model/model_minimind.py)。
- [`dataset/lm_dataset.py`](../../study/dataset/lm_dataset.py)：PretrainDataset / SFTDataset：labels 不提前 shift。原始对照：[upstream](../../upstream/dataset/lm_dataset.py)。

## 5. 工程实现与边界

交叉熵接收 logits 而非 softmax 后概率。全 -100 默认 mean 可能 NaN；数据侧拒绝无监督样本。DPO gather 需要合法 ID，mask 应单独处理，不能直接传 -100。多 rank token 数不同，平均各 rank 的 loss 不一定等于全局 token 平均。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 13
```

完整实现：[examples/pretraining.py](../../examples/pretraining.py) 中的 `lab13`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab13 检查 masked 和尾部梯度为0；第01章已有 CE 手算测试；真实 smoke 对比 F.cross_entropy。

## 7. 专家进阶与独立练习

构造两 microbatch 分别1与3个有效 token，比较简单平均与有效 token 加权的 gradient。

**练习与答案。** 所有 logits 加同一常数，softmax/CE 不变；标签全为−100时有效数0，教学参考明确报错而非伪造 loss=0。先手写上述实现，再检查 shift、合法 ID、mask 和两种 dtype。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
