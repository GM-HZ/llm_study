# 第13章：Cross Entropy、Mask 与梯度

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

交叉熵是预训练/SFT 的核心监督信号，最常见错误是标签错位、错误 reduction 或把 pad 当目标。

前置知识：第01章 softmax，概率与对数。

## 2. 直觉、数学与手算

单位置 CE=logsumexp(z)−z_y；梯度 p−one_hot(y)，再除有效目标数。logits [1,4,4] 均0，labels=[0,1,-100,2]，shift 后有效目标2，CE=ln4；预测第2个 label 的位置被忽略，最后 logits 无下一目标。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
logits = torch.zeros(1,4,4,requires_grad=True)
labels = torch.tensor([[0,1,-100,2]])
from examples.tensor_basics import next_token_loss
loss = next_token_loss(logits,labels); loss.backward()
```

## 4. 真实源码定位

- [`model/model_minimind.py`](../../study/model/model_minimind.py)：MiniMindForCausalLM.forward：logits[:-1] 与 labels[1:]、ignore_index=-100。原始对照：[upstream](../../upstream/model/model_minimind.py)。
- [`dataset/lm_dataset.py`](../../study/dataset/lm_dataset.py)：PretrainDataset / SFTDataset：labels 不提前 shift。原始对照：[upstream](../../upstream/dataset/lm_dataset.py)。

## 5. 工程实现与边界

交叉熵接收 logits 而非 softmax 后概率。全 -100 默认 mean 可能 NaN；数据侧拒绝无监督样本。DPO gather 需要合法 ID，mask 应单独处理，不能直接传 -100。多 rank token 数不同，平均各 rank 的 loss 不一定等于全局 token 平均。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 13
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab13`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab13 检查 masked 和尾部梯度为0；第01章已有 CE 手算测试；真实 smoke 对比 F.cross_entropy。

## 7. 专家进阶与独立练习

构造两 microbatch 分别1与3个有效 token，比较简单平均与有效 token 加权的 gradient。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
