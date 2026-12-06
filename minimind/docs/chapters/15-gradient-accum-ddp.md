# 第15章：梯度累积、混合精度与分布式 DDP

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

小显存不能直接容纳大 batch，可以分 microbatch 累积；多 GPU DDP 通过数据并行提升吞吐，而不是合并成一张大显存卡。

前置知识：第02–04、14章，进程、rank、collective。

## 2. 直觉、数学与手算

若两个等大且等有效 token 的 microbatch loss 分别 L₁,L₂，则 (∇L₁+∇L₂)/2=∇((L₁+L₂)/2)。DDP 通常 all-reduce 并平均各 rank 梯度；B_global=B_micro·A·W。若有效 token 数不同则应按计数加权。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
for x,y in microbatches:
    (criterion(model(x),y)/A).backward()
optimizer.step()
# DDP 可在非末尾 microstep 用 no_sync，需正确同步边界。
```

## 4. 真实源码定位

- [`trainer/train_pretrain.py`](../../study/trainer/train_pretrain.py)：DistributedDataParallel、DistributedSampler、GradScaler、accumulation_steps。原始对照：[upstream](../../upstream/trainer/train_pretrain.py)。
- [`trainer/trainer_utils.py`](../../study/trainer/trainer_utils.py)：init_distributed_mode、setup_seed。原始对照：[upstream](../../upstream/trainer/trainer_utils.py)。

## 5. 工程实现与边界

RANK 是全局进程编号，LOCAL_RANK 为节点内 GPU 编号，WORLD_SIZE 为总进程数；NCCL collective 顺序必须匹配。DP 每 rank 仍存完整权重，FSDP/ZeRO 才切分状态。上游累积未强制 no_sync，通信开销可能较高；FP16 要先 unscale 再 clip。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 15
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab15`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab15 验证全 batch 与等大 microbatch 的梯度等价；多卡本地按 local-validation.md 的 torchrun 命令单独验证。

## 7. 专家进阶与独立练习

比较 DDP、TP、PP、FSDP 的局部/global shape、collective、显存和吞吐；检查末尾 batch 与不均衡 token。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
