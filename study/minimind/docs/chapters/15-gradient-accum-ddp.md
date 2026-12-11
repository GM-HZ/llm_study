# 第15章：梯度累积、混合精度与分布式 DDP

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

小显存不能直接容纳大 batch，可以分 microbatch 累积；多 GPU DDP 通过数据并行提升吞吐，而不是合并成一张大显存卡。

前置知识：第02–04、14章，进程、rank、collective。

## 2. 直觉、数学与手算

若两个等大且等有效 token 的 microbatch loss 分别 L₁,L₂，则 (∇L₁+∇L₂)/2=∇((L₁+L₂)/2)。DDP 通常 all-reduce 并平均各 rank 梯度；B_global=B_micro·A·W。若有效 token 数不同则应按计数加权。

## 3. 从手算到具体实现

配套源码：[pretraining.py](../../examples/pretraining.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 为什么等大累积等于完整 batch

设同一参数下每样本梯度 g₁…g₄。full batch mean 梯度=(g₁+g₂+g₃+g₄)/4。两个 microbatch 各2个样本，分别 mean 后除2再累加，得到同一式。前提是每段相同参数、无影响对照的随机性、归约分母匹配。若有效 token 分别1和3，平均梯度为2和4，则简单平均3，按全部4 token 的目标应为(1×2+3×4)/4=3.5。

DDP 每 rank 保存模型副本、处理局部数据。若 rank0/rank1 梯度分别 [2,4]、[6,8]，all-reduce sum 得 [8,12]，除 world_size=2 得 [4,6]。分布式训练需正确处理全局有效 token 数，而不是一概假设每 rank 等权等于全局 token mean。

```python
rank_gradients: torch.Tensor = torch.tensor([[2.,4.],[6.,8.]])
global_average: torch.Tensor = rank_gradients.mean(dim=0)
```

lab15 以 CPU 单进程分别计算 rank 梯度，再 stack/mean 与全 batch 对照；不启动真实通信。真正 NCCL/RCCL/Gloo 由实际设备和现有工程支持决定，按需用 torchrun 验证，不新建多后端抽象。

## 4. 真实源码定位

- [`trainer/train_pretrain.py`](../../study/trainer/train_pretrain.py)：DistributedDataParallel、DistributedSampler、GradScaler、accumulation_steps。原始对照：[upstream](../../upstream/trainer/train_pretrain.py)。
- [`trainer/trainer_utils.py`](../../study/trainer/trainer_utils.py)：init_distributed_mode、setup_seed。原始对照：[upstream](../../upstream/trainer/trainer_utils.py)。

## 5. 工程实现与边界

RANK 是全局进程编号，LOCAL_RANK 为节点内 GPU 编号，WORLD_SIZE 为总进程数；NCCL collective 顺序必须匹配。DP 每 rank 仍存完整权重，FSDP/ZeRO 才切分状态。上游累积未强制 no_sync，通信开销可能较高；FP16 要先 unscale 再 clip。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 15
```

完整实现：[examples/pretraining.py](../../examples/pretraining.py) 中的 `lab15`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab15 验证全 batch 与等大 microbatch 的梯度等价；多卡本地按 local-validation.md 的 torchrun 命令单独验证。

## 7. 专家进阶与独立练习

比较 DDP、TP、PP、FSDP 的局部/global shape、collective、显存和吞吐；检查末尾 batch 与不均衡 token。

**练习与答案。** 每 rank batch=2、A=4、world_size=2，满窗口全局16条样本。显存是否等于8倍单卡容量？不，DDP 复制权重与优化器状态；分片由 FSDP/ZeRO 等提供。验收：独立证明等价条件及不等 token 反例。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
