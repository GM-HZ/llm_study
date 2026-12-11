# 第14章：完整训练循环与学习率调度

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

把数据、模型和优化器串成可复现系统。训练循环管理状态、进度、loss、日志、保存与错误恢复。

前置知识：第02–13章，epoch、step、batch 与训练/评估模式。

## 2. 直觉、数学与手算

完整窗口 global_batch=B_micro×A×world_size。每 microstep loss/A.backward；边界再 clip、step、zero_grad。LR warmup/余弦调度按选择的计数单位；上游 get_lr 使用 microstep。例 B=2,A=4,W=2，每次完整更新16条样本。

## 3. 从手算到具体实现

配套源码：[pretraining.py](../../examples/pretraining.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 一次训练循环到底改变哪些状态

forward 读取当前参数，CE 构造标量，backward 累积 .grad，optimizer.step 更新参数及优化器状态，zero_grad 清空梯度。学习率属于 optimizer 的参数组，不是模型参数。

lab14 取5个等有效 token 的 microbatch，累积 A=2。实际窗口：[1,2]、[3,4]、[5]；对应分母2、2、1，optimizer 共3次更新，避免最后窗口只有1次却仍除2。教学调度按更新步数，一次 warmup 到峰值 .005，后续余弦因子 .55、.1，学习率 .00275、.0005。真实上游使用自己的 microstep 调度和尾部缩放，必须保留差异。

```python
actual_window_size: int = min(accumulation_steps, remaining_microsteps)
optimizer.zero_grad(set_to_none=True)
for input_ids in current_window:
    logits: torch.Tensor = model(input_ids)
    loss: torch.Tensor = next_token_loss(logits, input_ids)
    (loss / actual_window_size).backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
optimizer.step()
```

该片段用于说明窗口控制；完整运行上下文见 pretraining.lab14。有效目标数量不等时需按 token 加权（第15章），而非简单窗口均值。真实 trainer 仍由 run_stage 调用，避免自建通用训练框架。

## 4. 真实源码定位

- [`trainer/train_pretrain.py`](../../study/trainer/train_pretrain.py)：__main__ → train_epoch：环境/模型/数据/AMP/DDP/保存。原始对照：[upstream](../../upstream/trainer/train_pretrain.py)。
- [`trainer/trainer_utils.py`](../../study/trainer/trainer_utils.py)：get_lr、lm_checkpoint、SkipBatchSampler。原始对照：[upstream](../../upstream/trainer/trainer_utils.py)。

## 真实循环时序

见 [训练时序](../training-sequence.md)，从 DataLoader → model → CE/aux → scaler → optimizer → checkpoint；不要把示意循环当作完整上游实现。

## 5. 工程实现与边界

每次更新前检查 loss/gradient finite，记录实际学习率和累积边界。训练中暂时 eval 保存后需恢复 train。日志 .item() 会同步 GPU；频繁保存可能成为 I/O 瓶颈。尾部不足 A 的窗口缩放及 checkpoint 是否在边界，是现有实现的重要研究项。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 14
```

完整实现：[examples/pretraining.py](../../examples/pretraining.py) 中的 `lab14`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab14 独立完整训练循环；tools/run_stage.py pretrain 将实际 trainer 日志与退出码落到 workspace/logs。

## 7. 专家进阶与独立练习

用同一数据改累积步数，确认学习率计数、有效 token 数、optimizer update 数和 checkpoint 恢复是否一致。

**练习与答案。** 若7次 microstep、A=3，更新数 ceil(7/3)=3，窗口大小3/3/1。若每次 backward 后立即 zero_grad，将只保留最后 microbatch 的梯度或丢失全部梯度。验收：能打印更新次数、LR、梯度累积边界，并区分教学调度与上游行为。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
