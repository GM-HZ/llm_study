# 第14章：完整训练循环与学习率调度

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

把数据、模型和优化器串成可复现系统。训练循环管理状态、进度、loss、日志、保存与错误恢复。

前置知识：第02–13章，epoch、step、batch 与训练/评估模式。

## 2. 直觉、数学与手算

完整窗口 global_batch=B_micro×A×world_size。每 microstep loss/A.backward；边界再 clip、step、zero_grad。LR warmup/余弦调度按选择的计数单位；上游 get_lr 使用 microstep。例 B=2,A=4,W=2，每次完整更新16条样本。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
for step, (ids,labels) in enumerate(loader,1):
    loss = model(ids,labels=labels).loss / A
    loss.backward()
    if step % A == 0:
        optimizer.step(); optimizer.zero_grad()
# 示意：真实循环还需处理末尾、AMP、保存。
```

## 4. 真实源码定位

- [`trainer/train_pretrain.py`](../../study/trainer/train_pretrain.py)：__main__ → train_epoch：环境/模型/数据/AMP/DDP/保存。原始对照：[upstream](../../upstream/trainer/train_pretrain.py)。
- [`trainer/trainer_utils.py`](../../study/trainer/trainer_utils.py)：get_lr、lm_checkpoint、SkipBatchSampler。原始对照：[upstream](../../upstream/trainer/trainer_utils.py)。

## 真实循环时序

见 [训练时序](../training-sequence.md)，从 DataLoader → model → CE/aux → scaler → optimizer → checkpoint；不要把示意循环当作完整上游实现。

## 5. 工程实现与边界

每次更新前检查 loss/gradient finite，记录实际学习率和累积边界。训练中暂时 eval 保存后需恢复 train。日志 .item() 会同步 GPU；频繁保存可能成为 I/O 瓶颈。尾部不足 A 的窗口缩放及 checkpoint 是否在边界，是现有实现的重要研究项。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 14
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab14`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab14 独立完整训练循环；tools/run_stage.py pretrain 将实际 trainer 日志与退出码落到 workspace/logs。

## 7. 专家进阶与独立练习

用同一数据改累积步数，确认学习率计数、有效 token 数、optimizer update 数和 checkpoint 恢复是否一致。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
