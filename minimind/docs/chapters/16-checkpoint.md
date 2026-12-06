# 第16章：Checkpoint、断点续训与评测

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

仅保存权重可以推理或继续训练，但不等同精确恢复。训练状态包括优化器、调度器、随机流、数据游标和未提交梯度。

前置知识：state_dict、文件 I/O、随机数生成器。

## 2. 直觉、数学与手算

若 θ_t 相同但 AdamW m_t/v_t 或下一样本不同，则 θ_{t+1} 通常不同。恢复正确性的判据是连续训练与保存/恢复在同配置、同 batch 下的下一步 loss 和参数在规定容差内一致。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),
            'rng':torch.get_rng_state(),'step':step}, path)
# 读取可信本地文件；先恢复权重/optimizer/RNG，再生成下一 batch。
```

## 4. 真实源码定位

- [`trainer/trainer_utils.py`](../../study/trainer/trainer_utils.py)：lm_checkpoint、SkipBatchSampler：原版恢复状态与 step 换算。原始对照：[upstream](../../upstream/trainer/trainer_utils.py)。
- [`trainer/train_pretrain.py`](../../study/trainer/train_pretrain.py)：from_resume 与保存时机。原始对照：[upstream](../../upstream/trainer/train_pretrain.py)。
- [`eval_llm.py`](../../study/eval_llm.py)：交互评估入口。原始对照：[upstream](../../upstream/eval_llm.py)。

## 5. 工程实现与边界

临时文件+os.replace 能减少半写文件风险，但不能保证多个文件作为事务。原版 resume 不含完整 RNG/数据游标/未提交梯度，GPU 数变更的 step 换算不是严格轨迹复现。模型结构与 tokenizer 版本必须保存；不要加载不可信 pickle/checkpoint。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 16
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab16`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab16 对照连续训练与恢复下一步，包含 CPU RNG 和 AdamW；真实 smoke 验证 state_dict roundtrip；实际 trainer 的精确恢复需自行对照。

## 7. 专家进阶与独立练习

实现仅 optimizer 边界 checkpoint，记录 CUDA RNG、sampler 状态、调度器与 scaler；验证断点前后数据顺序和误差。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
