# 第16章：Checkpoint、断点续训与评测

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

仅保存权重可以推理或继续训练，但不等同精确恢复。训练状态包括优化器、调度器、随机流、数据游标和未提交梯度。

前置知识：state_dict、文件 I/O、随机数生成器。

## 2. 直觉、数学与手算

若 θ_t 相同但 AdamW m_t/v_t 或下一样本不同，则 θ_{t+1} 通常不同。恢复正确性的判据是连续训练与保存/恢复在同配置、同 batch 下的下一步 loss 和参数在规定容差内一致。

## 3. 从手算到具体实现

配套源码：[pretraining.py](../../examples/pretraining.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 为什么仅恢复权重不够

AdamW 下一步依赖参数、m/v、step 及 LR；数据由 sampler/RNG 决定。举例相同 θ=1,g=1，若 m/v 不同，校正后更新幅度可能不同。若重新生成不同的随机 batch，即使权重与优化器都相同也不是同一训练轨迹。

本章实际参考顺序：

1. 模型执行一步更新，保存 model.state_dict、optimizer.state_dict、CPU RNG、step。
2. 原模型生成下一随机 batch 并更新，作为连续训练对照。
3. 创建新模型/optimizer，读取可信临时文件，恢复权重和状态；在生成下一 batch 前恢复 RNG。
4. 比较 loss、每个 parameter 及 optimizer 的 step/exp_avg/exp_avg_sq（CPU 固定小样例要求精确相等）。

```python
torch.save({
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "rng": torch.get_rng_state(),
    "step": 1,
}, checkpoint_path)
```

该示意不含真实 dataloader 游标、GPU RNG 或未提交梯度。完整脚本 lab16 使用临时目录并自动清理，不新增实验平台。真实 MiniMind 的恢复范围见 trainer_utils.lm_checkpoint，不能把教学精确恢复的结论直接归给上游。

## 4. 真实源码定位

- [`trainer/trainer_utils.py`](../../study/trainer/trainer_utils.py)：lm_checkpoint、SkipBatchSampler：原版恢复状态与 step 换算。原始对照：[upstream](../../upstream/trainer/trainer_utils.py)。
- [`trainer/train_pretrain.py`](../../study/trainer/train_pretrain.py)：from_resume 与保存时机。原始对照：[upstream](../../upstream/trainer/train_pretrain.py)。
- [`eval_llm.py`](../../study/eval_llm.py)：交互评估入口。原始对照：[upstream](../../upstream/eval_llm.py)。

## 5. 工程实现与边界

临时文件+os.replace 能减少半写文件风险，但不能保证多个文件作为事务。原版 resume 不含完整 RNG/数据游标/未提交梯度，GPU 数变更的 step 换算不是严格轨迹复现。模型结构与 tokenizer 版本必须保存；不要加载不可信 pickle/checkpoint。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 16
```

完整实现：[examples/pretraining.py](../../examples/pretraining.py) 中的 `lab16`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab16 对照连续训练与恢复下一步，包含 CPU RNG 和 AdamW；真实 smoke 验证 state_dict roundtrip；实际 trainer 的精确恢复需自行对照。

## 7. 专家进阶与独立练习

实现仅 optimizer 边界 checkpoint，记录 CUDA RNG、sampler 状态、调度器与 scaler；验证断点前后数据顺序和误差。

**练习与答案。** 在创建新模型后忘记恢复 RNG，会改变下一 batch；只恢复 RNG 不恢复 AdamW moment，也会改变参数。要验证 GPU 精确续训还需相关设备随机状态、sampler/scaler、累积边界等。验收：能定位两条轨迹第一次出现差异的步骤。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
