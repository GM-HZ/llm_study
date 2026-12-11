# 第18章：LoRA 低秩适配与权重合并

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

全参数更新需要大量梯度/优化器状态。LoRA 冻结基础 W，只学习低秩增量，使领域适配更便宜。

前置知识：线性层、矩阵秩、requires_grad。

## 2. 直觉、数学与手算

W∈R^(O×I)，A∈R^(r×I)，B∈R^(O×r)，ΔW=(α/r)BA。若 I=O=768,r=16，原 W 589824 参数，adapter 24576（约4.17%）。B 初始0使 ΔW=0；第一步 A 梯度可能为0，B 可先学。

## 3. 从手算到具体实现

配套源码：[post_training.py](../../examples/post_training.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 低秩增量手算与梯度

取 rank=1，A=[1,2]（[1,2]），B=[[3],[4]]（[2,1]），BA=[[3,6],[4,8]]（[2,2]）。若 x=[1,2]，A x=5，B(Ax)=[15,20]，与 (BA)x 一致；乘 α/r 即真实增量。LoRA 两次小投影而非显式构造大矩阵，训练参数 r(I+O)。

令 ΔW=BA 且 B=0 初始。若损失对输出的梯度为 g，∂L/∂B=g(Ax)ᵀ，∂L/∂A=Bᵀgxᵀ=0。因此第一次 backward A 梯度可为0，B 先学习。AdamW weight decay 仍可能改变 A 的参数值，不能将零梯度绝对等同参数不变。

```python
low_rank_states: torch.Tensor = low_rank_down(inputs)
adapter_output: torch.Tensor = low_rank_up(low_rank_states) * scaling
merged_weight: torch.Tensor = base.weight + scaling * (
    low_rank_up.weight @ low_rank_down.weight
)
```

lab18 验证手算 ΔW、初始无增量、base 无梯度、A/B 首步梯度、合并输出误差。真实 MiniMind 的注入选择和 adapter 结构以 model_lora.py 为准，不假装所有 Linear 都被适配。

## 4. 真实源码定位

- [`model/model_lora.py`](../../study/model/model_lora.py)：LoRA.forward、apply_lora、save_lora/load_lora、merge_lora。原始对照：[upstream](../../upstream/model/model_lora.py)。
- [`trainer/train_lora.py`](../../study/trainer/train_lora.py)：冻结 base、仅 lora_params 进入 AdamW。原始对照：[upstream](../../upstream/trainer/train_lora.py)。

## 5. 工程实现与边界

当前 MiniMind 只自动注入方阵 Linear，并非每个 projection；GQA 非方阵 K/V 未必选中。adapter 权重不包含 base，部署必须匹配 rank、alpha 和原模型。合并 FP32 再存 FP16 有舍入误差；LoRA 仍需要 base 前向和激活，显存不会按 adapter 参数比例等比缩减。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 18
```

完整实现：[examples/post_training.py](../../examples/post_training.py) 中的 `lab18`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab18 验证初始无增量、base 无梯度、merge 前后数值；run_stage lora 生成 adapter 权重。

## 7. 专家进阶与独立练习

比较 rank/target modules/alpha 的消融；测 trainable params、optimizer memory、实际吞吐。

**练习与答案。** I=O=1024,r=8，adapter 参数=16384，占原矩阵1048576的1.5625%。训练显存不会等比降低，因为 base forward/激活仍存在。验收：解释 A/B 形状、梯度与合并公式并通过数值对照。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
