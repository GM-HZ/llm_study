# 第18章：LoRA 低秩适配与权重合并

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

全参数更新需要大量梯度/优化器状态。LoRA 冻结基础 W，只学习低秩增量，使领域适配更便宜。

前置知识：线性层、矩阵秩、requires_grad。

## 2. 直觉、数学与手算

W∈R^(O×I)，A∈R^(r×I)，B∈R^(O×r)，ΔW=(α/r)BA。若 I=O=768,r=16，原 W 589824 参数，adapter 24576（约4.17%）。B 初始0使 ΔW=0；第一步 A 梯度可能为0，B 可先学。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
y = base(x) + (alpha/rank) * B(A(x))
# 合并：W_new = W + (alpha/rank) * (B.weight @ A.weight)
```

## 4. 真实源码定位

- [`model/model_lora.py`](../../study/model/model_lora.py)：LoRA.forward、apply_lora、save_lora/load_lora、merge_lora。原始对照：[upstream](../../upstream/model/model_lora.py)。
- [`trainer/train_lora.py`](../../study/trainer/train_lora.py)：冻结 base、仅 lora_params 进入 AdamW。原始对照：[upstream](../../upstream/trainer/train_lora.py)。

## 5. 工程实现与边界

当前 MiniMind 只自动注入方阵 Linear，并非每个 projection；GQA 非方阵 K/V 未必选中。adapter 权重不包含 base，部署必须匹配 rank、alpha 和原模型。合并 FP32 再存 FP16 有舍入误差；LoRA 仍需要 base 前向和激活，显存不会按 adapter 参数比例等比缩减。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 18
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab18`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab18 验证初始无增量、base 无梯度、merge 前后数值；run_stage lora 生成 adapter 权重。

## 7. 专家进阶与独立练习

比较 rank/target modules/alpha 的消融；测 trainable params、optimizer memory、实际吞吐。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
