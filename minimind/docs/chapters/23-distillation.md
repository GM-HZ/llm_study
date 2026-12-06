# 第23章：模型蒸馏与自适应思考训练

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

小模型可借教师软分布或生成数据学习能力，但蒸馏并不创造无限容量，思考格式也不是推理正确性的证据。

前置知识：CE、KL、SFT、教师/学生、温度。

## 2. 直觉、数学与手算

soft teacher q=softmax(z_T/τ)，student log p=logsoftmax(z_S/τ)。L=α·CE+(1−α)τ² KL(q||p)。T² 补偿温度提高后梯度尺度的变化；teacher/student 使用同一 token ID 映射。若两分布相同 KL=0。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
teacher_p = torch.softmax(teacher_logits/T,dim=-1).detach()
student_lp = torch.log_softmax(student_logits/T,dim=-1)
kl = torch.nn.functional.kl_div(student_lp,teacher_p,reduction='batchmean')*T*T
```

## 4. 真实源码定位

- [`trainer/train_distillation.py`](../../study/trainer/train_distillation.py)：distillation_loss、train_epoch：有效标签 mask、student/teacher logits。原始对照：[upstream](../../upstream/trainer/train_distillation.py)。
- [`dataset/lm_dataset.py`](../../study/dataset/lm_dataset.py)：post_processing_chat、RLAIFDataset thinking_ratio。原始对照：[upstream](../../upstream/dataset/lm_dataset.py)。
- [`trainer/train_grpo.py`](../../study/trainer/train_grpo.py)：thinking_ratio 与 reward。原始对照：[upstream](../../upstream/trainer/train_grpo.py)。

## 5. 工程实现与边界

教师参数冻结/no_grad，teacher forward 仍占内存。不同词表不能仅裁 logits 轴就视为对齐。选取有效 token 后 KL reduction 的分母是行数；全空处理和 dtype 需检查。自适应思考通过数据/模板/奖励训练模型在适当任务使用额外 token，不保证每次生成的思考是有效推理。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 23
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab23`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab23 验证 KL=0、教师无梯度、学生更新降低 KL；run_stage distill 用 DPO teacher 与 SFT student 作 wiring smoke。

## 7. 专家进阶与独立练习

比较硬标签生成蒸馏与 soft logits 蒸馏；按题目难度评测准确率、生成长度、延迟和教师成本。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
