# 第23章：模型蒸馏与自适应思考训练

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

小模型可借教师软分布或生成数据学习能力，但蒸馏并不创造无限容量，思考格式也不是推理正确性的证据。

前置知识：CE、KL、SFT、教师/学生、温度。

## 2. 直觉、数学与手算

soft teacher q=softmax(z_T/τ)，student log p=logsoftmax(z_S/τ)。L=α·CE+(1−α)τ² KL(q||p)。T² 补偿温度提高后梯度尺度的变化；teacher/student 使用同一 token ID 映射。若两分布相同 KL=0。

## 3. 从手算到具体实现

配套源码：[post_training.py](../../examples/post_training.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 从交叉熵到软目标 KL

教师给完整分布 q，而硬标签仅给 one-hot。KL(q||p)=Σqⱼ(log qⱼ−log pⱼ)≥0；最小化 KL 等价于最小化 soft-target CE，因为教师熵固定。温度 τ 让分布更平滑，学生 logp=logsoftmax(z_S/τ)。对学生 logits 的梯度为 τ(p−q)/N（loss 乘 τ²、softmax 导数含1/τ，N=有效行数）。

示例 teacher logits [2,0,−1]，τ=2，归一化 exp([1,0,−.5]) 得 q≈[.628532,.231224,.140244]；student logits 全0，p=[1/3]*3。梯度约 [−.590397,.204219,.386179]，方向提高教师偏好的首类。教师概率固定，反向不应更新教师。

```python
teacher_log_probabilities: torch.Tensor = (teacher_logits.detach() / temperature).log_softmax(-1)
teacher_probabilities: torch.Tensor = teacher_log_probabilities.exp()
student_log_probabilities: torch.Tensor = (student_logits / temperature).log_softmax(-1)
per_token_kl: torch.Tensor = (
    teacher_probabilities * (teacher_log_probabilities - student_log_probabilities)
).sum(-1)
loss: torch.Tensor = per_token_kl.mean() * temperature**2
```

lab23 独立 KL 与库 kl_div 对照，验证 teacher=student 时0、冻结、解析梯度及更新后 KL。真实蒸馏再混合硬 CE，需词表 ID 语义一致、同位置有效 token 对齐。自适应思考是另外的数据、模板、奖励与预算策略，不由 KL 单独保证。

## 4. 真实源码定位

- [`trainer/train_distillation.py`](../../study/trainer/train_distillation.py)：distillation_loss、train_epoch：有效标签 mask、student/teacher logits。原始对照：[upstream](../../upstream/trainer/train_distillation.py)。
- [`dataset/lm_dataset.py`](../../study/dataset/lm_dataset.py)：post_processing_chat、RLAIFDataset thinking_ratio。原始对照：[upstream](../../upstream/dataset/lm_dataset.py)。
- [`trainer/train_grpo.py`](../../study/trainer/train_grpo.py)：thinking_ratio 与 reward。原始对照：[upstream](../../upstream/trainer/train_grpo.py)。

## 5. 工程实现与边界

教师参数冻结/no_grad，teacher forward 仍占内存。不同词表不能仅裁 logits 轴就视为对齐。选取有效 token 后 KL reduction 的分母是行数；全空处理和 dtype 需检查。自适应思考通过数据/模板/奖励训练模型在适当任务使用额外 token，不保证每次生成的思考是有效推理。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 23
```

完整实现：[examples/post_training.py](../../examples/post_training.py) 中的 `lab23`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab23 验证 KL=0、教师无梯度、学生更新降低 KL；run_stage distill 用 DPO teacher 与 SFT student 作 wiring smoke。

## 7. 专家进阶与独立练习

比较硬标签生成蒸馏与 soft logits 蒸馏；按题目难度评测准确率、生成长度、延迟和教师成本。

**练习与答案。** 若 τ=1 且 q=p，KL=0，学生梯度0。若不同 tokenizer 的第5个 ID 含义不同，即使 logits shape 相同，也不能直接做逐类 KL。验收：解释 KL 方向、temperature²、mask 的有效行分母和 teacher detach。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
