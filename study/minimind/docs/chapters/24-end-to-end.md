# 第24章：完整训练、评测、量化与推理部署

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

最终交付不是一个 .pth，而是数据、tokenizer、模型配置、权重、验证指标、推理接口及可复现记录。

前置知识：前23章；训练和推理资源模型。

## 2. 直觉、数学与手算

perplexity=exp(平均有效 token NLL)。对称 per-tensor INT8 教学量化 s=max|W|/127，q=round(W/s) 限制到[-127,127]，反量化 q·s；无截断时误差至多 s/2。真实量化还可能 per-channel/group、activation/weight-only，速度由 kernel 决定。

## 3. 从手算到具体实现

配套源码：[end_to_end.py](../../examples/end_to_end.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 完整小模型交付闭环

使用第12章的 TinyLM 真实训练32步，再用与训练序列不同的 held-out 合成 ID [1,3,5,4,6,2] 计算独立 CE，N_valid=5。PPL=exp(CE)；若 CE=ln4，则 PPL=4。实际数值由运行得到，独立合成一条序列不能代表真实语言泛化。

随后保存可信临时 state_dict、新建同结构模型并 strict=True 加载，对同输入 logits 精确对照；使用恢复模型 greedy 生成4个新 token。最后仅对共享 embedding/head 权重做对称 INT8 量化与 FP32 反量化，比较最大权重及 logits 误差。

手算量化：权重 [−1,.25,1]，scale=1/127，量化为 [−127,32,127]，反量化 [−1,32/127,1]≈[−1,.251969,1]，最大误差约.001969 < scale/2≈.003937。整数存储不代表实际 INT8 kernel 加速，dequantized FP32 的速度不能称 INT8 吞吐。

```python
evaluation_logits: torch.Tensor = model(evaluation_ids)
evaluation_loss: float = next_token_loss(evaluation_logits, evaluation_ids).item()
perplexity: float = math.exp(evaluation_loss)
scale: torch.Tensor = model.embed.weight.detach().abs().max().clamp_min(1e-8) / 127
```

lab24 报告实际训练首末 loss、heldout CE/PPL、checkpoint 字节数、生成 ID、量化权重/反量化 logits 误差。真实 MiniMind 的训练阶段、评测/导出使用现有 run_stage，不与教学 TinyLM checkpoint 混用。部署、实际 INT8/INT4 kernel、端侧 NPU 需要具体后端及真实测试，不预建统一部署层。

## 4. 真实源码定位

- [`eval_llm.py`](../../study/eval_llm.py)：init_model、generate 与 tokens/s 显示。原始对照：[upstream](../../upstream/eval_llm.py)。
- [`scripts/convert_model.py`](../../study/scripts/convert_model.py)：torch/Transformers 转换、LoRA merge。原始对照：[upstream](../../upstream/scripts/convert_model.py)。
- [`scripts/serve_openai_api.py`](../../study/scripts/serve_openai_api.py)：ChatRequest、generate_stream_response、chat_completions。原始对照：[upstream](../../upstream/scripts/serve_openai_api.py)。
- [`scripts/web_demo.py`](../../study/scripts/web_demo.py)：交互展示。原始对照：[upstream](../../upstream/scripts/web_demo.py)。

## 5. 工程实现与边界

训练各阶段保留独立权重与 manifest，评测不能只看训练 loss 或单一工具任务。记录固定评测集、采样配置、随机 seed、延迟、吞吐、峰值内存；生成阶段分 prefill/decode。导出格式与部署后端要实测 logits/tokenizer 一致性。INT8 存储不等于算子加速；量化及端侧 NPU 不属于原版全部已实现的保证。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 24
```

完整实现：[examples/end_to_end.py](../../examples/end_to_end.py) 中的 `lab24`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab24 训练独立 TinyLM、greedy decode、量化误差；run_stage eval/export 真实权重非交互检查；详细流程见 local-validation.md。

## 7. 专家进阶与独立练习

将同一 checkpoint 接到 nano-vllm 或端侧 backend，测 TTFT/TPOT、质量、能耗与显存；对照 FP32/FP16/量化并记录误差。

**练习与答案。** 若所有 held-out loss 被忽略，PPL 无定义，不能报告1。若导出后 tokenizer 不一致，即使权重文件正确也不保证语义一致。验收：从头运行小实验并核对 checkpoint、独立 CE、生成与量化误差；真实模型质量需独立合法评测集。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
