# 第24章：完整训练、评测、量化与推理部署

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

最终交付不是一个 .pth，而是数据、tokenizer、模型配置、权重、验证指标、推理接口及可复现记录。

前置知识：前23章；训练和推理资源模型。

## 2. 直觉、数学与手算

perplexity=exp(平均有效 token NLL)。对称 per-tensor INT8 教学量化 s=max|W|/127，q=round(W/s) 限制到[-127,127]，反量化 q·s；无截断时误差至多 s/2。真实量化还可能 per-channel/group、activation/weight-only，速度由 kernel 决定。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
w = model.embed.weight.detach()
s = w.abs().max().clamp_min(1e-8)/127
q = (w/s).round().clamp(-127,127).to(torch.int8)
w_dequant = q.float()*s
# 这里只验证量化误差，不声称 INT8 推理加速。
```

## 4. 真实源码定位

- [`eval_llm.py`](../../study/eval_llm.py)：init_model、generate 与 tokens/s 显示。原始对照：[upstream](../../upstream/eval_llm.py)。
- [`scripts/convert_model.py`](../../study/scripts/convert_model.py)：torch/Transformers 转换、LoRA merge。原始对照：[upstream](../../upstream/scripts/convert_model.py)。
- [`scripts/serve_openai_api.py`](../../study/scripts/serve_openai_api.py)：ChatRequest、generate_stream_response、chat_completions。原始对照：[upstream](../../upstream/scripts/serve_openai_api.py)。
- [`scripts/web_demo.py`](../../study/scripts/web_demo.py)：交互展示。原始对照：[upstream](../../upstream/scripts/web_demo.py)。

## 5. 工程实现与边界

训练各阶段保留独立权重与 manifest，评测不能只看训练 loss 或单一工具任务。记录固定评测集、采样配置、随机 seed、延迟、吞吐、峰值内存；生成阶段分 prefill/decode。导出格式与部署后端要实测 logits/tokenizer 一致性。INT8 存储不等于算子加速；量化及端侧 NPU 不属于原版全部已实现的保证。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 24
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab24`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab24 训练独立 TinyLM、greedy decode、量化误差；run_stage eval/export 真实权重非交互检查；详细流程见 local-validation.md。

## 7. 专家进阶与独立练习

将同一 checkpoint 接到 nano-vllm 或端侧 backend，测 TTFT/TPOT、质量、能耗与显存；对照 FP32/FP16/量化并记录误差。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
