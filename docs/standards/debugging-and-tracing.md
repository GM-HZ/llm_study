# 调试、计算观测与性能分析规范

继承 [AGENTS.md](../../AGENTS.md)。可观测性的目的既是排查问题，也是让学习者看到真实计算。调试输出、数值、梯度和 profiling 必须来自实际运行，示意与预期输出要显式标记。

## 1. 分级 Trace / Debug

下面是可选的观测深度参考，不是统一接口、必做等级或开发计划。按当前学习/排查目标选取需要的信息。

| 级别 | 观测内容 |
|---|---|
| 0 正常 | 关闭额外教学 trace，保留必要运行日志与错误 |
| 1 结构 | 模块/函数调用链、阶段、层、step、输入输出 shape |
| 2 元数据 | dtype、device、物理后端、stride、contiguous、内存计数、mask 极性 |
| 3 小样本数值 | 有界 tensor 元素、关键中间结果、有效 token 数、NaN/Inf、最值或范数 |
| 4 梯度与状态 | requires_grad、grad norm、梯度/参数变化、optimizer step、cache/计算图 |
| 5 性能 | 按实际设备支持的 profiler、kernel、内存、同步、collective 与时间线 |

核心教学计算应通过具名中间变量、手算、独立实验或调试器容易观察。优先直接 print、Python breakpoint、PyTorch hook、已有日志和 profiler；确有反复使用需求时再加局部开关。不得预建统一 trace 系统、等级管理器、事件总线或日志平台。无需每个模块实现所有等级或专门观测入口。

## 2. 观测字段与示意

复杂运行按需记录 run_id、phase、module、step/layer/rank、tensor_name、shape、dtype、device、backend、所选算法与必要的数值/时间指标。简单实验直接打印相关中间量即可，不要求统一事件 schema。名称与实际代码、数学符号保持对应。区分实际输出和理论预期。

示意格式（非实测）：

```text
[DataLoader] input_ids: [B,T], int64, cpu
[Embedding] hidden_states: [B,T,D], float32, actual_device
[Attention.layer0] query_states: [B,Hq,T,Dh]
[Loss] supervised_tokens=<measured> cross_entropy=<measured>
[Backward] gradient_norm=<measured>
[Optimizer] optimizer_step=<measured> learning_rate=<actual>
```

不能记录未采样的数值或伪造显存。统计参数更新时区分数值变化、requires_grad 和 optimizer 所持参数。

## 3. 安全与开销

- 默认关闭高开销 debug；通过明确参数、step 间隔、层过滤、样本数、元素数及最大字节数限制输出。不要打印完整模型、长训练文本、用户数据、密钥、工具响应或大张量。
- 观测只读；必要时 detach 后采样，不改变模型参数、随机状态、mask、训练模式或计算图。若需保留梯度，明确开启 retain_grad/hook，完成后移除 hook、释放引用；不长期持有激活导致泄漏。
- GPU .item()、.cpu()、tensor.tolist()、某些条件断言或聚合会触发同步/拷贝；仅在 debug 或测量边界执行，正常路径避免隐式开销。不同 rank 的日志不混淆，主进程聚合与逐 rank 诊断要区分。
- 不能在捕获 CUDA Graph、编译或分布式关键路径盲目增加动态 Python 打印或改变 collective 顺序；有兼容限制应明确关闭或提供单独 eager debug 路径。
- 调试失败保留错误栈和上下文；不要通过自动改设备、改精度、吞异常或跳过样本掩盖问题。

## 4. 性能分析

先建立正确性参考，再测量：固定模型/输入、dtype、batch/seq、backend、算法、是否编译/缓存，记录 warmup、迭代数、同步方式和实际硬件/软件。区分首轮编译与稳态、CPU 调度与 GPU kernel 时间、单请求延迟与整体吞吐。

CUDA/ROCm 可用相应构建的 torch.cuda 计时与内存 API；MPS 使用可用的 torch.mps 同步/内存 API，CPU 使用 perf_counter 与相应进程内存统计。MPS 统一内存、allocator 当前分配和 CUDA peak allocated 不可视为同一指标。GPU profiling 依实际 torch.profiler/厂商工具支持；未测量时报告未测。不要开启高开销 trace 后把结果当正常路径 benchmark。

进行推理性能研究时区分 TTFT（首 token 延迟）、TPOT（每输出 token 时间）、prefill/decode、tokens/s、P50/P95 等适用指标；训练记录 step wall time、有效 token/s、峰值/可取得的内存、梯度与通信。测量和对照要求见 [研究与实验](research-and-experiments.md)、[硬件兼容](hardware-compatibility.md)。

## 5. 调试验收（新增观测逻辑时）

同一 seed、配置、输入、模型状态下，关闭/开启只读观测不应改变数学输出（允许已说明的硬件非确定性容差）；验证输出有界、无敏感信息、无重复 hook、无持久状态污染。真正的性能对比必须关闭教学 trace 或单独记录其成本。
