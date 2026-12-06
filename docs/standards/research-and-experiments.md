# 研究方法、实验设计与可复现性规范

继承 [AGENTS.md](../../AGENTS.md)。实验的目的不是证明预先选定的结论，而是建立可以被检验、复现和推翻的证据。适用于数据、训练配方、模型结构、后训练、推理优化、量化、调度与端侧部署。

## 1. 研究流程

Observation（观察）→ Hypothesis（可证伪假设）→ Baseline（基线）→ Controlled Experiment（控制变量）→ Evaluation（评测）→ Conclusion（结论与限制）→ 下一轮实验。

- 先描述问题、目标指标、非目标和预期机制；将猜测、理论预测与观察区分。
- 建立可运行基线，固定基线代码、数据和配置版本；明确比较对象和适用范围。
- 指定自变量、控制变量、因变量和停止条件。若需要多因素搜索，说明实验矩阵和预算；不把同时改变多项配置后的收益归因于单个因素。
- 优先低成本小规模 smoke test，先验证数学、数据契约和资源安全，再扩大模型、数据与设备规模。
- 训练/评测数据隔离，记录去重、污染检查、抽样及过滤规则；不得根据最终测试集反复调参后将它称为未见测试集。
- 保留成功、失败、中断和负面结果；报告实际差异、误差、重复运行与局限，不只选择最优结果。
- 使用真实记录修正假设。不得虚构 loss、显存、速度、成本、测试覆盖、准确率或能力提升。

## 2. 实验控制举例

### 2.1 数据配比

在固定架构、参数初始化策略、Tokenizer、训练 token 预算、有效序列长度、batch/累积、优化器、学习率、精度、评测设置的条件下改变语料来源或采样配比。尽可能使用相同 seed 或成对 seed 对照；有随机影响时重复实验。

数据比例需注明是文档数、字节数、样本数还是 token 数；训练记录实际消费的有效 token 及重复次数。不能把“相同训练步数”自动等同为相同训练数据量。预训练、SFT、RL 的数据及目标统计口径应分别记录。

### 2.2 推理/训练性能优化

固定模型与权重、输入长度和生成长度、batch、并行配置、精度、设备、算法和测试条件。只改变被研究的优化，保留正确性参考与数值/梯度容差。记录编译、warmup、同步、缓存状态及数据搬运；区分冷启动、稳态、预处理和计算。

报告适用的 tokens/s、TTFT、TPOT、P50/P95、step time、峰值或可取得的内存、通信开销、GPU-hours、总 wall time 与成本。明确分母、单位、采样数和重复次数；不要把理论峰值 TFLOPS、纸面显存容量或 GPU utilization 直接当作实际性能。不同后端内存统计口径不同，见 [硬件规范](hardware-compatibility.md)。

### 2.3 后训练与 Agent

区分合成 wiring smoke、规则 mock reward、真实 reward model、真实任务 Eval；不能将小样本过拟合或测试奖励通过称为模型获得通用能力。固定 prompt/生成策略/预算，检查 old policy、reference、critic、action mask 与 observation 的角色；记录实际有效动作、reward 分布、KL、长度和失败轨迹。控制外部工具版本/环境，评测时避免向模型泄漏答案。

## 3. 实验记录与产物

每个正式实验保留唯一 run_id、代码 commit、执行命令、实际配置、环境、日志、产物 manifest、指标及局限。文件路径建议按模块组织在 experiments/（轻量记录）与 runs/ 或外部存储（重型产物）。不要把数据集、权重、凭据或原始敏感日志提交 Git。

以下为记录模板，空值表示未填或未测，不是实验结果：

```yaml
experiment_id: example-run
status: planned
question: ""
hypothesis: ""
baseline_commit: ""
code_commit: ""
variables:
  changed: {}
  controlled: {}
data:
  sources: []
  revisions: []
  licenses: []
  split: ""
  filtering: ""
  deduplication: ""
  contamination_check: ""
  mixture: {}
  mixture_unit: token
  consumed_tokens: null
tokenizer:
  revision: ""
  vocab_size: null
model:
  architecture: ""
  parameter_count: null
  configuration: {}
training:
  context_length: null
  micro_batch_size: null
  global_batch_size: null
  accumulation_steps: null
  optimizer: ""
  learning_rate: null
  schedule: ""
  precision: ""
  parallelism: ""
  seed: null
environment:
  operating_system: ""
  python_version: ""
  pytorch_version: ""
  requested_backend: ""
  actual_backend: ""
  device: ""
  gpu_model: ""
  gpu_count: null
  driver_runtime: ""
  dependencies_lock: ""
  fallback: none
command: ""
checkpoints: []
logs: []
evaluation:
  dataset_revision: ""
  decoding_configuration: {}
  criteria: []
metrics:
  effective_tokens_per_second: null
  wall_time_seconds: null
  gpu_hours: null
  peak_memory_bytes: null
  memory_metric_definition: ""
  loss: null
  repeats: null
  cost: null
artifacts: []
limitations: []
conclusion: ""
```

checkpoint 记录 model/optimizer/scheduler/scaler、随机状态、数据游标、全局步数和并行配置的实际保存范围。跨设备迁移可用于推理或继续训练，但不自动等价于精确续训；需验证恢复后的数据顺序和更新轨迹。若不能完整保存某项状态，应说明限制。

## 4. 结论与评审

给出基线和实验差异、指标定义、实际证据、可能的混杂变量、误差、失败样本、可复现命令和进一步验证需求。一次小样本结果不支持大规模泛化结论；无实际设备和重复测量时不作性能结论。相互矛盾的结果不应被删除，应解释或继续实验。

运行资源遵循用户授权：默认本地、前台、小规模，先估计时间/显存/存储/网络成本；无授权不启动收费、大规模或超长训练，不默认下载大模型和语料。
