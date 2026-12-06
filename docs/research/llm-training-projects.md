# 从零训练 LLM：开源项目与学习路线调研

调研快照：2026-12-06。本文将先前的调研整理为可长期维护的学习地图。链接指向原项目；项目范围和硬件支持会变化，应在正式复现前检查具体版本。未逐个执行训练，不保证所有路径可直接运行。

## 1. 什么是全流程

这里的「从零」指模型权重随机初始化，而非对已有模型执行 LoRA。数据可以使用公开清洗后的数据集，并非必须从原始网页开始。

```mermaid
flowchart TD
    A[数据集选择 / 清洗 / 去重 / 配比] --> B[Tokenizer 训练]
    B --> C[架构设计 / 随机初始化]
    C --> D[Pre-training]
    D --> E[Mid-training / 长上下文等可选阶段]
    E --> F[SFT]
    F --> G[偏好对齐 / RL 可选]
    G --> H[Evaluation]
    H --> I[量化 / 推理 / 部署]
    H --> J[数据与训练配方迭代]
    J --> A
```

全流程代码、完整开放训练配方、真实模型的可复现数据以及工业训练框架是不同概念。一个仓库不需要囊括所有 RL 算法才算完整；也不能因包含 SFT 脚本就声称复现了某个商业模型。

## 2. 项目全景

| 项目 | 定位 | 覆盖与限制 |
|---|---|---|
| [MiniMind](https://github.com/jingyaogong/minimind) | 教学全流程 | 小模型、预训练、SFT、偏好对齐/RL、推理等；适合读算法源码 |
| [nanochat](https://github.com/karpathy/nanochat) | 小型可复现训练闭环 | Tokenizer、预训练、SFT、RL、评测、对话推理；重视训练效率 |
| [Stanford CS336](https://cs336.stanford.edu/) | 系统课程 | 基础模型、训练系统、Scaling Laws、数据和对齐；需完成作业实现 |
| [SmolLM](https://github.com/huggingface/smollm) | 真实小模型配方 | 135M 至 3B 系列，分阶段数据混合、预训练与后训练；不宜个人原规模复现 |
| [Olmicro](https://github.com/allenai/olmicro) | 小模型架构研究 | 275M–2.7B，Hybrid 模型、预训练、续训、中期训练；非完整 RL 教程 |
| [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | 教学参考 | Transformer、预训练、指令微调与扩展对齐材料 |
| [Happy-LLM](https://github.com/datawhalechina/happy-llm) | 中文课程 | NLP、Transformer、模型训练与微调 |
| [miniLLM](https://github.com/Kai26-Han/miniLLM) | 教学全流程 | 约200M级实验、后训练、VLM 和 Agentic RL 等；成熟度待实测 |
| [minllm](https://github.com/changkun/minllm) | 教学训练与推理 | Tokenizer、预训练、后训练、推理引擎等；实际覆盖以当前代码为准 |
| [train-llm-from-scratch](https://github.com/FareedKhan-dev/train-llm-from-scratch) | PyTorch 教学实现 | 预训练、SFT、奖励模型及 PPO/DPO/GRPO 等实验 |
| [YuLan-Mini](https://github.com/RUC-GSAI/YuLan-Mini) | 数据效率与训练稳定性 | 2.4B 级训练配方、数据课程及中间权重 |
| [OLMo-core](https://github.com/allenai/Olmo-core) | 开放工业训练 | 预训练、中期训练、训练配置；后训练结合 [Open Instruct](https://github.com/allenai/open-instruct) |
| [Pythia](https://github.com/EleutherAI/pythia) | 模型演化研究 | 70M–12B、训练数据顺序与密集 checkpoint；主要是预训练 |
| [TinyLlama](https://github.com/jzhang38/TinyLlama) | 历史高效预训练案例 | 1.1B，预训练与微调参考；注意维护状态 |
| [LLM360](https://github.com/LLM360) | 开放训练透明度 | 数据组成、配置、权重、日志；不同模型开放范围不同 |
| [llm.c](https://github.com/karpathy/llm.c) | 底层训练 | C/CUDA 参考实现、内核与训练系统；非完整后训练体系 |

## 3. 四条重点研究主线

### 3.1 nanochat：训练工程主线

从 [完整训练脚本](https://github.com/karpathy/nanochat/blob/master/runs/speedrun.sh) 逆向梳理数据准备、Tokenizer、base training、evaluation、chat SFT、RL、推理入口。重点研究优化器、训练吞吐、MFU、低精度训练及 scaling。具体脚本名称和默认数据集以选定 commit 为准。

学习任务：用小配置运行完整链路；记录每阶段产物、模型形状、训练 token、显存、吞吐与 checkpoint。理解优化前后的实际收益，不直接套用多卡 H100 的宣传用时。

### 3.2 CS336：原理与系统

按基础、系统、Scaling Laws、数据、对齐五个主题学习。重点是自己实现 tokenizer、Transformer、loss/optimizer、并行训练、数据处理与强化学习相关组件；课程每年调整，以当前作业为准。

### 3.3 SmolLM：真实训练配方

参考 [Smol Training Playbook](https://huggingfacetb-smol-training-playbook.hf.space/) 和 [SmolLM3 配置](https://huggingface.co/datasets/HuggingFaceTB/smollm3-configs)。

SmolLM3 为 3B 级模型，训练数据量约 11.2T tokens；个人不应以复现其全部计算预算为目标。此前调研记录的网页/代码/数学三类数据配比示例分别为 85/12/3、75/15/10、63/24/13。不同阶段和子数据集的精确口径须重新依据官方配置核对，不能直接当作默认训练配方。

重点：数据质量、配比搜索、阶段切换、learning rate schedule、后训练、消融评测。

### 3.4 Olmicro 与 OLMo：架构和开放科学

Olmicro 提供 275M、450M、810M、1.4B、2.7B 等规模的 Hybrid 架构研究入口。对比传统 Attention、线性或混合注意力在吞吐、显存、上下文和质量上的差异。不要把基础模型预训练项目当作已包含完整后训练的产品。

OLMo、Pythia、YuLan-Mini 适合研究真实 checkpoint 演化、数据课程、稳定性和失败模式。

## 4. 工业级训练基础设施

| 项目 | 研究目标 |
|---|---|
| [TorchTitan](https://github.com/pytorch/torchtitan) | PyTorch 原生分布式训练、FSDP、TP/PP/CP/EP；功能覆盖依版本而异 |
| [Nanotron](https://github.com/huggingface/nanotron) | 大规模并行、训练配置与性能 |
| [LitGPT](https://github.com/Lightning-AI/litgpt) | 模型实现、训练与微调 |
| [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | 工业级多维并行 |
| [DeepSpeed](https://github.com/microsoft/DeepSpeed) | ZeRO、显存与通信优化 |
| [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) | 大规模训练系统的原理与取舍 |

## 5. 数据工程

从已经公开的高质量数据集出发，避免第一阶段陷入原始 Common Crawl 清洗工程。

| 用途 | 数据集示例（名称需核对具体版本、许可和使用条款） |
|---|---|
| 英文网页 | [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb)、[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) |
| 多语言 | [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) |
| 中文 | SkyPile、CCI3-HQ |
| 代码 | The Stack v2、Stack-Edu |
| 数学 | FineMath、MegaMath |
| 综合预训练 | ClimbMix、SmolLM-Corpus、Dolma |
| SFT | SmolTalk、OpenHermes |
| 偏好对齐 | UltraFeedback |
| 数学推理 / RL | GSM8K、OpenMathReasoning |

工具：[DataTrove](https://github.com/huggingface/datatrove) 用于过滤、去重、抽样、tokenize 和混合；[CLIMB](https://research.nvidia.com/labs/lpr/climb/) 用于数据配比研究。

每次实验记录数据集版本、许可、过滤规则、各来源实际 token 数与采样比例、训练/评测污染检查、随机种子、分片清单和 tokenizer 版本。

## 6. 个人复现路线（规划，未执行）

| 阶段 | 模型规模 | 目标 | 建议参考 |
|---|---|---|---|
| 1 | 64M–125M | 单卡跑通预训练、SFT、RL、评测 | MiniMind、nanochat |
| 2 | 200M–400M | 自有 tokenizer、数据混合、消融实验 | nanochat、miniLLM |
| 3 | 500M–1B | 吞吐、梯度累积、断点恢复、工具调用 | nanochat、SmolLM |
| 4 | 2B–4B | 多卡、分片、低精度、长上下文 | TorchTitan、Nanotron、Olmicro |
| 5 | 按设备预算 | 量化、端侧部署、真实任务评测 | nano-vllm、端侧推理后端 |

训练一个 4B 模型能够启动，并不等于能够以合理成本训练出有竞争力的通用模型。初期应固定计算预算，关注实验可解释性和复现能力。

### 计算量估算

Dense Transformer 预训练的粗略公式 C ≈ 6ND（N 为参数数量，D 为训练 token 数，C 为 FLOPs）。忽略部分 attention、通信、数据读取和评测开销。

- 400M 参数 × 8B tokens：约 1.92e19 FLOPs。
- 4B 参数 × 80B tokens：约 1.92e21 FLOPs。
- 假设实际有效吞吐为 30 TFLOPS/卡，前者单卡约178小时，后者单卡约17778小时。不是实测，也不保证显存足够。
- GPU-hours = 卡数 × wall-clock hours；费用按实际计费单价计算。

实际有效吞吐需要在选定硬件与模型配置上测量。

## 7. 推荐执行顺序

主线：nanochat（工程底座）+ MiniMind（后训练算法）+ SmolLM（数据配方）。辅以 CS336（原理与系统）、Olmicro（架构）、DataTrove（数据工程）、TorchTitan（分布式训练）。

建立 Data → Training → Evaluation → Inference → 数据反馈闭环；将每个阶段的配置、测试、代码解释和实验记录作为仓库资产。不要为了搭建大而全的平台推迟第一个最小可运行实验。

算力入口见 [免费 GPU 资源调研](free-gpu-resources.md)，工程与文档规范见 [AGENTS.md](../../AGENTS.md)。
