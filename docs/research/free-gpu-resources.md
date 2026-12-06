# 国内外免费 GPU 算力资源调研

调研快照：2026-12-06。面向可运行自定义代码的训练和推理资源，不将免费模型 API 计为免费 GPU。以下额度来自此前公开资料调研，未逐一注册或启动实例；实际活动资格、地区、库存、计费和有效期须以官方控制台为准。

## 1. 国外个人开发者渠道

| 平台 | 调研记录 | 使用限制 |
|---|---|---|
| [Kaggle](https://www.kaggle.com/code) | 常见 T4×2/P100，约30小时/周 | 动态额度、库存；双卡显存不是单卡显存 |
| [Modal](https://modal.com/) | Starter 每月约30美元计算额度 | CPU/内存/GPU共同消耗，超额计费 |
| [Google Colab](https://colab.research.google.com/) | 动态免费 GPU/TPU | 不保证型号、时长、资源；会话可能中断 |
| [Lightning AI](https://studio.lightning.ai/pricing/) | 初始赠送积分，绑卡可能额外赠送 | 非固定每月 GPU 机时；注意计费 |
| [Paperspace](https://www.paperspace.com/) | 免费 Notebook GPU 线索 | 当前机型、计划与库存须核验 |
| [Hugging Face ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu) | 48/96GB Blackwell 共享资源线索 | 每日短时配额；主要用于 Spaces 推理，非任意训练服务器 |
| [Saturn Cloud](https://saturncloud.io/try/) | 免费计算资源试用线索 | 综合计算时长不等于独占 GPU 时长 |

## 2. 国内个人开发者渠道

| 平台 | 调研记录 | 使用限制 |
|---|---|---|
| [AMD × 魔搭活动](https://www.modelscope.cn/posts/437059) | MI300X/MI308X 192GB，100小时活动线索 | 资格、库存、账户关联；ROCm 而非 CUDA |
| [魔搭 Notebook](https://modelscope.cn/my/mynotebook) | A10 24GB、36小时免费配置线索 | 是否刷新及剩余额度需登录核验 |
| [AMD 中国开发者计划](https://developer.amd.com.cn/developer-program-intro) | 初始积分可兑换 Radeon Cloud 算力 | 兑换上限、有效期和机型依活动规则；不保证可叠加魔搭权益 |
| [阿里云 PAI](https://help.aliyun.com/zh/pai/product-overview/free-trial-guide) | DSW 750 CU·小时、DLC 100 CU·小时、EAS 500元试用线索 | CU 不等于 GPU 小时，超额可能收费 |
| [腾讯 Cloud Studio](https://cloudstudio.net/) | 首次20机时、每日2机时线索；T4/V100/A10/L40/A800 | 按不同机型倍率抵扣，签到额度有有效期 |
| [并行科技](https://www.paratera.com/) | 新人200元算力券线索 | 抵扣范围和资格待核验 |
| [启智 OpenI](https://openi.org.cn/) | 开源社区 GPU/NPU 资源 | 当前免费额度未确认 |
| [百度 AI Studio](https://aistudio.baidu.com/) | GPU Notebook | 免费额度待确认 |
| [矩池云](https://matpool.com/) | 注册体验金线索 | 当期活动待确认 |
| [OpenBayes](https://openbayes.com/gear/) | GPU 试用入口 | 具体额度待确认 |
| [AutoDL](https://www.autodl.com/) | 多类付费 GPU | 未确认当前零成本试用 |
| [恒源云](https://gpushare.com/) | 新用户优惠线索 | 未确认当前零成本试用 |

阿里云此前调研折算：每月250 CU·小时约对应35.8小时 A10 或17.2小时 V100；三个月 A10 约107小时，具体以官方实时抵扣规则为准。应先领取试用再创建资源。

腾讯此前调研折算倍率：T4 1.2、V100 3.6、A10 3.3、L40 8、A800 14。首赠20机时若完全可用，理论分别对应16.67、5.56、6.06、2.5、1.43小时。每日额度可能过期，不能简单假设可无限累计；不要据此承诺免费连续训练。

## 3. 硬件生态、科研和开源扶持

| 入口 | 调研记录 |
|---|---|
| [AMD Developer Cloud](https://www.amd.com/en/developer/resources/cloud-access.html) | MI300X 192GB 申请制试用，25小时线索；另有科研/HPC及企业评估 |
| [Intel Developer Cloud](https://www.intel.com/content/www/us/en/content-details/768461/intel-devcloud.html) | GPU/FPGA 等开发者资源；当前试用政策待核 |
| [Google TPU Research Cloud](https://sites.research.google/trc/) | 申请制 TPU 科研资源，非 GPU；相关存储可能收费 |
| [NVIDIA Academic Grant](https://www.nvidia.com/en-us/industries/higher-education-research/academic-grant-program/) | 学术机构申请；是否开放新申请需核验 |
| [Hugging Face GPU Grants](https://huggingface.co/docs/hub/spaces-gpus) | 有价值的公开 Spaces 申请 GPU 升级，不是通用无条件训练额度 |

## 4. 创业扶持与算力券

| 入口 | 此前调研额度线索（非承诺） |
|---|---|
| [Runpod Startup](https://www.runpod.io/startup-program) | 早期团队约1000美元；合资格投资团队约5000美元 |
| [AWS Activate](https://aws.amazon.com/startups/credits/) | 不同计划约1000美元至20万美元 |
| [Google Cloud Startup](https://cloud.google.com/startup/benefits) | 初期约2000美元，合资格 AI 创业团队更高 |
| [杭州人工智能产业生态服务平台](https://www.naitg.cn/AI-voucher) | 地方算力券，主要面向合资格机构/企业 |

必须满足各自资格并通过审核。普通云试用金不一定能开 GPU；Google Cloud 普通免费试用限制 GPU，AWS 免费计划不等于 GPU 实例免费。Azure 通用试用金也不保证 GPU 配额。不要把 Vast.ai、Lambda 等付费市场或免费的模型 API 归为免费训练资源。

## 5. 使用策略与工程边界

- 先用本地或 Kaggle 跑小模型、CPU/单卡 smoke test。
- 短时大显存资源用于验证模型可装载性、低精度/并行配置、CUDA 或 ROCm 兼容性和性能。
- 弹性资源用于小规模任务、推理服务和 benchmark；通过统一配置、数据清单和 checkpoint 保持可迁移性。
- 192GB AMD GPU 并不意味着等价 CUDA 环境。必须检查 PyTorch/ROCm、算子、驱动及精度支持。
- 免费额度不足以证明能够完成商业级 4B 模型预训练；按真实 tokens/s 和 GPU-hours 估算。
- 使用前确认价格、自动续费、存储/出网费、实例关闭行为、使用条款和数据隐私；不得为绕过平台额度而批量注册或规避限制。

## 6. 动态资源索引

- [Awesome Compute Access](https://github.com/Han-1413141/awesome-compute-access)
- [FreeAI GPU](https://freeai.zip/gpu)
- [AI Resource Radar](https://ai-resource-radar.github.io/ai-resource-radar/en/scenarios/free-gpu-compute/)
- [Advance Compute Credits](https://advance.to/compute-credits/)

第三方索引只用于发现渠道，不作为当前权益的唯一证据。

相关学习路线：[从零训练 LLM 项目调研](llm-training-projects.md)。
