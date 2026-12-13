# LLM 学习参考源码

[六组书籍](../../books/README.md)与[十组实践项目](../../projects/README.md)共 27 份学习源码，直接随 main 提供。按[根目录说明](../../README.md)运行。另需独立上游副本时，指定仓库外的新目录，例如 `bash scripts/clone_llm_references.sh --target projects/01_minimind ../upstreams`。该副本跟随上游默认分支。

## 书籍与实验教材（6 组）

| 目录（位于 books/ 下） | 来源与学习内容 |
|---|---|
| 01_llms_from_scratch | [中文代码](https://github.com/MLNLP-World/LLMs-from-scratch-CN)、[原作者](https://github.com/rasbt/LLMs-from-scratch)：从零实现 GPT、预训练和微调 |
| 02_happy_llm | [Happy-LLM](https://github.com/datawhalechina/happy-llm)：中文 LLM 原理与训练实践 |
| 03_reasoning_from_scratch | [中文代码](https://github.com/MLNLP-World/reasoning-from-scratch-CN)、[原作者](https://github.com/rasbt/reasoning-from-scratch)：推理模型、RL、蒸馏 |
| 04_rlhf_book | [中文译本](https://github.com/jweihe/RLHF-book-Chinese)、[上游](https://github.com/natolambert/rlhf-book)：RLHF 理论与配套材料，算法实验结合 Open-R1/verl |
| 05_easy_rl | [Easy-RL](https://github.com/datawhalechina/easy-rl)：强化学习基础、配套实战子模块 |
| 06_d2l_zh | [动手学深度学习](https://github.com/d2l-ai/d2l-zh)：数学、PyTorch、神经网络与 Attention |

商业出版物的公开配套代码不等同于书籍全文的开源授权；中文译本与上游代码可能不同步。

## 实践项目（10 组）

| 目录（位于 projects/ 下） | 来源与学习内容 |
|---|---|
| 01_minimind | [MiniMind](https://github.com/jingyaogong/minimind)：预训练、SFT、RL 的完整小模型训练链路 |
| 02_cs336 | [Stanford CS336](https://cs336.stanford.edu/)：课程、基础模型、训练系统、Scaling、数据、对齐五个编程作业 |
| 03_nanochat | [nanochat](https://github.com/karpathy/nanochat)：高效端到端训练 |
| 04_smollm | [SmolLM](https://github.com/huggingface/smollm)：真实小模型训练配方 |
| 05_olmo | [OLMo](https://github.com/allenai/OLMo)、[OLMo-core](https://github.com/allenai/OLMo-core)、[Dolma](https://github.com/allenai/dolma)、[Open Instruct](https://github.com/allenai/open-instruct)：开放工业级数据、预训练与后训练 |
| 06_marin | [Marin](https://github.com/marin-community/marin)：真实训练与科研实验 |
| 07_datatrove | [DataTrove](https://github.com/huggingface/datatrove)：数据清洗、过滤、去重 |
| 08_llm_c | [llm.c](https://github.com/karpathy/llm.c)：C/CUDA 底层训练 |
| 09_open_r1 | [Open-R1](https://github.com/huggingface/open-r1)：推理模型后训练 |
| 10_verl | [verl](https://github.com/verl-project/verl)：分布式 RL 与训推协同 |

## 实践约定

每个项目独立安装依赖（优先考虑 uv，也可使用上游工具），先运行最小实验，记录命令、设备、Python/框架版本、数据版本、commit、loss/评测和限制；再修改参数或实现进行对照实验。CPU、MPS、CUDA、ROCm 按项目实际支持情况选择。CS336 作业需要自己完成实现，工业级项目以缩小配置的实验和源码研究为主，不要求在单卡复现完整训练预算。

更多知识体系见 [研发规范](../../AGENTS.md) 与 [训练项目调研](llm-training-projects.md)。
