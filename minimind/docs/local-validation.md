# MiniMind 本地完整验证指南

目标：先验证原始/注释版的语义、数学与最小模型，再验证实际 trainer 各阶段。所有命令都是前台执行，用户可以逐步观察日志；不默认下载模型、开启云资源或长时间训练。

## 0. 环境与依赖

先阅读 [设备支持矩阵](hardware-support.md) 与 [全局硬件规范](../../docs/standards/hardware-compatibility.md)。CPU、MPS、CUDA、ROCm 按实际需要适配；不支持的功能直接说明。保留现有设备入口，不计划建设统一设备层。以下设备命令是候选检查，非必须逐一完成的全平台测试清单。

建议建立 Python 3.11 环境（上游 numpy 1.26.4 等固定依赖不一定支持最新 Python）。先按 [PyTorch 官方安装指引](https://pytorch.org/get-started/locally/) 选择 CPU/CUDA/ROCm 版本，不盲目安装不匹配的 CUDA wheel。

```bash
git clone https://github.com/GM-HZ/llm_study.git
cd llm_study/minimind
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# 按本机硬件安装 torch，再检查
python -c "import torch; print(torch.__version__, 'CUDA build:', torch.version.cuda, 'HIP build:', torch.version.hip); print('GPU API:', torch.cuda.is_available(), 'MPS:', torch.backends.mps.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda/HIP GPU')"
```

仅课程实验依赖 torch。真实 smoke 与训练器额外依赖：

```bash
python -m pip install -r requirements-smoke.txt
```

如实际 RL/部署缺少依赖，按错误及 [上游完整 requirements](../study/requirements.txt) 安装对应包；完整依赖包括 Web/API、SGLang 外部服务等可选路径，不必一开始全部装。NVIDIA CUDA 与 AMD ROCm 的 torch 构建/安装方式不同，但 HIP 构建仍使用 cuda:N 和 torch.cuda 接口，通过 torch.version.hip 确认 AMD 后端。Apple MPS 使用 mps，原版 trainer 含 CUDA AMP/NCCL 等逻辑，不保证 MPS 完整训练；先用 CPU，MPS 仅做明确候选 smoke。低精度按实际硬件、torch 版本和算子支持选择，记录 requested/actual dtype；不能将原版自动回退视为无影响。

## 1. 无外部权重的基础验证

```bash
python tools/verify_annotations.py
python -m examples.course_labs --all
# 单独验证第01章（所有章节使用同一入口）
python -m examples.course_labs --chapter 1
python -m unittest discover -s tests -v
```

- verify_annotations.py：全部22个 Python 文件的去注释文本和 AST 必须一致。
- 第01–24章 V2 统一入口：按六个知识领域直接导入；输出有限 JSON（allow_nan=False），断言失败立即停止。按 `--chapter 1`、`--chapter 20` 等单独定位。
- 第01章旧版本 CPU 实测5项回归通过；V2 保留原断言并新增 CE、AdamW、GQA、RoPE、DPO、mask、蒸馏、工具等负例与数值检查，当前版本待本地重验。
- tests：课程所有子测试、原有 tensor tests、命令生成/fixture schema 测试。课程实验不下载任何数据。

## 2. 固定 tokenizer / Dataset 与真实模型 smoke

先确认真实本地 tokenizer 与 PretrainDataset/SFTDataset/DPODataset 的格式和标签（不训练模型；需 requirements-smoke.txt）：

```bash
python -m examples.tokenizer_dataset_smoke --source study
python -m examples.tokenizer_dataset_smoke --source upstream
```

输出中英混合文本 ID 与 decode、预训练监督数、SFT 逐位置 token/next_label/监督状态、DPO chosen/rejected shift 与 mask。若固定上游的实际行为不满足断言，保留错误，不改原版来掩盖问题。

然后验证真实模型：

```bash
python -m examples.minimind_smoke --source upstream --device cpu
python -m examples.minimind_smoke --source study --device cpu
# Apple MPS 候选 FP32 验证，先确认 torch.backends.mps.is_available()
python -m examples.minimind_smoke --source study --device mps
# NVIDIA CUDA 或 AMD ROCm（HIP 构建）候选验证，分别确认实际 backend
python -m examples.minimind_smoke --source study --device cuda:0
```

两个源版本应在同设备/版本/seed 下保持一致的模型行为。脚本实际检查 dense forward、CE 标签对齐、有限梯度、AdamW 参数变化、因果 mask、KV cache 全量/增量 logits 等价、greedy 生成、state_dict 恢复以及 MoE router 梯度。配置 D=32,L=2,V=32；直接构造 ID，不用实际 tokenizer。GPU 路径为 FP32 smoke，不测 FP16/BF16 性能。以上 MPS/CUDA/ROCm 命令均未在本轮实测；若出现不支持的算子，记录错误，不启用静默 CPU fallback 宣称兼容。

## 3. 实际 trainer 的全流程小规模验证

运行器将固定源码复制到隔离 workspace（默认 runs/tiny），自造 JSONL fixture；固定原版 tokenizer 保持6400词表。默认 D=64,L=2、microbatch=2、seq=96、epochs=1；RL 生成最多16个新 token/轮，2条生成/组，Agent 总训练长度256。此配置仅为执行链路，不是有效训练规模。

先查看实际命令，不创建 workspace 或运行进程：

```bash
python -m tools.run_stage all --mock-reward --dry-run
```

再逐个阶段：

```bash
python -m tools.run_stage prepare
python -m tools.run_stage tokenizer
python -m tools.run_stage pretrain
python -m tools.run_stage sft
python -m tools.run_stage lora
python -m tools.run_stage dpo
python -m tools.run_stage ppo --mock-reward
python -m tools.run_stage grpo --mock-reward
python -m tools.run_stage cispo --mock-reward
python -m tools.run_stage agent --mock-reward
python -m tools.run_stage distill
python -m tools.run_stage eval --weight full_sft
python -m tools.run_stage export --weight full_sft
```

Tokenizer 新训练结果放在 model_learn_tokenizer/，不会替换主线固定词表，避免小语料词表 ID 与模型不一致。实际训练所有分支默认 dense；MoE 在真实 smoke 单独验证。LoRA 是 adapter 分支，DPO/PPO/GRPO/CISPO/Agent 从同一 full_sft 基线独立启动，不是一条必须串行叠加的训练链。蒸馏用 SFT student 与 DPO teacher 测试两模型接线（非高质量教师配方）。

**测试奖励与真实奖励的区别：** --mock-reward 通过明确的测试专用注入器替换 LMForRewardModel，保留实际 PPO/GRPO/CISPO/Agent trainer 的 rollout 和优化逻辑，用简单固定规则提供标量。这不是训练出的 RM，也不保证小模型会生成正确的工具调用或获得非零 advantage。真实训练使用 --reward-model /path/to/trusted-local-reward-model；上游有 trust_remote_code 路径，只有可信本地模型才可加载。运行器默认 HF offline，不自动下载。SGLang 是额外后端，需用户另行准备服务并验证 logprob 和同步协议。

确认单步通过后，使用新 workspace 执行所有阶段（export 单独执行）：

```bash
python -m tools.run_stage all --workspace runs/full-cpu --mock-reward
```

CUDA/ROCm 候选 GPU 示例（分别使用对应 PyTorch 构建、独立目录，选择硬件支持的 dtype；MPS 完整 trainer 暂不推荐）：

```bash
python -m tools.run_stage all --workspace runs/full-gpu --device cuda:0 --dtype bfloat16 --mock-reward
```

实际日志、argv、返回码及开始/结束时间位于 workspace/logs，workspace.json 记录 source/profile/git commit；out/ 与 checkpoints/ 保存产物。任一阶段非0退出，后续自动停止，不伪装成功。默认拒绝覆盖现有主要产物；使用新 workspace 更适合重复实验。--resume 用于同配置的中断恢复，不能保证原版任意 microstep 精确恢复；--overwrite 为显式允许覆盖。不同架构/配置请新建 profile 与 workspace。

| 阶段 | 依赖 | 预期主要产物（hidden=64, dense） |
|---|---|---|
| tokenizer | 合成文本 | model_learn_tokenizer/ |
| pretrain | none | out/pretrain_64.pth |
| sft | pretrain | out/full_sft_64.pth |
| lora | full_sft | out/lora_tiny_64.pth |
| dpo | full_sft | out/dpo_64.pth |
| ppo | full_sft + reward | out/ppo_actor_64.pth（以及 critic/resume 状态） |
| grpo/cispo | full_sft + reward | out/grpo_64.pth / cispo_64.pth |
| agent | full_sft + reward | out/agent_64.pth |
| distill | full_sft + dpo | out/full_dist_64.pth |
| eval | 指定完整权重 | heldout CE / perplexity / greedy 输出（日志） |
| export | 指定完整权重 | export/<weight>/（配置、权重、tokenizer；加载需自定义 MiniMind 类） |

## 4. 多卡及更真实的训练

多卡不能用独立 CPU 实验声称已验证。准备隔离目录后，可使用原版/注释版 trainer 的 torchrun 入口。以下为有两张可用 CUDA GPU 的小规模 DDP 验证（待本地运行）：

```bash
python -m tools.run_stage prepare --workspace runs/ddp
cd runs/ddp/trainer
torchrun --standalone --nproc_per_node=2 train_pretrain.py --hidden_size 64 --num_hidden_layers 2 --use_moe 0 --epochs 1 --batch_size 2 --max_seq_len 96 --accumulation_steps 1 --num_workers 0 --from_weight none --data_path ../dataset/pretrain.jsonl --save_weight ddp_smoke --log_interval 1 --save_interval 1 --dtype float16
```

验证 rank/local rank、各 rank 数据、参数/梯度同步、主进程写盘、global batch=4、实际 tokens/s 与显存。不要用两个GPU总显存当单卡容量。ROCm 下相应通信后端、MPS、SGLang、torch.compile、量化 kernel、NPU 均需独立实测；NCCL 命令不能作为 CPU/MPS 支持的证据。

真实语料训练按 [固定上游 README](https://github.com/jingyaogong/minimind/tree/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98) 获取或自建合法数据集。先检查每阶段数据 schema、有效 token、模板、许可、数据版本和配比；按计算预算增大模型、序列、数据和 batch。记录真实环境、有效 tokens/s、GPU-hours、峰值显存、checkpoint、评测与失败。模型权重、语料、日志不入 Git。

## 5. 当前验证状态与故障定位

本轮 V2 已完成课程代码/文档改写与仓库结构、符号、链接核对；执行容器无法访问 GitHub 远端，未运行 V2 Python 语法/严格类型检查、PyTorch 课程测试、AST verifier、真实 tokenizer/model smoke 或完整 trainer。本地结果以实际命令为准。验收见 [实验003](../experiments/003-course-v2.md)。遇到异常不要跳过失败测试。

- ImportError：检查 Python、torch 与 transformers/datasets 版本；避免混入别的 model 包。
- shape mismatch：核查 hidden、layers、Hq/Hkv、V 与 checkpoint；不要依赖 strict=False 静默加载。
- NaN：检查有效 label、mask、FP16 溢出、梯度、loss/ratio/奖励分布。
- OOM：降低 seq_len、microbatch、生成数/长度；RL 有 policy/ref/critic/reward 多模型显存。
- CUDA/NCCL：核对驱动、torch 构建、GPU、rank/collective；单卡通过后再多卡。
- Agent 不调用工具：tiny checkpoint 的能力不足是预期可能性，不代表模型已经学会 Agent；先核查 parser/环境/mask，再使用真实训练数据与能力评测。

验收记录模板：[实验002](../experiments/002-local-validation.md)。
