# LLM Study 📚

> 从零基础到专家级的 LLM 学习、源码阅读、工程实践与研究实验室。

本仓库覆盖从数据、Tokenizer、模型架构、预训练、后训练，到推理引擎、分布式系统、量化和端侧部署的完整知识体系。追求可理解、可定位、可验证、可复现、可迭代，而不是仅仅运行代码。**重理解，轻抽象**：详细解释算法与真实源码，不建设通用训练/推理框架或跨平台基础设施。

## 全局学习与研发规范

- [AGENTS.md](./AGENTS.md)：所有 Agent 和新增/修改代码遵循的全局学习、注释、张量契约、测试与实验规范。
- [文档与代码注释规范](./docs/standards/documentation-and-comments.md)：四级注释模板、架构与时序、Attention 张量计算示例、实验记录和验收清单。
- [Python 类型与命名规范](./docs/standards/python-code-style.md)：强制类型契约、描述性命名、张量语义与静态检查验收。

- [数学推导与参考实现](./docs/standards/mathematical-derivation.md)：公式、实际数据、梯度、张量与真实源码的对应；核心算法不得黑盒化。
- [架构与代码设计](./docs/standards/architecture-and-design.md)：职责、配置、依赖、状态生命周期、重构与设计决策。
- [调试与计算观测](./docs/standards/debugging-and-tracing.md)：分级 Trace、真实中间数值、梯度及性能诊断。
- [学习方法与能力验收](./docs/standards/learning-methodology.md)：从理解、推导到实现、工程、研究的五级能力模型。
- [研究与实验](./docs/standards/research-and-experiments.md)：对照实验、数据/模型版本、评测、指标与复现。
- [测试与质量门禁](./docs/standards/testing-and-quality-gates.md)：静态、单元、集成、设备及交付证据。
- [硬件与设备兼容](./docs/standards/hardware-compatibility.md)：CPU、Apple MPS、NVIDIA CUDA、AMD ROCm；设备、精度、内核和依赖契约。

CPU、MPS、CUDA、ROCm 按项目实际需要适配，不是全部模块的兼容目标。支持与不支持的范围明确说明；不预建统一设备管理层。具体状态见 [MiniMind 设备支持矩阵](./study/minimind/docs/hardware-support.md) 和 [nano-vLLM 模块约束](./study/nano-vllm/AGENTS.md)。质量验收优先现有本地命令和必要测试；严格类型检查及自动化 CI 按实际需求逐步引入，不另建质量平台。

## 仓库目录

| 目录 | 职责 |
|---|---|
| books/ | 中文优先书籍及配套实验源码，本地克隆 |
| projects/ | 独立第三方实践仓库，本地克隆 |
| study/ | 自主学习工程、注释镜像、课程、测试，纳入 Git |
| scripts/ | 源码获取等必要辅助命令 |
| docs/ | 全局规范、调研与学习资料 |

原 MiniMind 与 nano-vLLM 已迁至 study/，保留内部结构。第三方源码独立于自主研究版本。旧版已克隆的源码可通过 `bash scripts/clone_llm_references.sh --migrate` 迁移；新旧项目目录冲突时不会覆盖。迁移前请备份未提交的学习改动、本地虚拟环境和运行产物。

## 根目录环境与 JupyterLab

在仓库根目录运行以下命令。uv 默认选择 Python 3.11，按 `uv.lock` 将 JupyterLab、Python 内核、NumPy、Matplotlib 和 PyTorch 安装到根目录的 `.venv/`。这是书籍 Notebook 和基础 CPU 实验的公共环境。Linux 和 Windows 的 PyTorch 来自官方 CPU 索引，macOS 使用 PyPI wheel。

```bash
uv sync --locked
uv run --locked jupyter lab --no-browser --ip=127.0.0.1
```

用浏览器打开终端打印的本地 URL，在 JupyterLab 左侧进入 `books/`，打开 `.ipynb` 后选择 **Python 3 (ipykernel)**。首次运行书籍代码前先查看单元内容。服务在当前终端前台运行，按 Ctrl+C 可停止。

项目可以保留自己的工作目录，并直接用根环境的 Python。例如从仓库根目录运行 MiniMind 的第 1 章：

```bash
(cd study/minimind && ../../.venv/bin/python -m examples.course_labs --chapter 1)
```

需要专用依赖、CUDA 构建或上游锁文件时，按项目说明使用独立的虚拟环境。若该项目的 Notebook 也要在根目录 JupyterLab 中运行，先在项目环境中安装 `ipykernel`，再用项目的 Python 注册一个具名内核。下面的命令在仓库根目录运行，请按实际项目替换路径和名称。

```bash
projects/01_minimind/.venv/bin/python -m ipykernel install \
  --prefix "$PWD/.venv" --name minimind-project --display-name "MiniMind (project)"
```

注册后，在 Notebook 的 Kernel 菜单选择对应内核。若项目虚拟环境被移动或重建到其他路径，需要重新注册。

## 开源参考源码（本地克隆）

[六组中文优先教材 + 十组实践项目](./docs/research/llm-reference-catalog.md)，共 27 个 Git 仓库。获取真实源码、按项目独立运行和验证，避免将第三方仓库及大体积产物提交到本仓库。

```bash
bash scripts/clone_llm_references.sh --target projects/01_minimind
```

## 中文源码注释

各独立仓库的 `codex/study-annotations` 分支以 `STUDY.md` 为阅读入口，源码中的 `# STUDY:` 注释沿实际调用链解释关键计算。补丁和固定上游版本随主仓库保存。

| 项目 | 本地学习入口 | 可恢复补丁 |
|---|---|---|
| MiniMind | [源码地图与阅读顺序](./study/project-annotations/minimind.md) | [minimind.patch](./study/project-annotations/minimind.patch) |
| nanochat | [源码地图与阅读顺序](./study/project-annotations/nanochat.md) | [nanochat.patch](./study/project-annotations/nanochat.patch) |
| SmolLM 文本 | [源码地图与阅读顺序](./study/project-annotations/smollm-text.md) | [smollm-text.patch](./study/project-annotations/smollm-text.patch) |

其他书籍和项目的固定版本、学习范围与补丁见[完整索引](./study/project-annotations/README.md#其他项目与书籍)。本地已有学习分支时可直接切换，例如 `git -C projects/01_minimind switch codex/study-annotations`。重克隆后，按[恢复说明](./study/project-annotations/README.md#重克隆后恢复)应用对应补丁。以 MiniMind 为例，在主仓库根目录执行以下命令。

```bash
(
set -e
repo=projects/01_minimind
base=96de8920ad12d888fb5c1c8ab4a42065f4c2ed98
git -C "$repo" cat-file -e "$base^{commit}" || git -C "$repo" fetch --depth 1 origin "$base"
git -C "$repo" switch -c codex/study-annotations "$base"
git -C "$repo" -c core.whitespace=cr-at-eol apply --index --whitespace=error "$PWD/study/project-annotations/minimind.patch"
git -C "$repo" commit -m "docs: restore Chinese study annotations"
.venv/bin/python study/project-annotations/verify_annotations.py "$repo" "$base"
)
```

## 研究报告

| 文档 | 内容 |
|---|---|
| [从零训练 LLM：开源项目与学习路线](./docs/research/llm-training-projects.md) | MiniMind、nanochat、SmolLM、CS336、Olmicro、训练框架、数据集及逐级复现路线 |
| [国内外免费 GPU 算力资源](./docs/research/free-gpu-resources.md) | 免费 Notebook、开发者云、算力券与科研扶持；时效和计费限制 |

## 全局学习地图

以下为学习方向，不代表各模块均已实现。

| 阶段 | 核心学习内容 | 状态 |
|---|---|---|
| 01 数据与 Tokenizer | 数据质量、配比、去重、分词、数据加载 | MiniMind 课程与注释版已编写 |
| 02 模型架构 | Transformer、Dense/MoE/Hybrid、Attention、数学与张量 | MiniMind 课程与注释版已编写 |
| 03 预训练 | 随机初始化、loss、梯度、优化器、训练配方 | MiniMind 24章 V2 教学升级；本地课程与完整训练待验证 |
| 04 后训练 | SFT、偏好对齐、RL、工具调用 | MiniMind 已提供源码、课程及本地验证入口 |
| 05 评测与实验 | benchmark、消融、数据反馈、实验复现 | MiniMind 教学实验与 checkpoint 检查 |
| 06 推理引擎 | Prefill/Decode、KV Cache、调度、GPU kernel | 已有 nano-vllm 教程 |
| 07 分布式与部署 | 多卡并行、低精度、量化、端侧部署 | 规划 |

## 📂 学习模块

| 模块 | 主题 | 说明 |
|:----:|:----:|:----:|
| [MiniMind](./study/minimind/) | 从零训练 LLM | 固定上游版本、24章 V2 课程、全 Python 注释镜像、按领域组织的数学/训练实验与原版训练运行器；[本地验证指南](./study/minimind/docs/local-validation.md) |
| [nano-vllm](./study/nano-vllm/) | LLM 推理引擎 | 通过 ~1200 行代码的轻量级 vLLM 实现，深入理解 LLM 推理引擎的每一个核心概念 |

## 🚀 Nano-vLLM 学习教程

基于 [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) 项目，编写了 **12 章深度学习教程**，面向了解 Transformer 基础的工程师，从浅到深完整覆盖 LLM 推理的所有核心知识点。

### 教程目录

**基础篇**
- [第1章：LLM 推理全景概览](./study/nano-vllm/docs/chapters/01-llm-inference-overview.md) — 推理引擎架构、三大挑战
- [第2章：自回归生成原理](./study/nano-vllm/docs/chapters/02-autoregressive-generation.md) — 条件概率、Sequence 状态机
- [第3章：Tokenizer 与采样策略](./study/nano-vllm/docs/chapters/03-tokenizer-and-sampling.md) — BPE 分词、Temperature、Gumbel-Max
- [第4章：KV Cache 核心优化](./study/nano-vllm/docs/chapters/04-kv-cache.md) — KV 缓存原理、显存计算、GQA

**进阶篇**
- [第5章：Prefill 与 Decode 两阶段](./study/nano-vllm/docs/chapters/05-prefill-and-decode.md) — 计算密集 vs 内存密集
- [第6章：PagedAttention 显存管理](./study/nano-vllm/docs/chapters/06-paged-attention.md) — 分页内存、Block 管理、Prefix Caching
- [第7章：请求调度与 Continuous Batching](./study/nano-vllm/docs/chapters/07-scheduling.md) — 动态批处理、抢占机制
- [第8章：FlashAttention 与 Triton Kernel](./study/nano-vllm/docs/chapters/08-flash-attention.md) — GPU 内存层次、Tiling 优化

**高级篇**
- [第9章：CUDA Graph 加速](./study/nano-vllm/docs/chapters/09-cuda-graph.md) — Kernel Launch 开销、Graph 捕获与重放
- [第10章：张量并行多 GPU 推理](./study/nano-vllm/docs/chapters/10-tensor-parallel.md) — Column/Row 并行、AllReduce
- [第11章：模型架构与权重加载](./study/nano-vllm/docs/chapters/11-model-architecture.md) — Qwen3 结构、safetensors 加载
- [第12章：性能调优与 Benchmark](./study/nano-vllm/docs/chapters/12-benchmark.md) — 吞吐量测量、参数调优实战

### 快速开始

```bash
# 安装 nano-vllm
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git

# 下载模型（约 1.2GB）
huggingface-cli download Qwen/Qwen3-0.6B --local-dir ~/huggingface/Qwen3-0.6B/

# 运行示例
python study/nano-vllm/example.py
```

### 学习路线

```
第1章（全景）→ 第2章（自回归）→ 第3章（采样）→ 第4章（KV Cache）
    ↓
第5章（两阶段）→ 第6章（PagedAttention）→ 第7章（调度）
    ↓
第8章（FlashAttention）→ 第9章（CUDA Graph）→ 第10章（张量并行）
    ↓
第11章（模型架构）→ 第12章（Benchmark）
```

## 📝 License

本仓库中的教程内容采用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 协议。nano-vllm 源码遵循其原始 [MIT License](./study/nano-vllm/LICENSE)。MiniMind 上游源码及 tokenizer 文件遵循其原始 [Apache-2.0 License](./study/minimind/upstream/LICENSE)，版本记录见 [UPSTREAM.md](./study/minimind/UPSTREAM.md)。
