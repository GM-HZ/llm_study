# 文档与代码注释规范

本文是根目录 [AGENTS.md](../../AGENTS.md) 的执行细则；Python 代码同时遵守 [类型与命名规范](python-code-style.md)。目标是使读者从第一次接触 LLM，逐步达到能够独立阅读、实现、调试和优化真实系统的程度。

相关规范：[数学推导与参考实现](mathematical-derivation.md)、[学习方法与能力验收](learning-methodology.md)、[架构与代码设计](architecture-and-design.md)、[调试与计算观测](debugging-and-tracing.md)、[硬件兼容](hardware-compatibility.md)。

详细教学说明不意味着必须增加代码抽象或模板文件。简单主题可将架构、时序、源码定位、练习及运行说明放在同一文档；复杂模块才分开组织。遵循根 AGENTS.md 的「重理解，轻抽象」。

## 1. 学习文档模板

每个主题依次提供：问题与动机、前置知识、直觉、数学、最小可运行示例、源码地图、工程实现、实验、进阶与限制。对于篇幅较大的主题，拆分为基础篇、实现篇、工程篇；不要简单按源码文件逐一罗列。

建议模块文档结构（按规模裁剪）：

```text
module/
  AGENTS.md              # 模块特有约束
  README.md              # 学习路线和运行入口
  docs/
    architecture.md      # 边界、组件、数据流、状态与时序
    source-map.md        # 路径、类、方法、调用链
    concepts/            # 公式、原理、手算案例
    experiments/         # 训练或推理实验及结果
  src/                   # 带分层注释的学习实现
  tests/                 # 数值、边界、行为、回归测试
  examples/              # 最小可执行示例
  configs/               # 可复现配置
```

如果保留第三方项目的原始目录布局，不强制改名；新增讲解与学习补丁应明确来源。

### 四级注释的强制要求

- 仓库/模块：README 说明使命、读者、学习地图、环境及运行入口；架构说明职责、非目标、组件与依赖、目录/文件职责、真实源码路径及类/函数、数据/控制流、状态生命周期、错误、扩展点和取舍。跨组件、异步、分布式、多阶段逻辑配流程/时序图；列出实际设备支持、依赖、测试与复现命令。
- 文件：合法 module docstring 或文件头注释，不破坏 shebang、编码声明和许可证。说明所属阶段、上下游调用者、主要入口和类/函数、文件内部执行顺序、数据与状态流、副作用、dtype/device/shape 与进程/rank 关系；必要时引用内部时序图。上游移植记录来源与版本。
- 类/函数/方法：重要类、公开接口、核心算法及非平凡内部方法均说明功能与理由、参数/返回值含义/类型/单位/默认值、前置条件、异常、边界、副作用、状态变化、不变量、步骤、公式及适用复杂度；按需加最小示例与调用关系。类型标注与 docstring 互补。
- 行/块：对关键张量运算、Attention、Mask、Softmax、Loss、梯度、优化器、采样、数值稳定、缓存、显存、通信、同步、状态迁移及恢复写贴近代码的中文解释。说明做什么、为什么、数据如何变化、后续不变量；初学者易误解处逐行解释。简单赋值/import/getter 不机械复述，连续共享意图的语句可用块注释。不能以代码自解释为由省略关键计算理由。

源码定位优先相对路径与真实符号，不以易失效的裸行号作为唯一依据。架构图、时序图和文档必须区分真实实现、示意与未来设计。中文为默认讲解语言，保留标准英文术语并首现解释。

### 架构图与源码时序

至少回答：谁调用谁、输入是什么、输出是什么、数据存在哪里、哪些操作改变状态、哪里执行计算、哪里可能失败。静态架构图不能替代运行时序图。

以下图是教学示意，并非仓库当前已经实现的训练引擎。

```mermaid
sequenceDiagram
    participant D as DataLoader
    participant T as Trainer
    participant M as Model
    participant O as Optimizer
    participant C as Checkpoint
    D->>T: input_ids, labels [B,T]
    T->>M: forward(input_ids)
    M-->>T: logits [B,T,V]
    T->>T: masked loss + backward
    T->>O: update parameters at accumulation boundary
    T->>C: save at configured interval
```

真实模块须补充相关路径、函数、调用条件、异常分支、训练/推理差异以及分布式通信。不画出尚未实现的功能作为当前事实。

## 2. 数学与张量契约

统一符号，但避免不同模块的同名符号混淆：

| 符号 | 含义 |
|---|---|
| B | batch size |
| T | 序列长度 |
| D | hidden size |
| H | attention heads |
| Dh | 每个 head 的维度 |
| V | 词表大小 |
| Tq/Tk | query/key 序列长度 |
| Hq/Hkv | query/KV heads 数量 |

矩阵乘法需要指出收缩轴；broadcast 需要指出虚拟扩展的轴；reduce 指明归约轴、分母及被 mask 元素；reshape 不改变元素数量，transpose 改变轴顺序，二者不能混淆。对分布式操作同时记录逻辑全局形状与每个 rank 的局部形状。

### 张量计算强制契约

每个非平凡 tensor 操作（reshape/view/flatten、transpose/permute、unsqueeze/squeeze、broadcast、matmul/einsum、gather/scatter、repeat、concat/split、mask、reduce）必须记录前后 shape 和轴顺序、变换理由、公式与收缩/归约轴、约束/不变量、dtype/device/stride/layout、拷贝与同步风险、梯度/数值稳定和适用测试。对分布式区分全局/局部张量；对 MHA/GQA/MQA 使用真实 heads 契约；对 mask 标出 True/False 或 0/−∞ 极性及广播形状。量化标出 scale、zero point（适用时）、group size、存储/计算精度。对性能路径区分 FLOPs、带宽、内存、通信和 kernel launch。核心数学还需小型实际数值和参考实现，见数学规范。

### 教学代码示例：标准多头注意力

下面是标准 MHA 的**示意实现**，不代表当前仓库已经新增此源码，也不覆盖 GQA、KV Cache、RoPE、Dropout、padding mask、FlashAttention 等完整生产功能。

```python
"""标准 MHA 的 causal attention 教学参考实现。

定位：Transformer attention 子层；假设 Q/K/V 已经投影并拆分 head。
数据流：QK^T -> 缩放 -> causal mask -> softmax -> 与 V 相乘。
上游：Q/K/V projection；下游：合并 head 与 output projection。
"""

import math
import torch


def causal_attention(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
) -> torch.Tensor:
    """计算等长序列的标准 causal self-attention。

    Args:
        query_states, key_states, value_states: [B, H, T, Dh]；同一 device、相同浮点 dtype。
            B=batch，H=head 数，T=序列长度，Dh=head 维度。
    Returns:
        [B, H, T, Dh]；与 query_states 相同 dtype。
    Preconditions:
        Q/K/V 等形，T > 0；仅适用于本例的完整等长序列。
    Complexity:
        计算 O(B*H*T*T*Dh)，显式 attention_scores 占 O(B*H*T*T) 空间。
    """
    assert query_states.ndim == 4 and query_states.shape == key_states.shape == value_states.shape
    assert query_states.dtype == key_states.dtype == value_states.dtype
    assert query_states.device == key_states.device == value_states.device
    sequence_length: int = query_states.shape[-2]
    head_dimension: int = query_states.shape[-1]
    assert sequence_length > 0 and head_dimension > 0

    # K: [B,H,T,Dh] -> [B,H,Dh,T]；交换最后两轴，
    # 使 query 与每一个 key 的 Dh 特征维度收缩。
    # 教学版显式用 FP32 计算 attention_scores，以减少低精度溢出风险；
    # 生产优化版本可能采用 fused kernel，避免显式临时张量。
    attention_scores: torch.Tensor = query_states.float() @ key_states.float().transpose(-2, -1)
    # [B,H,T,T]：attention_scores[b,h,i,j] = sum_d Q[b,h,i,d]*K[b,h,j,d]
    # 除 sqrt(Dh) 控制点积尺度，避免维度增大使 softmax 过于饱和。
    attention_scores = attention_scores / math.sqrt(head_dimension)

    # [T,T] -> 隐式 broadcast 至 [B,H,T,T]。
    # True 代表未来位置 j>i，不允许当前 token 读取。
    future_token_mask: torch.Tensor = torch.ones((sequence_length, sequence_length), device=query_states.device, dtype=torch.bool).triu(1)
    attention_scores = attention_scores.masked_fill(future_token_mask, float("-inf"))

    # 沿 key 位置 j 归一化，每个 query 的可见权重和为 1。
    # 本例每行至少有自身可见，不产生全 -inf 的 softmax 行。
    attention_weights: torch.Tensor = torch.softmax(attention_scores, dim=-1)

    # [B,H,T,T] @ [B,H,T,Dh] -> [B,H,T,Dh]；
    # 收缩 key 位置轴 j，输出是可见 value 的加权求和。
    # FP32 参考计算后转回输入 dtype，保留接口契约。
    return (attention_weights @ value_states.float()).to(query_states.dtype)
```

具体小例子：B=1，H=2，T=3，Dh=4。Q/K/V 均为 [1,2,3,4]，K 转置后为 [1,2,4,3]，scores 为 [1,2,3,3]，输出为 [1,2,3,4]。若随后合并 head，应先转换为 [1,3,2,4] 再合并为 [1,3,8]，必要时解释 contiguous 与 reshape 是否产生拷贝。

此示例未实际执行，不将其描述为经过测试的代码。

## 3. 专家级解释的补充要求

- 反向传播：哪些变量需要梯度？梯度经过哪些算子？detach 与 no_grad 为什么存在？loss reduction 与梯度累积如何影响梯度尺度？
- 数值稳定：低精度的范围、累积精度、NaN/Inf、logsumexp、mask 的全遮蔽行。
- 内存和性能：stride、view、拷贝、GPU kernel、HBM、计算/带宽/通信瓶颈。理论复杂度和实测要分开。
- 并发和分布式：rank、进程组、global/local shape、通信顺序、同步点、死锁与恢复。
- 工程取舍：参考实现与优化实现、替代算法、成立条件、适用设备、为什么没有选另一种方案。
- 版本与来源：论文、官方源码、commit、许可证；上游代码与教学改写分开标识。

## 4. 实验记录模板（简版）

完整研究控制、硬件环境、产物与评测口径见 [研究与实验规范](research-and-experiments.md)。

```yaml
experiment: example-name
status: planned  # planned / running / completed / failed
question: ""
hypothesis: ""
git_commit: ""
dataset:
  name: ""
  revision: ""
  license: ""
  filtering: ""
  mix: {}
tokenizer:
  revision: ""
model:
  architecture: ""
  parameters: null
training:
  tokens: null
  context_length: null
  micro_batch: null
  global_batch: null
  gradient_accumulation: null
  optimizer: ""
  learning_rate: null
  schedule: ""
  dtype: ""
  seed: null
environment:
  gpu: ""
  gpu_count: null
  framework: ""
  versions: {}
command: ""
metrics:
  tokens_per_second: null
  peak_memory_bytes: null
  gpu_hours: null
  loss: null
artifacts: []
limitations: []
```

空值代表未确定或未测量；不得自动填入看似合理的数字冒充实验结果。对照实验需尽量控制数据、token 预算、模型配置、评测设置与随机因素。

## 5. 验收清单

- [ ] 新手能找到前置知识、动机、手算示例与最小运行命令。
- [ ] 模块边界、目录职责、入口、跨模块/文件内部时序均清楚。
- [ ] 重要函数具备参数、返回值、不变量、异常及必要复杂度说明。
- [ ] 自主 Python 代码的函数签名、类状态与核心变量具备精确类型；命名清楚表达语义，缩写有明确依据。
- [ ] 关键语句解释原因；张量操作明确前后 shape、轴含义与变换理由。
- [ ] 关键 dtype、device、梯度、数值稳定、内存布局和并行语义已说明。
- [ ] 测试覆盖数值、边界、因果性、梯度/状态及适用的回归场景。
- [ ] 提供真实运行命令、验证结果、未验证项与环境限制。
- [ ] 文档与实际代码一致；链接、配置、实验记录和来源已同步。
- [ ] 核心算法存在可执行原理参考、实际数值、数学对应和适用梯度对照；核心计算可通过具名变量、手算、调试器或现有实验观察；不要求专门 trace 系统。
- [ ] 学习目标、适用层级的验收、练习及答案/提示清楚；设备/dtype 支持范围与实际检查证据一致。
- [ ] 没有泄露密钥、无许可数据、未经证实的性能声明。
