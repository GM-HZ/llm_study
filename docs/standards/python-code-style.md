# Python 类型与命名规范（强制）

本文是根目录 [AGENTS.md](../../AGENTS.md) §4 的执行细则，与 [文档与注释规范](documentation-and-comments.md) 共同约束 LLM Study 自主编写与重构的 Python 代码。目标不是把 Python 改成 Rust，而是使读者在接口、变量、数学公式和数据流之间建立稳定的映射。优先可理解、可检查、可调试，而不是最少的代码字符。

## 1. 适用范围与版本

- 自主实现、examples、tools、tests、配置处理、实验和运行器必须遵守本规范，包括文档中新增的完整 Python 实现示例。
- 默认使用兼容 Python 3.11 的写法（内置 list/dict/tuple 泛型、PEP 604 联合类型、typing 扩展）。模块如需支持更早版本，应记录原因与对应语法。
- 固定第三方原版及只允许新增注释的镜像不做行为修改、签名修改或重命名。通过注释、符号映射和独立 typed 教学实现解释原始代码。上游 API、配置键、checkpoint keys、序列化 schema 不因内部命名规范随意更改。
- 既有自主代码若不合规，按独立重构任务迁移，建立基线测试后保持行为与可复现性；不要用删除测试或改宽类型掩盖问题。本规范生效不代表历史代码已整改。

## 2. 强制类型标注

### 2.1 接口

所有函数与方法均标注参数和返回值，含私有函数、嵌套函数、回调、测试方法和构造方法（`__init__(...) -> None`）。self/cls 通常不显式标注；需要表达实际子类返回时可使用 Self。无值返回明确写 None。位置参数、关键字参数和可变参数（*args/**kwargs）仍须明确元素类型，必要时使用 overload、TypeVar、ParamSpec、Protocol 或 TypedDict。

类中持有的状态、模块级配置和常量、核心中间结果（张量、模型输出、梯度、优化器、学习率、批次、mask、训练状态、外部数据及跨步骤对象）显式标注。简单而显然的临时局部变量、循环计数器可推断，不要求为每一行添加重复类型。对 tuple 解包可先标注来源或采用具名结构，避免无效语法。

| 场景 | 推荐写法 |
|---|---|
| token ID 序列 | `list[int]` 或只读参数 `Sequence[int]` |
| 数值指标映射 | `dict[str, float]` |
| 可选 attention mask | `torch.Tensor \| None` |
| 两个确定的标量 | `tuple[float, float]` |
| 可调用奖励函数 | `Callable[[str], float]`；复杂契约使用 Protocol |
| 模型与训练配置 | dataclass 或明确的配置类 |
| JSON 固定字段/训练 batch | TypedDict 或解析验证后构造 dataclass |
| 未知外部输入 | object，经 isinstance/解析/校验收窄 |
| 有限模式选择 | Literal，例如 `Literal["grpo", "cispo"]` |

避免裸 list/dict/tuple、无必要的 Any、宽泛 object 返回、无类型 *args/**kwargs、未限定的多态返回、大范围忽略类型错误。第三方动态 API 缺少可靠类型时可以使用最小范围的适配函数、Protocol、经验证的 cast，或必要的局部 type: ignore（记录错误码/原因）。不得假设 cast 具有运行时校验作用。

### 2.2 张量不只是一种 Python 类型

`torch.Tensor` 表明对象类型，但本身不约束 rank、shape、dtype、device、layout 或 requires_grad。每个重要张量参数、返回值及中间变换都必须配合 [张量注释规范](documentation-and-comments.md#2-数学与张量契约)：

- 给出输入输出 shape、轴含义、dtype/device、mask 极性、单位及是否参与梯度。
- 说明 reshape、transpose、broadcast、matmul、gather/reduce 的轴、原因、边界与潜在拷贝。
- 核心数据边界通过必要的运行时校验与数值测试验证契约；不要在 GPU 热路径无条件加入会同步设备的检查。
- 可按需使用 `Annotated[torch.Tensor, "..."]` 或统一类型别名来表达张量语义。它们不会自动执行 shape 检查；若选用 jaxtyping 等额外库，需说明依赖、检查方式与运行开销。默认不强制引入额外依赖。

## 3. 命名规范

| 对象 | 命名形式 | 示例 |
|---|---|---|
| 模块/函数/局部变量/成员 | snake_case | compute_token_log_probabilities |
| 类与类型别名 | PascalCase | TrainingConfiguration |
| 常量 | UPPER_SNAKE_CASE | DEFAULT_LEARNING_RATE |
| 私有实现 | 前缀下划线 | _validate_batch |
| 布尔值 | 明确肯定语义/用途 | is_training, has_cached_values, use_cache |

函数名使用动词或动宾结构，表达意图与主要副作用；类和数据对象使用名词。变量优先体现领域角色和数据状态，不为节省字符使用不透明缩写。

| 不推荐 | 推荐 |
|---|---|
| cfg | model_config / training_config |
| opt | optimizer |
| res | model_output / tool_result |
| bsz | batch_size |
| seq_len | sequence_length |
| dim | hidden_dimension / head_dimension（取决于实际轴） |
| idx | token_index / expert_index / sample_index |
| n_rep | num_key_value_repetitions |
| lr | learning_rate |
| ds | training_dataset |
| probs / logps | probabilities / token_log_probabilities |
| adv | advantages |
| ref | reference_model / reference_log_probabilities |
| cur | current_policy / current_log_probabilities |
| m / v（优化器状态） | first_moment / second_moment |
| x / y（跨模块或长期状态） | input_hidden_states / output_hidden_states 等实际语义 |

允许且建议保留语义明确的通用领域术语，如 logits、dtype、device、input_ids、kv_cache、RoPE、MoE、SFT、GRPO、DDP，以及约定明确的 torch.nn.functional as F。不要为了形式上的长名字牺牲行业可识别性。公式 B/T/D/H/Dh/V、Q/K/V，及局部数学推导中的 i/j/t/x 等可以使用，但必须定义含义并与工程变量对应；不得将模糊简写扩散到公开接口或跨模块状态。

同一概念在一个模块采用统一名称，区分 num_tokens（数量）、token_index（位置）、token_ids（类别 ID）、sequence_length（长度）；区分 batch_size 与 global_batch_size、query_sequence_length 与 key_sequence_length、old_policy 与 reference_policy、attention_mask 与 loss_mask/action_mask。涉及单位的量优先命名为 latency_ms、memory_bytes、tokens_per_second 等。mask 布尔极性需注释或用明确名称，如 future_token_mask。

## 4. 代码示例：类型、命名、维度与数学合一

以下为说明规范的独立示意代码，不是 MiniMind 原版实现，不声称已运行。仅计算标准多头注意力分数，不含 GQA、mask、softmax 或完整 attention。

```python
"""注意力分数教学示例：Q/K 投影并拆头后计算缩放点积。"""

import math
from typing import Annotated

import torch

AttentionHeadStates = Annotated[torch.Tensor, "shape [B,H,T,Dh], floating point"]
AttentionScores = Annotated[torch.Tensor, "shape [B,H,Tq,Tk], FP32"]


def compute_attention_scores(
    query_states: AttentionHeadStates,
    key_states: AttentionHeadStates,
) -> AttentionScores:
    """计算每个 query 与 key 的相关分数。

    Args:
        query_states: [B,H,Tq,Dh]，浮点张量。
        key_states: [B,H,Tk,Dh]，同设备、同 dtype，B/H/Dh 相同。
    Returns:
        [B,H,Tq,Tk]，FP32，梯度可回到 query/key。
    Raises:
        ValueError: rank、兼容轴、dtype/device 不满足契约。
    Complexity:
        O(B*H*Tq*Tk*Dh) 计算、O(B*H*Tq*Tk) 显式分数空间。
    """
    if query_states.ndim != 4 or key_states.ndim != 4:
        raise ValueError("expected [B,H,T,Dh] tensors")
    if (
        query_states.shape[:2] != key_states.shape[:2]
        or query_states.shape[-1] != key_states.shape[-1]
        or query_states.shape[-1] == 0
        or query_states.device != key_states.device
        or query_states.dtype != key_states.dtype
        or not query_states.is_floating_point()
    ):
        raise ValueError("incompatible query/key tensors")

    head_dimension: int = query_states.shape[-1]

    # K: [B,H,Tk,Dh] -> [B,H,Dh,Tk]；交换特征轴与序列轴，
    # 使后续矩阵乘法沿 Dh 收缩。transpose 通常改变 stride 而非数值。
    transposed_key_states: torch.Tensor = key_states.float().transpose(-2, -1)

    # [B,H,Tq,Dh] @ [B,H,Dh,Tk] -> [B,H,Tq,Tk]。
    # 教学版在 matmul 前转换至 FP32，避免先低精度计算再 cast。
    attention_scores: torch.Tensor = query_states.float() @ transposed_key_states

    # scores[b,h,i,j] = sum_d Q[b,h,i,d] * K[b,h,j,d] / sqrt(Dh)。
    # 缩放控制点积方差，降低后续 softmax 过度饱和的风险；shape 不变。
    scaled_attention_scores: AttentionScores = attention_scores / math.sqrt(head_dimension)
    return scaled_attention_scores
```

类型检查负责 Python 接口与对象使用关系，运行时检查负责实际张量契约，单元测试负责数值、梯度和行为正确性。三者互补。

## 5. 工程验收与自动化

新增/重构自主代码的评审必须检查：

- 所有函数/方法签名、成员与关键局部变量类型完整，返回类型与实际返回一致；复杂结构和动态边界已验证。
- 命名能表达实际角色、轴、阶段、单位、范围和状态；缩写符合上述例外且有说明。
- 数学中间步骤使用有意义的变量，避免晦涩长链式运算；张量契约、注释、源码导航与测试同步。
- 执行项目已经配置的静态类型检查器（如 Pyright strict 或 mypy strict）、lint 与测试。命名的语义质量仍需人工评审，不能只靠长度规则。
- 类型检查优先覆盖自主代码目录，再逐步迁移既有代码；原始第三方源码和纯注释镜像从严格改造范围排除。不能以广泛 ignore 或关闭错误来制造通过。
- 在尚未配置静态类型检查器、缺少依赖或无法运行时，明确记载未验证项；不得声称自动化强制门禁已启用。

规范发布不表示已有自主代码全部完成类型与命名重构，也不表示自动化 CI 门禁已启用。后续独立迁移应先建立真实测试基线，增加严格类型检查，并按模块解决发现的问题。交付状态、工具验收及迁移策略以 [测试与质量门禁](testing-and-quality-gates.md) 为准；设备与 dtype 相关接口遵循 [硬件兼容规范](hardware-compatibility.md)。
