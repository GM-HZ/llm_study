"""01–04章：张量、自动微分、优化器、精度。

输入为有界 CPU 合成数据，输出为可 JSON 序列化的实验结果。
顺序：布局/点积 → 标签/CE → 梯度 → 优化器 → dtype。
后续章节复用 next_token_loss、reference_cross_entropy、finite_step；
这些是教学实现，不是高性能 trainer。无需 GPU/transformers。
"""
import math
from collections.abc import Mapping, Sequence
from typing import TypeAlias

import torch
from torch import nn
from torch.nn import functional as F

# 只描述 CLI 报告中的 JSON 数据，不用于算法内部的计算类型。
ReportValue: TypeAlias = "str | int | float | bool | None | Sequence[ReportValue] | Mapping[str, ReportValue]"
LabResult: TypeAlias = dict[str, ReportValue]


def split_heads(hidden_states: torch.Tensor, num_heads: int) -> torch.Tensor:
    """[B,T,D] -> [B,H,T,Dh]，H=num_heads，Dh=D/H。

    B=批大小，T=序列长度，D=隐藏维。D 必须为 H 的正整数倍。
    返回同 dtype/device；reshape 可能复制，transpose 通常只改 stride。
    """
    if hidden_states.ndim != 3 or num_heads <= 0:
        raise ValueError("expected [B,T,D] and positive head count")
    batch_size, sequence_length, hidden_dimension = hidden_states.shape
    if hidden_dimension == 0 or hidden_dimension % num_heads:
        raise ValueError("hidden dimension must be divisible by head count")
    head_dimension: int = hidden_dimension // num_heads
    # 先拆 D：[B,T,D] -> [B,T,H,Dh]，保持 token 内的特征顺序。
    grouped_states: torch.Tensor = hidden_states.reshape(
        batch_size, sequence_length, num_heads, head_dimension
    )
    # 再交换 T/H，不能直接 reshape 到 [B,H,T,Dh]。
    return grouped_states.transpose(1, 2)


def attention_scores(query_states: torch.Tensor, key_states: torch.Tensor) -> torch.Tensor:
    """标准等头数点积：[B,H,Tq,Dh] × [B,H,Tk,Dh] -> [B,H,Tq,Tk]。

    Q/K 同设备、同浮点 dtype、兼容 B/H/Dh；本参考以 FP32 计算，
    不含 mask、softmax。时间 O(B*H*Tq*Tk*Dh)，分数空间 O(B*H*Tq*Tk)。
    """
    if (
        query_states.ndim != 4 or key_states.ndim != 4
        or query_states.shape[:2] != key_states.shape[:2]
        or query_states.shape[-1] != key_states.shape[-1]
        or query_states.shape[-1] == 0
        or query_states.device != key_states.device
        or query_states.dtype != key_states.dtype
        or not query_states.is_floating_point()
    ):
        raise ValueError("incompatible query/key tensors")
    head_dimension: int = query_states.shape[-1]
    # [B,H,Tk,Dh] -> [B,H,Dh,Tk]；matmul 收缩 Dh。
    transposed_keys: torch.Tensor = key_states.float().transpose(-2, -1)
    dot_products: torch.Tensor = query_states.float() @ transposed_keys
    # [B,H,Tq,Tk]；常见独立同尺度假设下控制点积方差。
    return dot_products / math.sqrt(head_dimension)


def reference_cross_entropy(
    logits: torch.Tensor, target_token_ids: torch.Tensor, ignore_index: int = -100
) -> torch.Tensor:
    """已对齐的 [N,V] logits 与 [N] int64 目标 -> FP32/FP64 标量。

    N=预测位置数，V=词表；同设备。按有效目标平均；全忽略/越界报错。
    用 max/exp/sum/log/gather 显式实现稳定 logsumexp，不调用库 CE。
    保留 FP64 以便有限差分，其他浮点提升为 FP32。
    """
    if (
        logits.ndim != 2 or logits.shape[-1] == 0
        or not logits.is_floating_point()
        or target_token_ids.shape != logits.shape[:1]
        or target_token_ids.dtype != torch.long
        or logits.device != target_token_ids.device
    ):
        raise ValueError("incompatible logits and targets")
    # [N] 布尔 mask：True=有监督；先过滤，避免 -100 被用作 gather 索引。
    supervised_mask: torch.Tensor = target_token_ids != ignore_index
    valid_targets: torch.Tensor = target_token_ids[supervised_mask]
    if valid_targets.numel() == 0:
        raise ValueError("no supervised next-token targets")
    if bool(((valid_targets < 0) | (valid_targets >= logits.shape[-1])).any()):
        raise ValueError("target ID outside vocabulary")
    compute_dtype: torch.dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    valid_logits: torch.Tensor = logits[supervised_mask].to(compute_dtype)
    # [N_valid,V] -> [N_valid,1]。减最大值避免 exp 溢出。
    row_maxima: torch.Tensor = valid_logits.amax(dim=-1, keepdim=True).detach()
    shifted_logits: torch.Tensor = valid_logits - row_maxima
    exponentials: torch.Tensor = shifted_logits.exp()
    partition_sums: torch.Tensor = exponentials.sum(dim=-1)
    log_normalizers: torch.Tensor = partition_sums.log()
    # gather [N_valid,1]，选每行目标类别；最后按有效 token 数平均。
    target_logits: torch.Tensor = shifted_logits.gather(
        -1, valid_targets.unsqueeze(-1)
    ).squeeze(-1)
    token_losses: torch.Tensor = log_normalizers - target_logits  # 等价 logsumexp(z)-z_y，避免大数相减
    return token_losses.mean()


def next_token_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """[B,T,V] 与未移位 labels [B,T] -> 标量 CE，T>=2。

    当前位置预测下一个 token；-100 忽略，沿有效目标平均。
    此入口使用 PyTorch CE，独立数学实现见 reference_cross_entropy。
    """
    if (
        logits.ndim != 3 or logits.shape[1] < 2
        or labels.shape != logits.shape[:2] or labels.dtype != torch.long
        or logits.device != labels.device
    ):
        raise ValueError("expected logits [B,T,V], int64 labels [B,T], T>=2")
    # [B,T,V] -> [B*(T-1),V]，B/T 合并；切片可能导致 reshape 拷贝。
    prediction_logits: torch.Tensor = logits[:, :-1, :].float().reshape(-1, logits.shape[-1])
    target_token_ids: torch.Tensor = labels[:, 1:].reshape(-1)
    if not bool((target_token_ids != -100).any()):
        raise ValueError("no supervised next-token targets")
    return F.cross_entropy(prediction_logits, target_token_ids, ignore_index=-100)


def finite_step(
    model: nn.Module, optimizer: torch.optim.Optimizer, loss: torch.Tensor
) -> float:
    """单次非累积更新：清梯度、检查有限标量、反传、检查梯度、更新。

    返回更新前 loss。小型 CPU 教学检查，不用于 GPU 热路径；
    不适用于梯度累积/AMP。梯度状态保留供实验断言。
    """
    optimizer.zero_grad(set_to_none=True)
    if loss.ndim != 0 or not bool(torch.isfinite(loss)):
        raise FloatingPointError("expected finite scalar loss")
    loss.backward()
    for parameter in model.parameters():
        gradient: torch.Tensor | None = parameter.grad
        if gradient is not None and not bool(torch.isfinite(gradient).all()):
            raise FloatingPointError("non-finite gradient")
    optimizer.step()
    return float(loss.detach())


def train_one_step() -> tuple[float, float]:
    """4×4 bigram logits 表零初始化后执行一次 SGD；返回更新前后 CE。"""
    model: nn.Embedding = nn.Embedding(4, 4)
    with torch.no_grad():
        model.weight.zero_()
    optimizer: torch.optim.SGD = torch.optim.SGD(model.parameters(), lr=0.5)
    input_ids: torch.Tensor = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    labels: torch.Tensor = torch.tensor([[0, 1, 2, -100]], dtype=torch.long)
    logits: torch.Tensor = model(input_ids)  # [1,4] -> [1,4,4]
    loss: torch.Tensor = next_token_loss(logits, labels)
    loss_before: float = finite_step(model, optimizer, loss)
    with torch.no_grad():
        loss_after: float = next_token_loss(model(input_ids), labels).item()
    return loss_before, loss_after


def lab01() -> LabResult:
    """验证布局、广播、点积、标签移位、CE 梯度与一次更新。

    报告字典仅用于 CLI JSON 展示（不同章节的字段不同）；计算接口均精确标注。
    """
    hidden_states: torch.Tensor = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
    query_states: torch.Tensor = split_heads(hidden_states, 2)
    assert query_states.shape == (1, 2, 3, 4)
    torch.testing.assert_close(query_states[0, 1, 1], hidden_states[0, 1, 4:])
    assert not query_states.is_contiguous()
    scores: torch.Tensor = attention_scores(query_states, query_states)
    assert scores.shape == (1, 2, 3, 3)
    # [2,1]+[1,3] -> [2,3]，分别广播列与行，逐元素加法。
    column: torch.Tensor = torch.tensor([[1.], [2.]])
    row: torch.Tensor = torch.tensor([[10., 20., 30.]])
    broadcast_sum: torch.Tensor = column + row
    torch.testing.assert_close(broadcast_sum, torch.tensor([[11., 21., 31.], [12., 22., 32.]]))
    small_query: torch.Tensor = torch.tensor([[[[1., 2.]]]])
    small_keys: torch.Tensor = torch.tensor([[[[3., 4.], [5., 6.]]]])
    torch.testing.assert_close(
        attention_scores(small_query, small_keys),
        torch.tensor([[[[11., 17.]]]]) / math.sqrt(2),
    )
    logits: torch.Tensor = torch.zeros(1, 4, 4, requires_grad=True)
    labels: torch.Tensor = torch.tensor([[0, 1, 2, -100]])
    loss: torch.Tensor = next_token_loss(logits, labels)
    torch.testing.assert_close(loss, torch.tensor(math.log(4)))
    loss.backward()
    assert logits.grad is not None
    torch.testing.assert_close(logits.grad[0, 0], torch.tensor([.125, -.375, .125, .125]))
    torch.testing.assert_close(logits.grad[0, 2:], torch.zeros(2, 4))
    before, after = train_one_step()
    assert abs(before - math.log(4)) < 1e-6 and after < before
    return {"input_shape": list(hidden_states.shape), "heads_shape": list(query_states.shape),
            "scores_shape": list(scores.shape), "head_stride": list(query_states.stride()),
            "broadcast_sum": broadcast_sum.tolist(), "loss_before": before,
            "loss_after": after, "supervised_targets": 2}


def lab02() -> LabResult:
    """手动链式法则与 autograd/有限差分三方对照，CPU FP64 标量。"""
    weight: torch.Tensor = torch.tensor(2., dtype=torch.float64, requires_grad=True)
    input_value: torch.Tensor = torch.tensor(3., dtype=torch.float64)
    bias: torch.Tensor = torch.tensor(1., dtype=torch.float64, requires_grad=True)
    linear_output: torch.Tensor = weight * input_value + bias
    linear_output.retain_grad()
    loss: torch.Tensor = linear_output.square()
    loss.backward()
    # dL/du=2u，du/dw=x；显式链式法则，不依赖 autograd 计算参考梯度。
    intermediate_gradient: float = 2 * linear_output.item()
    manual_weight_gradient: float = intermediate_gradient * input_value.item()
    assert weight.grad is not None and bias.grad is not None and linear_output.grad is not None
    assert weight.grad.item() == manual_weight_gradient == 42.
    assert bias.grad.item() == linear_output.grad.item() == 14.
    epsilon: float = 1e-5
    finite_difference: float = (
        ((2 + epsilon) * 3 + 1) ** 2 - ((2 - epsilon) * 3 + 1) ** 2
    ) / (2 * epsilon)
    assert abs(finite_difference - manual_weight_gradient) < 1e-7
    # 新建计算图，未清零的叶子梯度默认累加。
    (weight * input_value + bias).square().backward()
    assert weight.grad.item() == 84.
    return {"loss": loss.item(), "manual_weight_gradient": manual_weight_gradient,
            "finite_difference": finite_difference, "accumulated_gradient": weight.grad.item()}


def adamw_reference_update(
    parameter: torch.Tensor, gradient: torch.Tensor,
    first_moment: torch.Tensor, second_moment: torch.Tensor,
    step: int, learning_rate: float, beta_one: float = .9, beta_two: float = .999,
    epsilon: float = 1e-8, weight_decay: float = .1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """AdamW 非原地数学参考；所有张量同形、同浮点 dtype/device。

    step 从1起；返回 (更新参数, m_t, v_t)。不建立 optimizer 框架。
    对照普通非 AMSGrad AdamW，假定已给定梯度，不追踪优化器梯度。
    """
    if step < 1 or not 0 <= beta_one < 1 or not 0 <= beta_two < 1 or epsilon <= 0:
        raise ValueError("invalid AdamW configuration")
    # 每个元素独立维护一阶、二阶矩，shape 与 parameter 一致。
    updated_first_moment: torch.Tensor = beta_one * first_moment + (1 - beta_one) * gradient
    updated_second_moment: torch.Tensor = beta_two * second_moment + (1 - beta_two) * gradient.square()
    corrected_first_moment: torch.Tensor = updated_first_moment / (1 - beta_one ** step)
    corrected_second_moment: torch.Tensor = updated_second_moment / (1 - beta_two ** step)
    # 解耦衰减不进入 moment；再应用自适应梯度更新。
    decayed_parameter: torch.Tensor = parameter * (1 - learning_rate * weight_decay)
    adaptive_update: torch.Tensor = corrected_first_moment / (corrected_second_moment.sqrt() + epsilon)
    updated_parameter: torch.Tensor = decayed_parameter - learning_rate * adaptive_update
    return updated_parameter, updated_first_moment, updated_second_moment


def lab03() -> LabResult:
    """显式 AdamW 对照 torch.optim.AdamW 连续3步及 SGD/余弦调度。"""
    sgd_parameter: nn.Parameter = nn.Parameter(torch.tensor(2.))
    sgd_optimizer: torch.optim.SGD = torch.optim.SGD([sgd_parameter], lr=.1)
    finite_step(nn.ParameterList([sgd_parameter]), sgd_optimizer, (sgd_parameter - 1).square())
    torch.testing.assert_close(sgd_parameter, torch.tensor(1.8))
    reference_parameter: torch.Tensor = torch.tensor([2., -1.], dtype=torch.float64)
    actual_parameter: nn.Parameter = nn.Parameter(reference_parameter.clone())
    first_moment: torch.Tensor = torch.zeros_like(reference_parameter)
    second_moment: torch.Tensor = torch.zeros_like(reference_parameter)
    optimizer: torch.optim.AdamW = torch.optim.AdamW([actual_parameter], lr=.1, weight_decay=.1)
    parameter_history: list[list[float]] = []
    for step, gradient_values in enumerate(([2., -1.], [1., 3.], [-2., .5]), 1):
        gradient: torch.Tensor = torch.tensor(gradient_values, dtype=torch.float64)
        reference_parameter, first_moment, second_moment = adamw_reference_update(
            reference_parameter, gradient, first_moment, second_moment, step, .1
        )
        actual_parameter.grad = gradient.clone()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.testing.assert_close(reference_parameter, actual_parameter, atol=1e-12, rtol=1e-10)
        parameter_history.append(reference_parameter.tolist())
    assert abs(parameter_history[0][0] - 1.88) < 1e-7
    schedule: list[float] = [.1 + .45 * (1 + math.cos(math.pi * step / 4)) for step in range(5)]
    assert abs(schedule[0] - 1.) < 1e-7 and abs(schedule[-1] - .1) < 1e-7
    return {"sgd": sgd_parameter.item(), "adamw_history": parameter_history,
            "first_moment": first_moment.tolist(), "second_moment": second_moment.tolist(),
            "learning_rate_factors": schedule}


def lab04() -> LabResult:
    """用 CPU dtype 范围与缩放梯度验证精度概念，不测 GPU AMP 性能。"""
    large_value: torch.Tensor = torch.tensor([1e5], dtype=torch.float32)
    half_value: torch.Tensor = large_value.to(torch.float16)
    bfloat_value: torch.Tensor = large_value.to(torch.bfloat16)
    assert bool(torch.isinf(half_value).all()) and bool(torch.isfinite(bfloat_value).all())
    # 用 FP32 数学演示 loss scaling，实际 GradScaler 的溢出策略另在 GPU 验证。
    parameter: torch.Tensor = torch.tensor(2., requires_grad=True)
    loss_scale: float = 128.
    scaled_loss: torch.Tensor = (parameter - 1).square() * loss_scale
    scaled_loss.backward()
    assert parameter.grad is not None
    unscaled_gradient: torch.Tensor = parameter.grad / loss_scale
    torch.testing.assert_close(unscaled_gradient, torch.tensor(2.))
    parameter_count: int = 64_000_000
    static_bytes: int = parameter_count * 4 * 4  # 参数/梯度/m/v 均 FP32 的估算
    dtype_info: dict[str, dict[str, int | float]] = {
        str(dtype): {"bytes": torch.empty(1, dtype=dtype).element_size(),
                     "max": torch.finfo(dtype).max}
        for dtype in (torch.float32, torch.float16, torch.bfloat16)
    }
    return {"dtype_info": dtype_info, "unscaled_gradient": unscaled_gradient.item(),
            "estimated_fp32_adamw_static_bytes": static_bytes}
