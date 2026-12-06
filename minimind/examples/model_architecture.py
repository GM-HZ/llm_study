"""07–11章：Embedding/RoPE、GQA、RMSNorm/SwiGLU、TinyLM 与 MoE。

顺序：位置旋转 → 显式 attention → decoder block → tied LM head；
MoE 单独演示路由。使用 PyTorch 通用算子，课程默认 CPU。
TinyLM 是独立教学模型，不是 MiniMind 权重兼容实现。真实模型见
study/model/model_minimind.py 与 examples/minimind_smoke.py。
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from examples.fundamentals import LabResult, attention_scores


def rope(
    head_states: torch.Tensor, positions: torch.Tensor, rope_base: float = 10000.
) -> torch.Tensor:
    """半维配对 RoPE，[B,H,T,Dh] + [T] 位置 -> 同形。

    Dh 为正偶数，T 与 positions 长度一致。浮点特征、角度 FP32，
    返回原 dtype/device；梯度回到输入。无 YaRN；base=10000 仅为教学。
    """
    if head_states.ndim != 4 or positions.ndim != 1 or not head_states.is_floating_point():
        raise ValueError("expected floating [B,H,T,Dh] and [T] positions")
    head_dimension: int = head_states.shape[-1]
    if head_dimension <= 0 or head_dimension % 2 or len(positions) != head_states.shape[-2] or rope_base <= 0:
        raise ValueError("invalid RoPE dimensions/base")
    # [Dh/2]：逆频率 1/base^(2i/Dh)，每对特征共享一个频率。
    frequency_indices: torch.Tensor = torch.arange(
        0, head_dimension, 2, device=head_states.device, dtype=torch.float32
    )
    inverse_frequencies: torch.Tensor = rope_base ** (-frequency_indices / head_dimension)
    # [T] outer [Dh/2] -> [T,Dh/2]，每个位置乘各自角速度。
    rotation_angles: torch.Tensor = torch.outer(
        positions.to(device=head_states.device, dtype=torch.float32), inverse_frequencies
    )
    # 两半使用同角度，[T,Dh] 广播 B/H；[-后半,前半] 是90°旋转。
    paired_angles: torch.Tensor = torch.cat((rotation_angles, rotation_angles), dim=-1)
    first_half, second_half = head_states.float().chunk(2, dim=-1)
    rotated_half: torch.Tensor = torch.cat((-second_half, first_half), dim=-1)
    rotated_states: torch.Tensor = head_states.float() * paired_angles.cos()
    rotated_states = rotated_states + rotated_half * paired_angles.sin()
    return rotated_states.to(head_states.dtype)


def lab07() -> LabResult:
    """Embedding 查表与重复 ID 梯度；RoPE 手算和相对位置恒等式。"""
    embedding: nn.Embedding = nn.Embedding(8, 4)
    input_ids: torch.Tensor = torch.tensor([[2, 2, 3]], dtype=torch.long)
    embedded_states: torch.Tensor = embedding(input_ids)
    assert embedded_states.shape == (1, 3, 4)
    embedded_states.sum().backward()
    assert embedding.weight.grad is not None
    torch.testing.assert_close(embedding.weight.grad[2], torch.full((4,), 2.))
    # 单 head 二维向量 [1,1,1,2]；位置1、频率1 -> 旋转1弧度。
    reference_vector: torch.Tensor = torch.tensor([[[[1., 2.]]]])
    rotated_vector: torch.Tensor = rope(reference_vector, torch.tensor([1]))
    expected_vector: torch.Tensor = torch.tensor([[[[
        math.cos(1.) - 2 * math.sin(1.), math.sin(1.) + 2 * math.cos(1.)
    ]]]])
    torch.testing.assert_close(rotated_vector, expected_vector)
    # R(p)^T R(q)=R(q-p)，点积只依赖相对角度；对同一组 Q/K 验证。
    key_vector: torch.Tensor = torch.tensor([[[[3., 4.]]]])
    rotated_query: torch.Tensor = rope(reference_vector, torch.tensor([2]))
    rotated_key: torch.Tensor = rope(key_vector, torch.tensor([5]))
    relative_key: torch.Tensor = rope(key_vector, torch.tensor([3]))
    relative_score: torch.Tensor = (rotated_query * rotated_key).sum()
    torch.testing.assert_close(relative_score, (reference_vector * relative_key).sum())
    query_states: torch.Tensor = embedded_states.detach().unsqueeze(1)
    rotated_states: torch.Tensor = rope(query_states, torch.arange(3))
    torch.testing.assert_close(query_states.norm(dim=-1), rotated_states.norm(dim=-1))
    torch.testing.assert_close(query_states[:, :, 0], rotated_states[:, :, 0])
    return {"embedding_shape": list(embedded_states.shape), "rotated_vector": rotated_vector.tolist(),
            "relative_dot_product": relative_score.item(), "rope_shape": list(rotated_states.shape)}


def gqa(
    query_states: torch.Tensor, key_states: torch.Tensor, value_states: torch.Tensor,
    past_sequence_length: int = 0,
) -> torch.Tensor:
    """连续无 padding 的显式 GQA 因果 attention。

    Q=[B,Hq,T,Dh]，K/V=[B,Hkv,Tk,Dh]，Tk=past_sequence_length+T，Hq 是 Hkv 的整数倍。
    所有输入同浮点 dtype/device；返回 [B,Hq,T,Dh] 原 dtype。
    FP32 分数，mask True=未来不可见；O(B*Hq*T*Tk*Dh) 计算。
    past_sequence_length 为已缓存长度，此函数只消费已有 K/V，不维护缓存状态。
    """
    if any(states.ndim != 4 for states in (query_states, key_states, value_states)):
        raise ValueError("GQA expects rank-4 tensors")
    batch_size, num_query_heads, query_length, head_dimension = query_states.shape
    num_key_value_heads: int = key_states.shape[1]
    key_length: int = key_states.shape[2]
    if (
        min(batch_size, num_query_heads, query_length, head_dimension, num_key_value_heads) <= 0
        or past_sequence_length < 0 or key_length != past_sequence_length + query_length
        or key_states.shape != value_states.shape
        or key_states.shape[0] != batch_size or key_states.shape[-1] != head_dimension
        or num_query_heads % num_key_value_heads
        or not query_states.is_floating_point()
        or any(states.device != query_states.device or states.dtype != query_states.dtype
               for states in (key_states, value_states))
    ):
        raise ValueError("incompatible GQA dimensions, cache, dtype or device")
    repetition_count: int = num_query_heads // num_key_value_heads
    # [B,Hkv,Tk,Dh] -> [B,Hq,Tk,Dh]；同一 KV head 供连续一组 Q head。
    # 教学 repeat_interleave 会物化数据；实际持久 cache 仍存 Hkv。
    repeated_keys: torch.Tensor = key_states.repeat_interleave(repetition_count, dim=1)
    repeated_values: torch.Tensor = value_states.repeat_interleave(repetition_count, dim=1)
    scaled_scores: torch.Tensor = attention_scores(query_states, repeated_keys)
    # 绝对 query 位置 [T,1] 与 key 位置 [1,Tk] 比较，广播成 [T,Tk]。
    query_positions: torch.Tensor = past_sequence_length + torch.arange(query_length, device=query_states.device)
    key_positions: torch.Tensor = torch.arange(key_length, device=query_states.device)
    future_token_mask: torch.Tensor = key_positions[None, :] > query_positions[:, None]
    masked_scores: torch.Tensor = scaled_scores.masked_fill(future_token_mask, float("-inf"))
    # 每行至少自身可见；softmax 沿 key 轴，权重 [B,Hq,T,Tk]。
    attention_weights: torch.Tensor = masked_scores.softmax(dim=-1)
    # [B,Hq,T,Tk] @ [B,Hq,Tk,Dh] -> [B,Hq,T,Dh]，收缩 Tk。
    attention_output: torch.Tensor = attention_weights @ repeated_values.float()
    return attention_output.to(query_states.dtype)


def lab08() -> LabResult:
    """手算因果输出、GQA 分组、SDPA 参考对照、decode 与梯度检查。"""
    # B=1,Hq=2,Hkv=1,T=2,Dh=2。Q/K 全零使可见位置等权。
    query_states: torch.Tensor = torch.zeros(1, 2, 2, 2, requires_grad=True)
    key_states: torch.Tensor = torch.zeros(1, 1, 2, 2, requires_grad=True)
    value_states: torch.Tensor = torch.tensor([[[[2., 4.], [6., 8.]]]], requires_grad=True)
    output: torch.Tensor = gqa(query_states, key_states, value_states)
    expected_head: torch.Tensor = torch.tensor([[2., 4.], [4., 6.]])
    torch.testing.assert_close(output, expected_head[None, None].expand(1, 2, 2, 2))
    output.sum().backward()
    assert value_states.grad is not None
    # 两个 Q head 各给 V0 1+1/2、V1 1/2，合计每特征3和1。
    torch.testing.assert_close(value_states.grad, torch.tensor([[[[3., 3.], [1., 1.]]]]))
    random_queries: torch.Tensor = torch.randn(1, 4, 4, 4)
    random_keys: torch.Tensor = torch.randn(1, 2, 4, 4)
    random_values: torch.Tensor = torch.randn_like(random_keys)
    full_output: torch.Tensor = gqa(random_queries, random_keys, random_values)
    library_output: torch.Tensor = F.scaled_dot_product_attention(
        random_queries, random_keys.repeat_interleave(2, dim=1),
        random_values.repeat_interleave(2, dim=1), is_causal=True,
    )
    torch.testing.assert_close(full_output, library_output, atol=1e-6, rtol=1e-5)
    decode_output: torch.Tensor = gqa(random_queries[:, :, -1:, :], random_keys, random_values, past_sequence_length=3)
    torch.testing.assert_close(decode_output, full_output[:, :, -1:, :])
    changed_values: torch.Tensor = random_values.clone()
    changed_values[:, :, -1, :] += 10
    torch.testing.assert_close(gqa(random_queries, random_keys, changed_values)[:, :, :-1],
                               full_output[:, :, :-1])
    return {"hand_computed_output": output.detach().tolist(), "value_gradient": value_states.grad.tolist(),
            "full_shape": list(full_output.shape), "decode_shape": list(decode_output.shape)}


class RMSNorm(nn.Module):
    """教学 RMSNorm：最后一轴归一化，不减均值。"""

    def __init__(self, hidden_dimension: int, epsilon: float = 1e-6) -> None:
        super().__init__()
        self.weight: nn.Parameter = nn.Parameter(torch.ones(hidden_dimension))
        self.epsilon: float = epsilon

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """[...,D] -> 同形；FP32 均方根，epsilon 防除零，梯度回到 weight/input。"""
        float_states: torch.Tensor = hidden_states.float()
        # [...,D] -> [...,1]，只沿特征轴归约，保留轴便于广播。
        mean_square: torch.Tensor = float_states.square().mean(dim=-1, keepdim=True)
        inverse_rms: torch.Tensor = torch.rsqrt(mean_square + self.epsilon)
        normalized_states: torch.Tensor = float_states * inverse_rms
        weighted_states: torch.Tensor = normalized_states * self.weight
        return weighted_states.to(hidden_states.dtype)


class SwiGLU(nn.Module):
    """三张无偏置矩阵：gate/up [I,D]、down [D,I]；逐 token 计算。"""

    def __init__(self, hidden_dimension: int, intermediate_dimension: int) -> None:
        super().__init__()
        self.gate_projection: nn.Linear = nn.Linear(hidden_dimension, intermediate_dimension, bias=False)
        self.up_projection: nn.Linear = nn.Linear(hidden_dimension, intermediate_dimension, bias=False)
        self.down_projection: nn.Linear = nn.Linear(intermediate_dimension, hidden_dimension, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """[...,D] -> [...,I] -> [...,D]；两支同形，梯度经过三张矩阵。"""
        gate_states: torch.Tensor = self.gate_projection(hidden_states)
        # SiLU(z)=z*sigmoid(z)，不是 ReLU；形状 [...,I] 不变。
        activated_gate_states: torch.Tensor = gate_states * gate_states.sigmoid()
        up_projected_states: torch.Tensor = self.up_projection(hidden_states)
        # [...,I] 逐元素门控，不是矩阵乘法；降维保证残差可相加。
        gated_states: torch.Tensor = activated_gate_states * up_projected_states
        return self.down_projection(gated_states)


def lab09() -> LabResult:
    """手算 RMSNorm 与确定性 SwiGLU 数值、PyTorch SiLU 对照及梯度。"""
    hidden_states: torch.Tensor = torch.tensor([[3., 4.]], requires_grad=True)
    normalization: RMSNorm = RMSNorm(2, epsilon=0)
    normalized_states: torch.Tensor = normalization(hidden_states)
    torch.testing.assert_close(normalized_states, hidden_states / math.sqrt(12.5))
    feed_forward: SwiGLU = SwiGLU(2, 2)
    with torch.no_grad():
        for projection in (feed_forward.gate_projection, feed_forward.up_projection, feed_forward.down_projection):
            projection.weight.copy_(torch.eye(2))
    # 三张恒等矩阵，输入 [1,2]；输出 [sigmoid(1),4*sigmoid(2)]。
    simple_input: torch.Tensor = torch.tensor([[1., 2.]])
    simple_output: torch.Tensor = feed_forward(simple_input)
    torch.testing.assert_close(simple_output, F.silu(simple_input) * simple_input)
    torch.testing.assert_close(simple_output, torch.tensor([[.7310586, 3.523188]]))
    output: torch.Tensor = feed_forward(normalized_states)
    output.square().mean().backward()
    assert all(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
               for parameter in feed_forward.parameters())
    return {"normalized": normalized_states.detach().tolist(), "swiglu_hand_case": simple_output.tolist(),
            "ffn_output_shape": list(output.shape)}


class TinyBlock(nn.Module):
    """独立 decoder：RMSNorm -> RoPE/GQA -> residual -> RMSNorm -> SwiGLU -> residual。

    Hq=4,Hkv=2,Dh=D/4；D 为8的正整数倍。省略上游 Q/K norm、dropout、
    YaRN、持久 cache 和 MoE，以突出模型结构。
    """

    def __init__(self, hidden_dimension: int = 32) -> None:
        super().__init__()
        if hidden_dimension <= 0 or hidden_dimension % 8:
            raise ValueError("hidden_dimension must be a positive multiple of 8")
        self.head_dimension: int = hidden_dimension // 4
        self.attention_normalization: RMSNorm = RMSNorm(hidden_dimension)
        self.feed_forward_normalization: RMSNorm = RMSNorm(hidden_dimension)
        self.query_projection: nn.Linear = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.key_projection: nn.Linear = nn.Linear(hidden_dimension, hidden_dimension // 2, bias=False)
        self.value_projection: nn.Linear = nn.Linear(hidden_dimension, hidden_dimension // 2, bias=False)
        self.output_projection: nn.Linear = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.feed_forward: SwiGLU = SwiGLU(hidden_dimension, hidden_dimension * 2)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """[B,T,D] -> [B,T,D]；保留两条恒等梯度路径。"""
        batch_size, sequence_length, hidden_dimension = hidden_states.shape
        normalized_states: torch.Tensor = self.attention_normalization(hidden_states)
        # 各 projection [B,T,H*Dh]；拆最后轴再交换 T/H。
        projected_queries: torch.Tensor = self.query_projection(normalized_states)
        projected_keys: torch.Tensor = self.key_projection(normalized_states)
        projected_values: torch.Tensor = self.value_projection(normalized_states)
        queries: torch.Tensor = projected_queries.reshape(
            batch_size, sequence_length, 4, self.head_dimension
        ).transpose(1, 2)
        keys: torch.Tensor = projected_keys.reshape(
            batch_size, sequence_length, 2, self.head_dimension
        ).transpose(1, 2)
        values: torch.Tensor = projected_values.reshape(
            batch_size, sequence_length, 2, self.head_dimension
        ).transpose(1, 2)
        positions: torch.Tensor = torch.arange(sequence_length, device=hidden_states.device)
        rotated_queries: torch.Tensor = rope(queries, positions)
        rotated_keys: torch.Tensor = rope(keys, positions)
        attention_output: torch.Tensor = gqa(rotated_queries, rotated_keys, values)
        # [B,Hq,T,Dh] -> [B,T,Hq,Dh] -> [B,T,D]，按 token 合头。
        merged_heads: torch.Tensor = attention_output.transpose(1, 2).reshape(
            batch_size, sequence_length, hidden_dimension
        )
        attention_residual: torch.Tensor = hidden_states + self.output_projection(merged_heads)
        normalized_residual: torch.Tensor = self.feed_forward_normalization(attention_residual)
        feed_forward_output: torch.Tensor = self.feed_forward(normalized_residual)
        return attention_residual + feed_forward_output


class TinyLM(nn.Module):
    """小型因果 LM；固定教学模型，支持随机初始化和 tied embedding/head。

    默认 V=16,D=32,L=2；不依赖 Transformers。模型输出 logits，不算 CE。
    """

    def __init__(self, vocabulary_size: int = 16, hidden_dimension: int = 32, num_layers: int = 2) -> None:
        """创建词表、decoder 层与最终归一化；参数默认与旧课程一致。"""
        super().__init__()
        if vocabulary_size <= 0 or num_layers <= 0:
            raise ValueError("positive vocabulary and layer count required")
        self.embed: nn.Embedding = nn.Embedding(vocabulary_size, hidden_dimension)
        self.layers: nn.ModuleList = nn.ModuleList([TinyBlock(hidden_dimension) for _ in range(num_layers)])
        self.final_normalization: RMSNorm = RMSNorm(hidden_dimension)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """[B,T] int64 -> [B,T,V] logits；同设备，ID 范围 [0,V)。"""
        hidden_states: torch.Tensor = self.embed(input_ids)
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(hidden_states)
        normalized_states: torch.Tensor = self.final_normalization(hidden_states)
        # tied [V,D]，F.linear 用 W^T；不创建第二份词表权重。
        return F.linear(normalized_states, self.embed.weight)


def lab10() -> LabResult:
    """真实 TinyLM forward、因果性与手算参数量。"""
    model: TinyLM = TinyLM()
    input_ids: torch.Tensor = torch.tensor([[1, 3, 4, 2]])
    changed_ids: torch.Tensor = input_ids.clone()
    changed_ids[0, -1] = 8
    logits: torch.Tensor = model(input_ids)
    changed_logits: torch.Tensor = model(changed_ids)
    assert logits.shape == (1, 4, 16)
    torch.testing.assert_close(logits[:, :-1], changed_logits[:, :-1])
    # 每层 Q/K/V/O=3D²，SwiGLU=6D²，2个 RMS=2D；
    # embedding/head 共享 V*D，另加 final RMS 的 D。
    expected_parameters: int = 16 * 32 + 2 * (9 * 32**2 + 2 * 32) + 32
    parameter_count: int = sum(parameter.numel() for parameter in model.parameters())
    assert parameter_count == expected_parameters
    return {"parameters": parameter_count, "logits_shape": list(logits.shape),
            "first_token_logits": logits[0, 0].detach().tolist()}


def sparse_moe(
    hidden_states: torch.Tensor, gate: nn.Linear, experts: nn.ModuleList, experts_per_token: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k MoE 参考，x [N,D]、gate [N,E]、各 expert [Ni,D] -> [Ni,D]。

    N=B*T，E=专家数，K=experts_per_token>=2。返回 [N,D] 和标量均衡 loss。
    topk 索引离散，选中概率可微；不实现上游 top1 直通或专家并行。
    """
    num_experts: int = len(experts)
    if not 2 <= experts_per_token <= num_experts or gate.out_features != num_experts or hidden_states.ndim != 2:
        raise ValueError("expected [N,D], E router outputs and 2<=K<=E")
    if hidden_states.shape[0] == 0:
        raise ValueError("empty token batch")
    router_logits: torch.Tensor = gate(hidden_states)
    routing_probabilities: torch.Tensor = router_logits.softmax(dim=-1)  # [N,E]
    selected_weights, selected_indices = routing_probabilities.topk(experts_per_token, dim=-1)  # [N,K]
    normalized_weights: torch.Tensor = selected_weights / selected_weights.sum(-1, keepdim=True)
    combined_states: torch.Tensor = torch.zeros_like(hidden_states)
    for expert_index, expert in enumerate(experts):
        token_indices, slot_indices = torch.where(selected_indices == expert_index)
        if token_indices.numel():
            # [Ni,D] × [Ni,1]，按原 token 索引累加，重建 [N,D]。
            expert_states: torch.Tensor = expert(hidden_states[token_indices])
            expert_weights: torch.Tensor = normalized_weights[token_indices, slot_indices].unsqueeze(-1)
            weighted_states: torch.Tensor = expert_states * expert_weights
            combined_states = combined_states.index_add(0, token_indices, weighted_states)
    # [N,K,E] -> [E]；以所有选中槽位平均，和为1。
    expert_load: torch.Tensor = F.one_hot(selected_indices, num_experts).float().mean((0, 1))
    mean_routing_probabilities: torch.Tensor = routing_probabilities.mean(dim=0)
    auxiliary_loss: torch.Tensor = num_experts * (expert_load * mean_routing_probabilities).sum()
    return combined_states, auxiliary_loss


def lab11() -> LabResult:
    """确定性专家输出/路由、aux loss 手算和 router 梯度。"""
    hidden_states: torch.Tensor = torch.tensor([[1., 0.]])
    gate: nn.Linear = nn.Linear(2, 3, bias=False)
    experts: nn.ModuleList = nn.ModuleList([nn.Linear(2, 2, bias=False) for _ in range(3)])
    with torch.no_grad():
        gate.weight.copy_(torch.tensor([[math.log(.6), 0.], [math.log(.3), 0.], [math.log(.1), 0.]]))
        for expert_index, expert in enumerate(experts):
            expert.weight.copy_(torch.eye(2) * (expert_index + 1))
    combined_states, auxiliary_loss = sparse_moe(hidden_states, gate, experts)
    # 选专家0/1，归一权重2/3、1/3；输出 [4/3,0]。
    torch.testing.assert_close(combined_states, torch.tensor([[4 / 3, 0.]]))
    # E*(.5*.6+.5*.3)=1.35；不同实现的 slot reduction 可有差异。
    torch.testing.assert_close(auxiliary_loss, torch.tensor(1.35))
    (combined_states.square().mean() + .01 * auxiliary_loss).backward()
    assert gate.weight.grad is not None and bool(torch.isfinite(gate.weight.grad).all())
    assert bool(gate.weight.grad.abs().sum() > 0)
    return {"output": combined_states.detach().tolist(), "auxiliary_loss": auxiliary_loss.item(),
            "router_gradient": gate.weight.grad.tolist()}
