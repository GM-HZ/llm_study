"""17–23章：SFT/LoRA/DPO、PPO/GRPO/CISPO、工具交互、蒸馏。

输入为 CPU 小张量、合成 token 与受控 add 环境；输出是局部数学和
真实小策略参数更新的结果。按 SFT mask -> LoRA -> DPO -> RL ->
工具/动作 mask -> KL 顺序阅读。不使用外部工具、模型或奖励服务。
与 MiniMind 的真实 trainer 区分：这里的 RL 和工具动作空间为教学简化。
"""
import copy
import json
import math
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

from examples.fundamentals import LabResult, finite_step, next_token_loss
from examples.model_architecture import TinyLM


def lab17() -> LabResult:
    """SFT 目标位置对照：prompt 只作上下文，assistant/EOS 有直接 CE 梯度。"""
    # 这是合成的角色边界，非固定 MiniMind tokenizer 实际 ID。
    input_ids: torch.Tensor = torch.tensor([[1, 4, 5, 6, 7, 2, 0]])
    labels: torch.Tensor = input_ids.clone()
    labels[:, :3] = -100  # BOS/prompt/角色边界
    labels[:, -1] = -100  # padding
    logits: torch.Tensor = torch.zeros(1, 7, 16, requires_grad=True)
    loss: torch.Tensor = next_token_loss(logits, labels)
    loss.backward()
    assert logits.grad is not None
    # 目标位置3/4/5对应预测位置2/3/4，其他位置直接 CE 梯度为0。
    torch.testing.assert_close(logits.grad[0, :2], torch.zeros(2, 16))
    torch.testing.assert_close(logits.grad[0, 5:], torch.zeros(2, 16))
    supervised_positions: list[int] = (labels[0, 1:] != -100).nonzero().flatten().tolist()
    assert supervised_positions == [2, 3, 4]
    torch.testing.assert_close(loss, torch.tensor(math.log(16)))
    # 真正的小模型执行一次 SFT 更新，验证不是只操作孤立 logits。
    model: TinyLM = TinyLM(num_layers=1)
    optimizer: torch.optim.AdamW = torch.optim.AdamW(model.parameters(), lr=.001)
    original_weight: torch.Tensor = model.embed.weight.detach().clone()
    model_loss: torch.Tensor = next_token_loss(model(input_ids), labels)
    finite_step(model, optimizer, model_loss)
    assert not torch.equal(original_weight, model.embed.weight)
    return {"input_ids": input_ids.tolist(), "labels": labels.tolist(),
            "supervised_prediction_positions": supervised_positions,
            "uniform_ce": loss.item(), "model_sft_loss": model_loss.item()}


def lab18() -> LabResult:
    """LoRA：低秩手算、冻结 base、首次梯度和合并前后等价。"""
    # 手算 rank=1；B[2,1] @ A[1,2] -> [2,2]，不构造完整可训练增量。
    down_matrix: torch.Tensor = torch.tensor([[1., 2.]])
    up_matrix: torch.Tensor = torch.tensor([[3.], [4.]])
    delta_weight: torch.Tensor = up_matrix @ down_matrix
    torch.testing.assert_close(delta_weight, torch.tensor([[3., 6.], [4., 8.]]))
    base: nn.Linear = nn.Linear(4, 3, bias=False).requires_grad_(False)
    low_rank_down: nn.Linear = nn.Linear(4, 2, bias=False)
    low_rank_up: nn.Linear = nn.Linear(2, 3, bias=False)
    nn.init.zeros_(low_rank_up.weight)
    inputs: torch.Tensor = torch.randn(5, 4)
    scaling: float = 2.
    base_output: torch.Tensor = base(inputs)  # [5,4] -> [5,3]
    low_rank_states: torch.Tensor = low_rank_down(inputs)  # [5,4] -> [5,2]
    adapter_output: torch.Tensor = low_rank_up(low_rank_states) * scaling  # [5,3]
    torch.testing.assert_close(base_output + adapter_output, base_output)
    optimizer: torch.optim.AdamW = torch.optim.AdamW(
        [*low_rank_down.parameters(), *low_rank_up.parameters()], lr=.01
    )
    loss: torch.Tensor = (base_output + adapter_output).square().mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    assert base.weight.grad is None and low_rank_down.weight.grad is not None
    assert low_rank_up.weight.grad is not None
    torch.testing.assert_close(low_rank_down.weight.grad, torch.zeros_like(low_rank_down.weight))
    assert bool(low_rank_up.weight.grad.abs().sum() > 0)
    optimizer.step()
    # W[O,I] + scaling*(B[O,r] @ A[r,I])，收缩低秩轴 r。
    merged_weight: torch.Tensor = base.weight + scaling * (low_rank_up.weight @ low_rank_down.weight)
    merged_output: torch.Tensor = F.linear(inputs, merged_weight)
    split_output: torch.Tensor = base(inputs) + scaling * low_rank_up(low_rank_down(inputs))
    torch.testing.assert_close(merged_output, split_output, rtol=1e-5, atol=1e-6)
    return {"hand_delta_weight": delta_weight.tolist(), "base_parameters": base.weight.numel(),
            "adapter_parameters": low_rank_down.weight.numel() + low_rank_up.weight.numel(),
            "merged_max_error": (merged_output - split_output).abs().max().item()}


def selected_token_log_probabilities(
    logits: torch.Tensor, target_token_ids: torch.Tensor
) -> torch.Tensor:
    """[N,T,V] logits 与合法 int64 目标 [N,T] -> [N,T] log-prob。

    输入已对齐；不能传 -100 给 gather。沿词表 V 归一化，再选择目标。
    """
    if (
        logits.ndim != 3 or target_token_ids.shape != logits.shape[:2]
        or target_token_ids.dtype != torch.long or logits.device != target_token_ids.device
    ):
        raise ValueError("expected aligned [N,T,V] and [N,T] tensors")
    log_probabilities: torch.Tensor = logits.log_softmax(dim=-1)
    # [N,T] -> [N,T,1]，沿 V gather 后去掉单维。
    return log_probabilities.gather(-1, target_token_ids.unsqueeze(-1)).squeeze(-1)


def dpo(
    policy_log_probabilities: torch.Tensor, reference_log_probabilities: torch.Tensor,
    mask: torch.Tensor, beta: float = .1,
) -> torch.Tensor:
    """DPO 标量，输入 [2B,T]；前 B chosen，后 B rejected，mask=1 计入。

    reference 冻结；序列 log-prob 沿 T 求和，按偏好对平均。
    """
    if (
        policy_log_probabilities.ndim != 2 or policy_log_probabilities.shape[0] == 0
        or policy_log_probabilities.shape[0] % 2
        or reference_log_probabilities.shape != policy_log_probabilities.shape
        or mask.shape != policy_log_probabilities.shape or beta <= 0
        or bool((mask.sum(-1) <= 0).any())
    ):
        raise ValueError("invalid preference-pair shapes/mask/beta")
    policy_sequence_log_probabilities: torch.Tensor = (policy_log_probabilities * mask).sum(-1)
    reference_sequence_log_probabilities: torch.Tensor = (reference_log_probabilities.detach() * mask).sum(-1)
    chosen_policy, rejected_policy = policy_sequence_log_probabilities.chunk(2)
    chosen_reference, rejected_reference = reference_sequence_log_probabilities.chunk(2)
    preference_margin: torch.Tensor = (chosen_policy - rejected_policy) - (chosen_reference - rejected_reference)
    pair_losses: torch.Tensor = -F.logsigmoid(beta * preference_margin)
    return pair_losses.mean()


def lab19() -> LabResult:
    """DPO ln2、梯度符号、词表 gather 和小模型参数更新。"""
    policy_log_probabilities: torch.Tensor = torch.full((2, 2), -1., requires_grad=True)
    reference_log_probabilities: torch.Tensor = policy_log_probabilities.detach().clone().requires_grad_()
    mask: torch.Tensor = torch.ones_like(policy_log_probabilities)
    initial_loss: torch.Tensor = dpo(policy_log_probabilities, reference_log_probabilities, mask)
    initial_loss.backward()
    torch.testing.assert_close(initial_loss, torch.tensor(math.log(2)))
    assert policy_log_probabilities.grad is not None and reference_log_probabilities.grad is None
    assert bool((policy_log_probabilities.grad[0] < 0).all()) and bool((policy_log_probabilities.grad[1] > 0).all())
    # 相同 prompt=1，两种候选 [3,2] / [4,2]；[2,2,V] 对齐下一 token。
    model: TinyLM = TinyLM(hidden_dimension=8, num_layers=1)
    reference_model: TinyLM = copy.deepcopy(model).eval().requires_grad_(False)
    input_ids: torch.Tensor = torch.tensor([[1, 3, 2], [1, 4, 2]])
    target_ids: torch.Tensor = input_ids[:, 1:]
    with torch.no_grad():
        reference_token_log_probabilities: torch.Tensor = selected_token_log_probabilities(
            reference_model(input_ids)[:, :-1], target_ids
        )
    current_token_log_probabilities: torch.Tensor = selected_token_log_probabilities(model(input_ids)[:, :-1], target_ids)
    preference_mask: torch.Tensor = torch.ones_like(current_token_log_probabilities)
    model_loss: torch.Tensor = dpo(current_token_log_probabilities, reference_token_log_probabilities, preference_mask)
    optimizer: torch.optim.SGD = torch.optim.SGD(model.parameters(), lr=.001)
    finite_step(model, optimizer, model_loss)
    with torch.no_grad():
        updated_token_log_probabilities: torch.Tensor = selected_token_log_probabilities(model(input_ids)[:, :-1], target_ids)
        updated_loss: torch.Tensor = dpo(updated_token_log_probabilities, reference_token_log_probabilities, preference_mask)
    assert updated_loss.item() < model_loss.item()
    return {"initial_loss": initial_loss.item(), "chosen_gradient": policy_log_probabilities.grad[0].tolist(),
            "rejected_gradient": policy_log_probabilities.grad[1].tolist(),
            "model_dpo_before": model_loss.item(), "model_dpo_after": updated_loss.item()}


def grouped_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """[B,G] 奖励 -> [B,G] 相对优势；沿候选 G 轴总体标准差归一化。"""
    if rewards.ndim != 2 or rewards.shape[-1] == 0:
        raise ValueError("expected nonempty reward groups")
    mean_rewards: torch.Tensor = rewards.mean(dim=-1, keepdim=True)
    reward_standard_deviation: torch.Tensor = rewards.std(dim=-1, unbiased=False, keepdim=True)
    return (rewards - mean_rewards) / (reward_standard_deviation + 1e-4)


def policy_loss(
    current_log_probabilities: torch.Tensor, old_log_probabilities: torch.Tensor,
    reference_log_probabilities: torch.Tensor, advantages: torch.Tensor, action_mask: torch.Tensor,
    kind: Literal["grpo", "cispo"] = "grpo", epsilon: float = .2, beta: float = .1,
    maximum_importance_weight: float = 5.,
) -> torch.Tensor:
    """简化 GRPO/CISPO 目标，[N,R] logp 与 mask、[N] 优势 -> 标量。

    mask=1 为策略动作，0 排除；old/ref/adv 固定。
    先按每条 completion 有效 token 平均，再对非空行平均。
    这里使用明确的教学归约，不能假定等价所有论文或 MiniMind 路径。
    """
    if (
        current_log_probabilities.ndim != 2
        or any(tensor.shape != current_log_probabilities.shape for tensor in
               (old_log_probabilities, reference_log_probabilities, action_mask))
        or advantages.shape != current_log_probabilities.shape[:1]
        or not 0 <= epsilon < 1 or beta < 0 or maximum_importance_weight <= 0
    ):
        raise ValueError("incompatible policy objective inputs")
    # 先屏蔽非动作位置，避免 masked 位置的大数 exp 后乘0形成 NaN。
    valid_actions: torch.Tensor = action_mask.bool()
    log_ratio: torch.Tensor = (current_log_probabilities - old_log_probabilities.detach()).masked_fill(~valid_actions, 0.)
    importance_ratio: torch.Tensor = log_ratio.exp()
    reference_delta: torch.Tensor = (reference_log_probabilities.detach() - current_log_probabilities).masked_fill(~valid_actions, 0.)
    per_token_kl: torch.Tensor = reference_delta.exp() - reference_delta - 1
    broadcast_advantages: torch.Tensor = advantages.detach().unsqueeze(-1)  # [N,1] 广播 R
    if kind == "grpo":
        unclipped_surrogate: torch.Tensor = importance_ratio * broadcast_advantages
        clipped_ratio: torch.Tensor = importance_ratio.clamp(1 - epsilon, 1 + epsilon)
        surrogate: torch.Tensor = torch.minimum(unclipped_surrogate, clipped_ratio * broadcast_advantages)
    elif kind == "cispo":
        # 裁上界后 stop-gradient；当前 logp 是明确的梯度路径。
        clipped_importance_weight: torch.Tensor = importance_ratio.clamp(max=maximum_importance_weight).detach()
        safe_log_probabilities: torch.Tensor = current_log_probabilities.masked_fill(~valid_actions, 0.)
        surrogate = clipped_importance_weight * broadcast_advantages * safe_log_probabilities
    else:
        raise ValueError(f"unknown objective: {kind}")
    action_counts: torch.Tensor = valid_actions.sum(-1)  # [N]
    valid_rows: torch.Tensor = action_counts > 0
    if not bool(valid_rows.any()):
        raise ValueError("empty completion batch")
    token_losses: torch.Tensor = (-surrogate + beta * per_token_kl).masked_fill(~valid_actions, 0.)
    sequence_losses: torch.Tensor = token_losses.sum(-1)[valid_rows] / action_counts[valid_rows]
    return sequence_losses.mean()


def gae(
    rewards: torch.Tensor, values: torch.Tensor, discount_factor: float = .99, gae_lambda: float = .95
) -> torch.Tensor:
    """单条终止、无 padding 轨迹 [R]，计算 GAE [R]；终点 bootstrap=0。

    旧价值和 reward 固定。截断轨迹需另给下一状态价值，不属于本参考。
    """
    if rewards.ndim != 1 or values.shape != rewards.shape:
        raise ValueError("expected matching one-dimensional rewards and values")
    advantages: torch.Tensor = torch.zeros_like(values)
    accumulated_advantage: torch.Tensor = values.new_zeros(())
    for time_index in range(len(values) - 1, -1, -1):
        next_value: torch.Tensor | float = values[time_index + 1] if time_index + 1 < len(values) else 0.
        temporal_difference: torch.Tensor = rewards[time_index] + discount_factor * next_value - values[time_index]
        accumulated_advantage = temporal_difference + discount_factor * gae_lambda * accumulated_advantage
        advantages[time_index] = accumulated_advantage
    return advantages


def ppo_bandit_step() -> dict[str, float]:
    """最小真实 actor-critic 更新：一状态、两动作、终止 reward=1(action=1)。

    16 次 categorical rollout，old logp/value 固定，1-step return/GAE；
    PPO clip + MSE value loss，更新 actor 与 critic。不是文本 RLHF。
    """
    actor: nn.Linear = nn.Linear(1, 2, bias=False)
    critic: nn.Linear = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        actor.weight.zero_()
        critic.weight.zero_()
    observations: torch.Tensor = torch.ones(16, 1)
    with torch.no_grad():
        old_distribution: torch.Tensor = actor(observations).softmax(-1)
        actions: torch.Tensor = torch.multinomial(old_distribution, 1).squeeze(-1)
        old_log_probabilities: torch.Tensor = old_distribution.gather(-1, actions[:, None]).squeeze(-1).log()
        old_values: torch.Tensor = critic(observations).squeeze(-1)
        rewards: torch.Tensor = (actions == 1).float()
        # 终止 bandit 的单步 GAE=reward-value；return=reward。
        advantages: torch.Tensor = rewards - old_values
    current_log_probabilities: torch.Tensor = actor(observations).log_softmax(-1).gather(-1, actions[:, None]).squeeze(-1)
    ratios: torch.Tensor = (current_log_probabilities - old_log_probabilities).exp()
    torch.testing.assert_close(ratios, torch.ones_like(ratios))
    clipped_ratios: torch.Tensor = ratios.clamp(.8, 1.2)
    actor_loss: torch.Tensor = -torch.minimum(ratios * advantages, clipped_ratios * advantages).mean()
    current_values: torch.Tensor = critic(observations).squeeze(-1)
    value_loss: torch.Tensor = .5 * F.mse_loss(current_values, rewards)
    actor_optimizer: torch.optim.SGD = torch.optim.SGD(actor.parameters(), lr=.1)
    critic_optimizer: torch.optim.SGD = torch.optim.SGD(critic.parameters(), lr=.1)
    finite_step(actor, actor_optimizer, actor_loss)
    finite_step(critic, critic_optimizer, value_loss)
    with torch.no_grad():
        probability_after: float = actor(observations[:1]).softmax(-1)[0, 1].item()
        value_after: float = critic(observations[:1]).item()
    assert bool((rewards > 0).any()) and probability_after > .5 and value_after > 0
    return {"actor_loss": actor_loss.item(), "value_loss": value_loss.item(),
            "correct_action_probability_before": .5, "correct_action_probability_after": probability_after,
            "critic_value_after": value_after, "sample_reward_mean": rewards.mean().item()}


def lab20() -> LabResult:
    """GAE、裁剪、group advantage、GRPO/CISPO 梯度及最小 PPO actor-critic。"""
    advantages: torch.Tensor = gae(torch.tensor([0., 1.]), torch.zeros(2), discount_factor=1., gae_lambda=1.)
    torch.testing.assert_close(advantages, torch.ones(2))
    ratios: torch.Tensor = torch.tensor([1.5, .5])
    signed_advantages: torch.Tensor = torch.tensor([1., -1.])
    clipped_surrogate: torch.Tensor = torch.minimum(ratios * signed_advantages, ratios.clamp(.8, 1.2) * signed_advantages)
    torch.testing.assert_close(clipped_surrogate, torch.tensor([1.2, -.8]))
    group_advantages: torch.Tensor = grouped_advantages(torch.tensor([[1., 3.], [2., 2.]])).flatten()
    torch.testing.assert_close(group_advantages[:2], torch.tensor([-1., 1.]), atol=2e-4, rtol=0)
    torch.testing.assert_close(group_advantages[2:], torch.zeros(2))
    old_log_probabilities: torch.Tensor = torch.full((4, 2), -1.)
    reference_log_probabilities: torch.Tensor = old_log_probabilities.clone()
    action_mask: torch.Tensor = torch.ones_like(old_log_probabilities)
    results: LabResult = {"ppo": ppo_bandit_step(), "group_advantages": group_advantages.tolist()}
    objectives: tuple[Literal["grpo"], Literal["cispo"]] = ("grpo", "cispo")
    for objective in objectives:
        current_log_probabilities: torch.Tensor = old_log_probabilities.clone().requires_grad_()
        loss: torch.Tensor = policy_loss(current_log_probabilities, old_log_probabilities, reference_log_probabilities,
                                        group_advantages, action_mask, objective)
        loss.backward()
        assert current_log_probabilities.grad is not None and bool(torch.isfinite(current_log_probabilities.grad).all())
        assert bool(current_log_probabilities.grad[1, 0] < 0)
        results[objective] = {"loss": loss.item(), "gradient": current_log_probabilities.grad.tolist()}
    return results


def call_add(serialized_call: str) -> dict[str, int]:
    """只执行白名单 add，校验 JSON、字段、精确整数类型及有界参数。"""
    decoded: object = json.loads(serialized_call)
    if not isinstance(decoded, dict) or decoded.get("name") != "add":
        raise ValueError("unknown tool")
    arguments: object = decoded.get("arguments")
    if not isinstance(arguments, dict) or set(arguments) != {"a", "b"}:
        raise ValueError("invalid argument fields")
    first_operand: object = arguments["a"]
    second_operand: object = arguments["b"]
    if type(first_operand) is not int or type(second_operand) is not int:
        raise ValueError("arguments must be integers")
    if abs(first_operand) > 10**6 or abs(second_operand) > 10**6:
        raise ValueError("argument out of range")
    return {"result": first_operand + second_operand}


def lab21() -> LabResult:
    """工具 JSON 解析、白名单、参数校验与受控结果；非模型能力评测。"""
    valid_call: str = '{"name":"add","arguments":{"a":2,"b":3}}'
    assert call_add(valid_call) == {"result": 5}
    invalid_calls: tuple[str, ...] = (
        '{"name":"unknown"}', '{"name":"add","arguments":{"a":true,"b":1}}',
        '{"name":"add","arguments":{"a":1000001,"b":1}}', '{bad json',
    )
    for invalid_call in invalid_calls:
        try:
            call_add(invalid_call)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid tool call accepted")
    return {"call": json.loads(valid_call), "observation": call_add(valid_call),
            "rejected_cases": len(invalid_calls)}


def lab22() -> LabResult:
    """自由 logp 的 mask 数学 + TinyLM 真实采样的两动作工具轨迹。

    受控 token action space：初始 prompt=1；工具选择3/4（add/无效）；
    环境 observation=5/6（成功/失败）；答案选择7/8（正确/错误）。
    在限定候选上归一化，old/current 概率定义一致；不等价开放 JSON 生成。
    """
    # 先保留孤立 logp 的数学检验：中间 observation 的直接梯度必须为0。
    advantages: torch.Tensor = grouped_advantages(torch.tensor([[1., 0.]])).flatten()
    old_log_probabilities: torch.Tensor = torch.full((2, 3), -1.)
    free_log_probabilities: nn.Parameter = nn.Parameter(old_log_probabilities.clone())
    action_mask: torch.Tensor = torch.tensor([[1., 0., 1.], [1., 0., 1.]])
    math_loss: torch.Tensor = policy_loss(free_log_probabilities, old_log_probabilities, old_log_probabilities, advantages, action_mask)
    math_loss.backward()
    assert free_log_probabilities.grad is not None
    torch.testing.assert_close(free_log_probabilities.grad[:, 1], torch.zeros(2))
    assert bool(free_log_probabilities.grad[0, 0] < 0) and bool(free_log_probabilities.grad[1, 0] > 0)

    # 真实可训练小 Transformer；缩小初始词表权重，让两个动作均可能采到。
    model: TinyLM = TinyLM(hidden_dimension=8, num_layers=1)
    with torch.no_grad():
        model.embed.weight.normal_(mean=0., std=.05)
    num_rollouts: int = 16
    prompt_ids: torch.Tensor = torch.ones(num_rollouts, 1, dtype=torch.long)
    tool_options: torch.Tensor = torch.tensor([3, 4])
    answer_options: torch.Tensor = torch.tensor([7, 8])
    with torch.no_grad():
        # [N,V] -> [N,2]：在受控工具选项内采样，保存真正的 old logp。
        tool_log_probabilities: torch.Tensor = model(prompt_ids)[:, -1, :].index_select(-1, tool_options).log_softmax(-1)
        tool_choices: torch.Tensor = torch.multinomial(tool_log_probabilities.exp(), 1)
        tool_ids: torch.Tensor = tool_options[tool_choices]
        observations: list[int] = []
        for tool_id in tool_ids.flatten().tolist():
            if tool_id == 3:
                result: dict[str, int] = call_add('{"name":"add","arguments":{"a":2,"b":3}}')
                observations.append(5 if result["result"] == 5 else 6)
            else:
                observations.append(6)  # 无效工具，环境返回受控错误
        observation_ids: torch.Tensor = torch.tensor(observations, dtype=torch.long).unsqueeze(-1)
        context_ids: torch.Tensor = torch.cat((prompt_ids, tool_ids, observation_ids), dim=1)
        answer_log_probabilities: torch.Tensor = model(context_ids)[:, -1, :].index_select(-1, answer_options).log_softmax(-1)
        answer_choices: torch.Tensor = torch.multinomial(answer_log_probabilities.exp(), 1)
        answer_ids: torch.Tensor = answer_options[answer_choices]
        trajectory_ids: torch.Tensor = torch.cat((context_ids, answer_ids), dim=1)  # [N,4]
        old_action_log_probabilities: torch.Tensor = torch.cat((
            tool_log_probabilities.gather(-1, tool_choices), torch.zeros(num_rollouts, 1),
            answer_log_probabilities.gather(-1, answer_choices),
        ), dim=1)  # [N,3]，obs 位置为无效占位
        # 成功工具0.5分、成功且答案正确再0.5分；mock 教学奖励。
        successful_tools: torch.Tensor = (observation_ids.squeeze(-1) == 5).float()
        correct_answers: torch.Tensor = (answer_ids.squeeze(-1) == 7).float()
        rewards: torch.Tensor = .5 * successful_tools + .5 * successful_tools * correct_answers
        rollout_advantages: torch.Tensor = grouped_advantages(rewards.unsqueeze(0)).flatten()
    trajectory_action_mask: torch.Tensor = torch.tensor([[1., 0., 1.]]).expand(num_rollouts, 3)
    logits: torch.Tensor = model(trajectory_ids)  # [N,4,V]
    current_tool_log_probabilities: torch.Tensor = logits[:, 0, :].index_select(-1, tool_options).log_softmax(-1).gather(-1, tool_choices)
    current_answer_log_probabilities: torch.Tensor = logits[:, 2, :].index_select(-1, answer_options).log_softmax(-1).gather(-1, answer_choices)
    current_action_log_probabilities: torch.Tensor = torch.cat((current_tool_log_probabilities, torch.zeros(num_rollouts, 1), current_answer_log_probabilities), dim=1)
    torch.testing.assert_close(current_action_log_probabilities, old_action_log_probabilities, atol=1e-6, rtol=1e-5)
    # 没有非零相对优势时，明确失败而不是伪造 RL 参数更新。
    assert bool(rollout_advantages.abs().sum() > 0), "sampled rewards were identical"
    original_weight: torch.Tensor = model.embed.weight.detach().clone()
    objective: torch.Tensor = policy_loss(current_action_log_probabilities, old_action_log_probabilities, old_action_log_probabilities,
                                          rollout_advantages, trajectory_action_mask)
    optimizer: torch.optim.SGD = torch.optim.SGD(model.parameters(), lr=.01)
    finite_step(model, optimizer, objective)
    assert model.embed.weight.grad is not None and bool(model.embed.weight.grad.abs().sum() > 0)
    assert not torch.equal(original_weight, model.embed.weight)
    return {"mask_gradient": free_log_probabilities.grad.tolist(), "trajectory_ids": trajectory_ids.tolist(),
            "action_mask": trajectory_action_mask[0].tolist(), "rewards": rewards.tolist(),
            "objective": objective.item(), "model_updated": True,
            "scope": "constrained token actions; no open-ended tool JSON generation"}


def distillation_loss(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float = 2.
) -> torch.Tensor:
    """[N,V] 同词表 teacher/student -> τ² KL(teacher||student) 标量。

    teacher 固定；按 V 求和后除 N。只接受已对齐有效 token。
    """
    if (
        student_logits.ndim != 2 or student_logits.shape != teacher_logits.shape
        or student_logits.shape[0] == 0 or temperature <= 0
    ):
        raise ValueError("incompatible distillation logits or temperature")
    teacher_log_probabilities: torch.Tensor = (teacher_logits.detach() / temperature).log_softmax(-1)
    teacher_probabilities: torch.Tensor = teacher_log_probabilities.exp()
    student_log_probabilities: torch.Tensor = (student_logits / temperature).log_softmax(-1)
    # KL(q||p)=sum q*(log q-log p)，[N,V] -> [N] -> scalar。
    per_token_kl: torch.Tensor = (teacher_probabilities * (teacher_log_probabilities - student_log_probabilities)).sum(-1)
    return per_token_kl.mean() * temperature**2


def lab23() -> LabResult:
    """独立 KL 对照库实现、温度、冻结 teacher 和 student 梯度。"""
    teacher_logits: torch.Tensor = torch.tensor([[2., 0., -1.]], requires_grad=True)
    student_logits: torch.Tensor = torch.zeros_like(teacher_logits, requires_grad=True)
    temperature: float = 2.
    teacher_probabilities: torch.Tensor = (teacher_logits.detach() / temperature).softmax(-1)
    student_log_probabilities: torch.Tensor = (student_logits / temperature).log_softmax(-1)
    reference_kl: torch.Tensor = distillation_loss(student_logits, teacher_logits, temperature)
    library_kl: torch.Tensor = F.kl_div(student_log_probabilities, teacher_probabilities, reduction="batchmean") * temperature**2
    torch.testing.assert_close(reference_kl, library_kl, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(distillation_loss(teacher_logits.detach(), teacher_logits, temperature),
                               torch.tensor(0.), atol=1e-6, rtol=0)
    reference_kl.backward()
    assert student_logits.grad is not None and teacher_logits.grad is None
    # τ*(p-q)/N，N=1；温度平方补偿了 logits 梯度的一次 1/τ 因子。
    expected_gradient: torch.Tensor = temperature * (student_log_probabilities.detach().exp() - teacher_probabilities)
    torch.testing.assert_close(student_logits.grad, expected_gradient)
    with torch.no_grad():
        updated_kl: torch.Tensor = distillation_loss(student_logits - .5 * student_logits.grad, teacher_logits, temperature)
    assert updated_kl.item() < reference_kl.item()
    return {"teacher_probabilities": teacher_probabilities.tolist(), "student_gradient": student_logits.grad.tolist(),
            "kl_before": reference_kl.item(), "kl_after": updated_kl.item()}
