"""12–16章：预训练目标、CE、训练循环、梯度累积与恢复。

复用基础 CE 和 TinyLM，不另造训练框架。合成序列仅用于 CPU 数学与
行为验证；真实 pretrain trainer 见 study/trainer/train_pretrain.py。
顺序：初始化 -> forward/CE -> backward/AdamW -> 调度/累积 -> checkpoint。
"""
import copy
import math
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from examples.fundamentals import LabResult, finite_step, next_token_loss, reference_cross_entropy
from examples.model_architecture import TinyLM


def train_tiny(steps: int = 24) -> tuple[TinyLM, list[float]]:
    """随机初始化模型；固定 [B=2,T=6] 合成 token，执行 AdamW steps 次。

    返回模型及每次更新前 loss。仅验证小样本过拟合，不代表语言质量。
    默认 CPU FP32；不下载权重、不执行真实大规模训练。
    """
    if steps <= 0:
        raise ValueError("steps must be positive")
    model: TinyLM = TinyLM()
    optimizer: torch.optim.AdamW = torch.optim.AdamW(model.parameters(), lr=.01)
    input_ids: torch.Tensor = torch.tensor([[1, 3, 4, 5, 6, 2], [1, 3, 4, 5, 6, 2]])
    training_losses: list[float] = []
    for _ in range(steps):
        logits: torch.Tensor = model(input_ids)  # [2,6] -> [2,6,16]
        loss: torch.Tensor = next_token_loss(logits, input_ids)
        training_losses.append(finite_step(model, optimizer, loss))
    return model, training_losses


def lab12() -> LabResult:
    """从零初始化真实教学 Transformer，记录 token 预算和 loss。"""
    model, losses = train_tiny()
    assert losses[-1] < losses[0]
    # B*T=12 输入 token/step；每行 T-1=5 个 next-token 监督目标。
    return {"parameters": sum(parameter.numel() for parameter in model.parameters()),
            "input_tokens": len(losses) * 12, "supervised_tokens": len(losses) * 10,
            "first_loss": losses[0], "last_loss": losses[-1]}


def lab13() -> LabResult:
    """独立稳定 CE 对照库实现的前向、反向、mask、大 logits 和边界。"""
    # [N=3,V=3] 已移位的预测行；第2行忽略，第三行数值平移不影响 CE。
    reference_logits: torch.Tensor = torch.tensor(
        [[0., 0., 0.], [4., -2., 1.], [1001., 1000., 999.]],
        dtype=torch.float64, requires_grad=True,
    )
    library_logits: torch.Tensor = reference_logits.detach().clone().requires_grad_()
    target_ids: torch.Tensor = torch.tensor([1, -100, 0], dtype=torch.long)
    reference_loss: torch.Tensor = reference_cross_entropy(reference_logits, target_ids)
    library_loss: torch.Tensor = F.cross_entropy(library_logits, target_ids, ignore_index=-100)
    torch.testing.assert_close(reference_loss, library_loss, atol=1e-12, rtol=1e-10)
    reference_loss.backward()
    library_loss.backward()
    assert reference_logits.grad is not None and library_logits.grad is not None
    torch.testing.assert_close(reference_logits.grad, library_logits.grad, atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(reference_logits.grad[1], torch.zeros(3, dtype=torch.float64))
    # 再验证模型内 next-token shift：[1,4,4] 中只有目标 1/2 有效。
    logits: torch.Tensor = torch.zeros(1, 4, 4, requires_grad=True)
    labels: torch.Tensor = torch.tensor([[0, 1, -100, 2]])
    shifted_loss: torch.Tensor = next_token_loss(logits, labels)
    shifted_loss.backward()
    assert logits.grad is not None
    torch.testing.assert_close(shifted_loss, torch.tensor(math.log(4)))
    torch.testing.assert_close(logits.grad[0, 1], torch.zeros(4))
    torch.testing.assert_close(logits.grad[0, 3], torch.zeros(4))
    return {"reference_ce": reference_loss.item(), "library_ce": library_loss.item(),
            "reference_gradient": reference_logits.grad.tolist(),
            "shifted_ce": shifted_loss.item(), "supervised_targets": 2}


def lab14() -> LabResult:
    """直接训练循环：warmup、余弦调度、实际更新次数与最后不足累积窗。

    5 个等长 microbatch、累积2，最后窗口只有1；使用实际窗口大小缩放。
    这是清晰的参考写法，不声称等价上游末尾缩放策略。
    """
    model: TinyLM = TinyLM(num_layers=1)
    optimizer: torch.optim.AdamW = torch.optim.AdamW(model.parameters(), lr=.005)
    input_ids: torch.Tensor = torch.tensor([[1, 4, 5, 2]])
    total_microsteps: int = 5
    accumulation_steps: int = 2
    total_updates: int = math.ceil(total_microsteps / accumulation_steps)
    learning_rates: list[float] = []
    loss_history: list[float] = []
    update_count: int = 0
    for window_start in range(0, total_microsteps, accumulation_steps):
        actual_window_size: int = min(accumulation_steps, total_microsteps - window_start)
        update_number: int = update_count + 1
        # 教学按 optimizer step 调度；上游 get_lr 按其实际 microstep 计数。
        learning_rate: float = .005 * (
            1. if update_number == 1
            else .1 + .45 * (1 + math.cos(math.pi * (update_number - 1) / (total_updates - 1)))
        )
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = learning_rate
        optimizer.zero_grad(set_to_none=True)
        for _ in range(actual_window_size):
            logits: torch.Tensor = model(input_ids)
            loss: torch.Tensor = next_token_loss(logits, input_ids)
            assert bool(torch.isfinite(loss))
            loss_history.append(loss.item())
            # 等有效 token 的 batch：除实际窗口大小，末尾不足2也不缩小梯度。
            (loss / actual_window_size).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        update_count += 1
        learning_rates.append(learning_rate)
    assert update_count == total_updates == 3 and len(loss_history) == 5
    return {"microsteps": 5, "optimizer_updates": update_count, "learning_rates": learning_rates,
            "loss_history": loss_history, "last_window_size": 1}


def lab15() -> LabResult:
    """等大累积、非等有效 token 加权与模拟两 rank 梯度平均。

    CPU 单进程模拟数据并行数学，不初始化 NCCL/Gloo，不声称实际多卡通过。
    """
    full_model: nn.Linear = nn.Linear(2, 1, bias=False)
    accumulated_model: nn.Linear = copy.deepcopy(full_model)
    input_features: torch.Tensor = torch.tensor([[1., 2.], [3., 4.], [2., 1.], [4., 3.]])
    targets: torch.Tensor = torch.tensor([[1.], [2.], [1.], [2.]])
    F.mse_loss(full_model(input_features), targets).backward()
    for micro_inputs, micro_targets in zip(input_features.chunk(2), targets.chunk(2)):
        (F.mse_loss(accumulated_model(micro_inputs), micro_targets) / 2).backward()
    assert full_model.weight.grad is not None and accumulated_model.weight.grad is not None
    torch.testing.assert_close(full_model.weight.grad, accumulated_model.weight.grad)
    # 模拟每 rank 各自计算相同数量样本的平均梯度；DDP 对 rank 平均。
    rank_gradients: list[torch.Tensor] = []
    for rank_inputs, rank_targets in zip(input_features.chunk(2), targets.chunk(2)):
        rank_model: nn.Linear = copy.deepcopy(full_model)
        rank_model.zero_grad(set_to_none=True)
        F.mse_loss(rank_model(rank_inputs), rank_targets).backward()
        assert rank_model.weight.grad is not None
        rank_gradients.append(rank_model.weight.grad.detach().clone())
    averaged_gradient: torch.Tensor = torch.stack(rank_gradients).mean(dim=0)
    torch.testing.assert_close(averaged_gradient, full_model.weight.grad)
    # 不等有效 token：每个目标梯度示意为 [2] 和 [4,4,4]。
    # 平均两批得到3，按4个有效 token 得3.5。
    equal_batch_mean: float = (2. + 4.) / 2
    token_weighted_mean: float = (2. + 3 * 4.) / 4
    assert equal_batch_mean == 3. and token_weighted_mean == 3.5
    return {"global_batch": 4, "micro_batch": 2, "rank_average_gradient": averaged_gradient.tolist(),
            "equal_batch_mean": equal_batch_mean, "token_weighted_mean": token_weighted_mean}


def _random_batch_update(model: nn.Linear, optimizer: torch.optim.AdamW) -> float:
    """随机 CPU batch [2,3] -> [2,2]；用来检验 checkpoint RNG 恢复。"""
    inputs: torch.Tensor = torch.randn(2, 3)
    targets: torch.Tensor = torch.randn(2, 2)
    loss: torch.Tensor = F.mse_loss(model(inputs), targets)
    return finite_step(model, optimizer, loss)


def lab16() -> LabResult:
    """可信临时 checkpoint：恢复模型、AdamW、CPU RNG，下一步精确对照。

    只覆盖 CPU、单进程、optimizer 边界；不声称上游任意 microstep 精确恢复。
    """
    original_model: nn.Linear = nn.Linear(3, 2)
    original_optimizer: torch.optim.AdamW = torch.optim.AdamW(original_model.parameters(), lr=.01)
    _random_batch_update(original_model, original_optimizer)
    with tempfile.TemporaryDirectory() as temporary_directory:
        checkpoint_path: Path = Path(temporary_directory) / "resume.pt"
        torch.save({"model": original_model.state_dict(), "optimizer": original_optimizer.state_dict(),
                    "rng": torch.get_rng_state(), "step": 1}, checkpoint_path)
        expected_loss: float = _random_batch_update(original_model, original_optimizer)
        restored_model: nn.Linear = nn.Linear(3, 2)
        restored_optimizer: torch.optim.AdamW = torch.optim.AdamW(restored_model.parameters(), lr=.01)
        # torch.load 为动态反序列化边界；文件由本实验写入，使用 weights_only。
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        restored_model.load_state_dict(checkpoint["model"])
        restored_optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["rng"])
        restored_loss: float = _random_batch_update(restored_model, restored_optimizer)
        assert expected_loss == restored_loss
        for original_parameter, restored_parameter in zip(original_model.parameters(), restored_model.parameters()):
            torch.testing.assert_close(original_parameter, restored_parameter, rtol=0, atol=0)
        # 不只权重，AdamW 的两阶矩也应在下一步一致。
        for original_parameter, restored_parameter in zip(original_model.parameters(), restored_model.parameters()):
            for state_key in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(original_optimizer.state[original_parameter][state_key],
                                           restored_optimizer.state[restored_parameter][state_key], rtol=0, atol=0)
    return {"resume_step": 1, "next_loss": restored_loss, "exact_parameter_and_moment_match": True}
