"""24章：独立 TinyLM 训练、held-out CE/PPL、保存加载、生成与量化误差。

使用第12章的合成训练序列，独立序列只用于评估；临时文件自动清理。
不声称训练出真实语言能力或实现 INT8 kernel。真实 MiniMind 权重路径
见 tools.run_stage、tools.inspect_checkpoint 与 study/eval_llm.py。
"""
import math
import tempfile
from pathlib import Path

import torch

from examples.fundamentals import LabResult, next_token_loss
from examples.model_architecture import TinyLM
from examples.pretraining import train_tiny


def lab24() -> LabResult:
    """在 CPU 完成真实教学模型训练与权重 roundtrip，返回实际计算指标。"""
    model, training_losses = train_tiny(32)
    model.eval()
    # 与固定训练序列不同的 held-out token；仅检验评测计算，不做泛化结论。
    evaluation_ids: torch.Tensor = torch.tensor([[1, 3, 5, 4, 6, 2]])
    with torch.no_grad():
        evaluation_logits: torch.Tensor = model(evaluation_ids)
        evaluation_loss: float = next_token_loss(evaluation_logits, evaluation_ids).item()
        perplexity: float = math.exp(evaluation_loss)
        assert math.isfinite(evaluation_loss) and math.isfinite(perplexity)
    with tempfile.TemporaryDirectory() as temporary_directory:
        checkpoint_path: Path = Path(temporary_directory) / "model.pt"
        torch.save(model.state_dict(), checkpoint_path)
        checkpoint_bytes: int = checkpoint_path.stat().st_size
        restored_model: TinyLM = TinyLM().eval()
        restored_model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True), strict=True)
        with torch.no_grad():
            torch.testing.assert_close(restored_model(evaluation_ids), evaluation_logits, atol=0, rtol=0)
            generated_ids: torch.Tensor = torch.tensor([[1, 3]])
            for _ in range(4):
                # [B,T,V] -> [B,V] -> [B,1]；选择末位置最大 logits 的 ID。
                next_token: torch.Tensor = restored_model(generated_ids)[:, -1, :].argmax(-1, keepdim=True)
                generated_ids = torch.cat((generated_ids, next_token), dim=1)
            assert generated_ids.shape == (1, 6)
            # per-tensor 对称 INT8，仅量化共享 embedding/head 权重。
            weight: torch.Tensor = restored_model.embed.weight.detach()
            scale: torch.Tensor = weight.abs().max().clamp_min(1e-8) / 127
            quantized_weight: torch.Tensor = (weight / scale).round().clamp(-127, 127).to(torch.int8)
            dequantized_weight: torch.Tensor = quantized_weight.float() * scale
            maximum_weight_error: float = (dequantized_weight - weight).abs().max().item()
            assert maximum_weight_error <= scale.item() / 2 + 1e-6
            # FP32 反量化权重用于误差对照，仍然没有 INT8 推理加速。
            restored_model.embed.weight.copy_(dequantized_weight)
            quantized_logits: torch.Tensor = restored_model(evaluation_ids)
            maximum_logit_error: float = (quantized_logits - evaluation_logits).abs().max().item()
    return {"train_loss_first": training_losses[0], "train_loss_last": training_losses[-1],
            "heldout_ce": evaluation_loss, "heldout_perplexity": perplexity,
            "heldout_targets": 5, "checkpoint_bytes": checkpoint_bytes,
            "checkpoint_logits_match": True, "generated_ids": generated_ids.tolist(),
            "int8_max_weight_error": maximum_weight_error, "dequantized_max_logit_error": maximum_logit_error}
