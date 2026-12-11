"""05/06/17/19章的真实 MiniMind tokenizer 与 Dataset 对照。

只使用固定本地 tokenizer 和自造 JSONL；不训练模型、不下载语料。
需 torch/transformers/datasets。运行 python -m examples.tokenizer_dataset_smoke
（可用 --source upstream 对照原版）。打印逐位置 ID、文本、label 和监督 mask。
"""
import argparse
import json
from pathlib import Path
import random
import sys
import tempfile
from typing import Literal

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from examples.fundamentals import LabResult
from tools.fixture_data import write_fixtures

ROOT: Path = Path(__file__).resolve().parents[1]


def token_label_rows(
    tokenizer: PreTrainedTokenizerBase, input_ids: torch.Tensor, labels: torch.Tensor
) -> list[dict[str, int | str | bool]]:
    """[T] input_ids/labels -> 有界逐位置表；标出当前位置预测下一标签。"""
    rows: list[dict[str, int | str | bool]] = []
    for position in range(input_ids.numel() - 1):
        token_id: int = int(input_ids[position].item())
        next_label: int = int(labels[position + 1].item())
        rows.append({"position": position, "input_id": token_id,
                     "input_token": tokenizer.decode([token_id], skip_special_tokens=False),
                     "next_label": next_label,
                     "target_token": "" if next_label == -100 else tokenizer.decode([next_label], skip_special_tokens=False),
                     "supervised": next_label != -100})
    return rows


def check_data(source: Literal["study", "upstream"]) -> LabResult:
    """真实固定 Dataset 与 tokenizer 契约：定长、padding、assistant 区、DPO shift。"""
    sys.path.insert(0, str(ROOT / source))
    from dataset.lm_dataset import PretrainDataset, SFTDataset, DPODataset

    random.seed(42)
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        str(ROOT / source / "model"), local_files_only=True
    )
    sample_text: str = "Hello, 世界!"
    token_ids: list[int] = tokenizer.encode(sample_text, add_special_tokens=False)
    decoded: str = tokenizer.decode(token_ids, skip_special_tokens=False)
    assert decoded == sample_text
    with tempfile.TemporaryDirectory() as temporary_directory:
        data_path: Path = Path(temporary_directory)
        write_fixtures(data_path)
        sequence_length: int = 96
        pretraining_dataset = PretrainDataset(str(data_path / "pretrain.jsonl"), tokenizer, max_length=sequence_length)
        pretrain_ids, pretrain_labels = pretraining_dataset[0]
        assert pretrain_ids.shape == pretrain_labels.shape == (sequence_length,)
        assert pretrain_ids.dtype == pretrain_labels.dtype == torch.long
        torch.testing.assert_close(pretrain_labels[pretrain_ids != tokenizer.pad_token_id],
                                   pretrain_ids[pretrain_ids != tokenizer.pad_token_id])
        assert bool((pretrain_labels[pretrain_ids == tokenizer.pad_token_id] == -100).all())
        sft_dataset = SFTDataset(str(data_path / "sft.jsonl"), tokenizer, max_length=sequence_length)
        sft_ids, sft_labels = sft_dataset[0]
        assert sft_ids.shape == sft_labels.shape == (sequence_length,)
        supervised: torch.Tensor = sft_labels != -100
        assert bool(supervised.any()) and bool((~supervised).any())
        torch.testing.assert_close(sft_ids[supervised], sft_labels[supervised])
        # 完整短样本的 padding 不应成为监督。若真实 Dataset 违反，测试应失败而非修改数据掩盖。
        assert bool((sft_labels[sft_ids == tokenizer.pad_token_id] == -100).all())
        preference_dataset = DPODataset(str(data_path / "dpo.jsonl"), tokenizer, max_length=sequence_length)
        preference = preference_dataset[0]
        preference_summary: dict[str, int] = {}
        for side in ("chosen", "rejected"):
            inputs: torch.Tensor = preference[f"x_{side}"]
            targets: torch.Tensor = preference[f"y_{side}"]
            mask: torch.Tensor = preference[f"mask_{side}"]
            assert inputs.shape == targets.shape == mask.shape == (sequence_length - 1,)
            torch.testing.assert_close(inputs[1:], targets[:-1])
            assert bool(((mask == 0) | (mask == 1)).all()) and bool(mask.any())
            assert bool((targets >= 0).all())
            preference_summary[side] = int(mask.sum().item())
        return {"source": source, "sample_text": sample_text, "token_ids": token_ids, "decoded": decoded,
                "pretrain_supervised_tokens": int((pretrain_labels[1:] != -100).sum().item()),
                "sft_supervised_tokens": int((sft_labels[1:] != -100).sum().item()),
                "sft_rows": token_label_rows(tokenizer, sft_ids, sft_labels),
                "dpo_supervised_tokens": preference_summary}


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["study", "upstream"], default="study")
    arguments: argparse.Namespace = parser.parse_args()
    print(json.dumps(check_data(arguments.source), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
