"""05–06章：字符级 BPE、数据清理与按 token 统计、定长 batch。

先用小字符串实现 BPE 统计合并，再用合成文档演示 exact dedup、
token 配比、padding 与 label；无真实语料下载。真实 byte-level BPE 与
Dataset 入口仍在 study/trainer/train_tokenizer.py、study/dataset/lm_dataset.py。
"""
from collections import Counter
from collections.abc import Sequence

import torch
from torch.utils.data import DataLoader, TensorDataset

from examples.fundamentals import LabResult


def bpe_merge(
    corpus: Sequence[str], rounds: int = 4
) -> tuple[list[tuple[str, str]], list[list[str]]]:
    """字符级 BPE：返回合并规则及各字符串的 token 列表。

    频数最大者优先，平局按字典序；只合并相邻、非重叠 pair。
    不含 byte-level 初始映射/预分词/特殊 token；不使用梯度。
    """
    tokenized_documents: list[list[str]] = [list(document) for document in corpus]
    merge_rules: list[tuple[str, str]] = []
    for _ in range(rounds):
        pair_counts: Counter[tuple[str, str]] = Counter(
            (left, right)
            for document_tokens in tokenized_documents
            for left, right in zip(document_tokens, document_tokens[1:])
        )
        if not pair_counts:
            break
        # 确定性平局规则保证重复实验的合并顺序一致。
        selected_pair: tuple[str, str] = min(
            pair_counts, key=lambda pair: (-pair_counts[pair], pair)
        )
        merge_rules.append(selected_pair)
        updated_documents: list[list[str]] = []
        for document_tokens in tokenized_documents:
            merged_tokens: list[str] = []
            token_index: int = 0
            while token_index < len(document_tokens):
                if (
                    token_index + 1 < len(document_tokens)
                    and (document_tokens[token_index], document_tokens[token_index + 1]) == selected_pair
                ):
                    merged_tokens.append("".join(selected_pair))
                    token_index += 2
                else:
                    merged_tokens.append(document_tokens[token_index])
                    token_index += 1
            updated_documents.append(merged_tokens)
        tokenized_documents = updated_documents
    return merge_rules, tokenized_documents


def lab05() -> LabResult:
    """验证两轮 BPE 合并、词表映射与 decode；仅教学字符词表。"""
    corpus: list[str] = ["low", "lower", "low", "lowest"]
    merge_rules, tokenized_documents = bpe_merge(corpus, 2)
    assert merge_rules == [("l", "o"), ("lo", "w")]
    assert ["".join(tokens) for tokens in tokenized_documents] == corpus
    vocabulary: dict[str, int] = {
        token: token_id for token_id, token in enumerate(
            sorted({token for tokens in tokenized_documents for token in tokens})
        )
    }
    inverse_vocabulary: dict[int, str] = {token_id: token for token, token_id in vocabulary.items()}
    encoded_documents: list[list[int]] = [
        [vocabulary[token] for token in tokens] for tokens in tokenized_documents
    ]
    decoded_documents: list[str] = [
        "".join(inverse_vocabulary[token_id] for token_id in token_ids)
        for token_ids in encoded_documents
    ]
    assert decoded_documents == corpus
    return {"merges": merge_rules, "tokens": tokenized_documents, "vocabulary": vocabulary,
            "encoded": encoded_documents, "decoded": decoded_documents}


def lab06() -> LabResult:
    """合成数据：去空、exact dedup、统计实际 token、构造 DataLoader。

    记录文档级来源，使用固定的已分词 ID（非真实 tokenizer）。
    [B,T] int64 输入与 label；pad id=0，ignore index=-100。
    """
    raw_documents: list[tuple[str, str, list[int]]] = [
        ("web", "sample one", [1, 4, 2]),
        ("code", "sample code", [1, 5, 6, 2]),
        ("web", "sample two", [1, 7, 2]),
        ("web", " sample one ", [1, 4, 2]),
        ("web", "   ", []),
    ]
    seen_texts: set[str] = set()
    unique_sequences: list[list[int]] = []
    source_token_counts: Counter[str] = Counter()
    for source, text, token_ids in raw_documents:
        normalized_text: str = text.strip()
        if not normalized_text or normalized_text in seen_texts:
            continue
        seen_texts.add(normalized_text)
        unique_sequences.append(token_ids)
        source_token_counts[source] += len(token_ids)
    assert source_token_counts == {"web": 6, "code": 4}
    sequence_length: int = 4
    # [3,4]；实际语料还需考虑许可、近重复、质量和评测污染。
    input_ids: torch.Tensor = torch.tensor(
        [token_ids + [0] * (sequence_length - len(token_ids)) for token_ids in unique_sequences],
        dtype=torch.long,
    )
    labels: torch.Tensor = input_ids.masked_fill(input_ids == 0, -100)
    dataset: TensorDataset = TensorDataset(input_ids, labels)
    loader: DataLoader[tuple[torch.Tensor, ...]] = DataLoader(dataset, batch_size=2, shuffle=False)
    batch_shapes: list[list[int]] = []
    supervised_targets: int = 0
    for batch_input_ids, batch_labels in loader:
        batch_shapes.append(list(batch_input_ids.shape))
        # shift 后才是真正的 next-token 预测数；BOS 不作为第一个目标。
        supervised_targets += int((batch_labels[:, 1:] != -100).sum().item())
    assert supervised_targets == 7 and batch_shapes == [[2, 4], [1, 4]]
    return {"source_token_counts": dict(source_token_counts), "ids": input_ids.tolist(),
            "labels": labels.tolist(), "batch_shapes": batch_shapes,
            "supervised_targets": supervised_targets}
