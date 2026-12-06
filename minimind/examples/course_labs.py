"""01–24章统一课程入口。

按六个实际知识领域拆分已有实验，直接导入，不使用插件/动态发现框架。
运行 python -m examples.course_labs --chapter 1 或 --all。
每章重新设 CPU seed，输出 JSON；失败即停止。保留历史 lab01–lab24 与
常用计算函数的导入入口；算法源码见各领域文件，设备专用实验另行运行。
"""
import argparse
from collections.abc import Callable
import json

import torch

from examples.fundamentals import (
    LabResult, lab01, lab02, lab03, lab04, split_heads, attention_scores,
    next_token_loss, train_one_step, finite_step, reference_cross_entropy, adamw_reference_update,
)
from examples.data_processing import bpe_merge, lab05, lab06
from examples.model_architecture import (
    rope, gqa, RMSNorm, SwiGLU, TinyBlock, TinyLM, sparse_moe,
    lab07, lab08, lab09, lab10, lab11,
)
from examples.pretraining import train_tiny, lab12, lab13, lab14, lab15, lab16
from examples.post_training import (
    dpo, grouped_advantages, policy_loss, gae, call_add, distillation_loss,
    selected_token_log_probabilities, lab17, lab18, lab19, lab20, lab21, lab22, lab23,
)
from examples.end_to_end import lab24

# 直接维护章节号，避免 globals() 动态反射，读者可以定位到实际函数。
LABS: dict[int, Callable[[], LabResult]] = {
    1: lab01, 2: lab02, 3: lab03, 4: lab04, 5: lab05, 6: lab06,
    7: lab07, 8: lab08, 9: lab09, 10: lab10, 11: lab11,
    12: lab12, 13: lab13, 14: lab14, 15: lab15, 16: lab16,
    17: lab17, 18: lab18, 19: lab19, 20: lab20, 21: lab21, 22: lab22,
    23: lab23, 24: lab24,
}


def run_chapter(chapter: int) -> LabResult:
    """执行一个确定性 CPU 实验，返回实际计算结果；不下载外部数据。"""
    torch.manual_seed(42)
    return LABS[chapter]()


def main() -> None:
    """前台执行指定章节或全部；不启动实际训练集群。"""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--chapter", type=int, choices=tuple(LABS))
    selection.add_argument("--all", action="store_true")
    arguments: argparse.Namespace = parser.parse_args()
    torch.set_num_threads(1)
    chapters: list[int] = list(LABS) if arguments.all else [arguments.chapter]
    for chapter in chapters:
        result: LabResult = run_chapter(chapter)
        print(f"chapter {chapter:02d}: {json.dumps(result, ensure_ascii=False, allow_nan=False)}")


if __name__ == "__main__":
    main()
