"""CPU 课程回归：章节入口、历史5项断言与新增数值/梯度边界。

逐章实验自身包含手算与行为断言；测试额外检查共享算子及错误输入。
不需要 transformers、GPU 或真实模型数据。
"""
import json
import math
import unittest

import torch
from torch.nn import functional as F

from examples.course_labs import LABS, run_chapter
from examples.fundamentals import (
    split_heads, attention_scores, next_token_loss, train_one_step,
    reference_cross_entropy, adamw_reference_update,
)
from examples.model_architecture import gqa, rope
from examples.post_training import policy_loss, dpo, distillation_loss, call_add


class CourseLabsTest(unittest.TestCase):
    """保证统一入口不漏章，并检查每章实际断言与结果可序列化。"""

    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_chapter_registry(self) -> None:
        self.assertEqual(list(LABS), list(range(1, 25)))

    def test_all_chapters(self) -> None:
        for chapter in range(1, 25):
            with self.subTest(chapter=chapter):
                result = run_chapter(chapter)
                self.assertIsInstance(result, dict)
                json.dumps(result, allow_nan=False)


class TensorBasicsTest(unittest.TestCase):
    """保留原始5项回归及参考 CE 边界；不弱化旧数值断言。"""

    def test_head_layout(self) -> None:
        hidden_states: torch.Tensor = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
        query_states: torch.Tensor = split_heads(hidden_states, 2)
        self.assertEqual(tuple(query_states.shape), (1, 2, 3, 4))
        torch.testing.assert_close(query_states[0, 1, 1], hidden_states[0, 1, 4:])
        with self.assertRaises(ValueError):
            split_heads(hidden_states, 3)

    def test_attention_dot(self) -> None:
        # 收缩 Dh=2，[1,1,1,2] @ [1,1,2,2] -> [1,1,1,2]。
        queries: torch.Tensor = torch.tensor([[[[1., 2.]]]])
        keys: torch.Tensor = torch.tensor([[[[3., 4.], [5., 6.]]]])
        expected: torch.Tensor = torch.tensor([[[[11., 17.]]]]) / math.sqrt(2)
        torch.testing.assert_close(attention_scores(queries, keys), expected)

    def test_loss_and_masked_gradient(self) -> None:
        logits: torch.Tensor = torch.zeros(1, 4, 4, requires_grad=True)
        labels: torch.Tensor = torch.tensor([[0, 1, 2, -100]])
        loss: torch.Tensor = next_token_loss(logits, labels)
        self.assertAlmostEqual(loss.item(), math.log(4), places=6)
        loss.backward()
        assert logits.grad is not None
        torch.testing.assert_close(logits.grad[0, 0], torch.tensor([.125, -.375, .125, .125]))
        torch.testing.assert_close(logits.grad[0, 2:], torch.zeros(2, 4))

    def test_all_ignored(self) -> None:
        with self.assertRaises(ValueError):
            next_token_loss(torch.zeros(1, 2, 4), torch.full((1, 2), -100, dtype=torch.long))

    def test_update_reduces_loss(self) -> None:
        loss_before, loss_after = train_one_step()
        self.assertAlmostEqual(loss_before, math.log(4), places=6)
        self.assertLess(loss_after, loss_before)

    def test_reference_ce_shift_invariance(self) -> None:
        logits: torch.Tensor = torch.tensor([[1., 0., -1.]], dtype=torch.float64)
        target_ids: torch.Tensor = torch.tensor([0])
        torch.testing.assert_close(reference_cross_entropy(logits, target_ids),
                                   reference_cross_entropy(logits + 1000, target_ids))
        torch.testing.assert_close(reference_cross_entropy(logits, target_ids),
                                   F.cross_entropy(logits, target_ids))

    def test_reference_ce_invalid_targets(self) -> None:
        for target_id in (-100, -1, 4):
            with self.subTest(target_id=target_id), self.assertRaises(ValueError):
                reference_cross_entropy(torch.zeros(1, 4), torch.tensor([target_id]))

    def test_adamw_invalid_step(self) -> None:
        value: torch.Tensor = torch.zeros(2)
        with self.assertRaises(ValueError):
            adamw_reference_update(value, value, value, value, step=0, learning_rate=.1)


class ModelAndAlignmentTest(unittest.TestCase):
    """共享算法的负例及关键梯度约束。"""

    def test_gqa_invalid_group(self) -> None:
        queries: torch.Tensor = torch.zeros(1, 3, 2, 4)
        keys: torch.Tensor = torch.zeros(1, 2, 2, 4)
        with self.assertRaises(ValueError):
            gqa(queries, keys, keys)

    def test_rope_odd_head_dimension(self) -> None:
        with self.assertRaises(ValueError):
            rope(torch.ones(1, 1, 2, 3), torch.arange(2))

    def test_dpo_rejects_unpaired_batch(self) -> None:
        log_probabilities: torch.Tensor = torch.zeros(3, 2)
        with self.assertRaises(ValueError):
            dpo(log_probabilities, log_probabilities, torch.ones_like(log_probabilities))

    def test_policy_ignores_observation(self) -> None:
        current: torch.Tensor = torch.tensor([[-1., 1000., -1.]], requires_grad=True)
        old: torch.Tensor = torch.full((1, 3), -1.)
        action_mask: torch.Tensor = torch.tensor([[1., 0., 1.]])
        for objective in ("grpo", "cispo"):
            current.grad = None
            loss: torch.Tensor = policy_loss(current, old, old, torch.ones(1), action_mask, objective)
            loss.backward()
            assert current.grad is not None
            self.assertTrue(bool(torch.isfinite(loss)))
            self.assertEqual(current.grad[0, 1].item(), 0.)
        with self.assertRaises(ValueError):
            policy_loss(current, old, old, torch.ones(1), torch.zeros_like(action_mask))

    def test_distillation_invalid_temperature(self) -> None:
        logits: torch.Tensor = torch.zeros(2, 3)
        with self.assertRaises(ValueError):
            distillation_loss(logits, logits, 0.)

    def test_tool_argument_contract(self) -> None:
        self.assertEqual(call_add('{"name":"add","arguments":{"a":2,"b":3}}'), {"result":5})
        with self.assertRaises(ValueError):
            call_add('{"name":"add","arguments":{"a":true,"b":3}}')


if __name__ == "__main__":
    unittest.main()
