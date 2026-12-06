"""第01–24章统一回归：课程注册、数值/shape/梯度不变量，不依赖外部模型。"""
import math
import unittest
import torch
from examples.course_labs import (
    LABS, run_chapter, split_heads, attention_scores, next_token_loss, train_one_step,
)

class CourseLabsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_chapter_registry(self):
        # 避免 --all 或 --chapter 意外漏掉第01章或其他章节。
        self.assertEqual(list(LABS), list(range(1, 25)))

    def test_all_chapters(self):
        # 每章单独设置 seed；subTest 失败会明确指向章节。
        for chapter in range(1, 25):
            with self.subTest(chapter=chapter):
                self.assertIsInstance(run_chapter(chapter),dict)


class TensorBasicsTest(unittest.TestCase):
    """用小型确定性样例对照手算结论，而不只检查输出非空。"""

    def test_head_layout(self):
        x = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
        q = split_heads(x, 2)
        self.assertEqual(tuple(q.shape), (1, 2, 3, 4))
        # 第 1 个 token 的第 2 个 head 对应原向量后四个元素。
        torch.testing.assert_close(q[0, 1, 1], x[0, 1, 4:])
        with self.assertRaises(ValueError):
            split_heads(x, 3)

    def test_attention_dot(self):
        # Dh=2；[1,1,1,2] @ [1,1,2,2] -> [1,1,1,2]。
        q = torch.tensor([[[[1., 2.]]]])
        k = torch.tensor([[[[3., 4.], [5., 6.]]]])
        expected = torch.tensor([[[[11., 17.]]]]) / math.sqrt(2)
        torch.testing.assert_close(attention_scores(q, k), expected)

    def test_loss_and_masked_gradient(self):
        # 零 logits -> 每类概率 1/4，两个有效目标的平均 CE=ln(4)。
        logits = torch.zeros(1, 4, 4, requires_grad=True)
        labels = torch.tensor([[0, 1, 2, -100]])
        loss = next_token_loss(logits, labels)
        self.assertAlmostEqual(loss.item(), math.log(4), places=6)
        loss.backward()
        # 两个有效目标，每个位置梯度 (p-one_hot)/2。
        torch.testing.assert_close(logits.grad[0, 0], torch.tensor([.125, -.375, .125, .125]))
        torch.testing.assert_close(logits.grad[0, 2:], torch.zeros(2, 4))

    def test_all_ignored(self):
        with self.assertRaises(ValueError):
            next_token_loss(torch.zeros(1, 2, 4), torch.full((1, 2), -100, dtype=torch.long))

    def test_update_reduces_loss(self):
        before, after = train_one_step()
        self.assertAlmostEqual(before, math.log(4), places=6)
        self.assertLess(after, before)


if __name__=="__main__":
    unittest.main()
