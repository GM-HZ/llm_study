"""第02–24章回归：逐一执行数值/shape/梯度不变量，不依赖外部模型。"""
import unittest
import torch
from examples.course_labs import LABS,run_chapter

class CourseLabsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_chapters(self):
        # 每章单独设置 seed；subTest 失败会明确指向章节。
        for chapter in LABS:
            with self.subTest(chapter=chapter):
                self.assertIsInstance(run_chapter(chapter),dict)

if __name__=="__main__":
    unittest.main()
