"""无需 torch 的真实 trainer 命令构造/fixture 结构检查；不实际启动训练。"""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from tools.run_stage import ROOT,STAGES,command
from tools.fixture_data import write_fixtures

class StagePlanTest(unittest.TestCase):
    def test_commands(self):
        profile=json.loads((ROOT/"configs"/"tiny.json").read_text())
        args=SimpleNamespace(device="cpu",dtype="bfloat16",resume=False,mock_reward=True,reward_model=None,weight="full_sft")
        for stage in STAGES:
            with self.subTest(stage=stage):
                argv,cwd,required=command(stage,Path("/tmp/minimind-study"),profile,args)
                self.assertTrue(argv); self.assertIsInstance(required,list)
                if stage in {"grpo","cispo"}:
                    self.assertEqual(argv[argv.index("--loss_type")+1],stage)
                if stage in {"ppo","grpo","cispo","agent"}:
                    self.assertIn("TEST_ONLY_MOCK",argv)
    def test_fixtures(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td); write_fixtures(path)
            for name in ("pretrain","sft","dpo","rlaif","agent","heldout"):
                self.assertTrue(all(isinstance(json.loads(l),dict) for l in (path/f"{name}.jsonl").read_text().splitlines()))
            with self.assertRaises(FileExistsError):
                write_fixtures(path)

if __name__=="__main__":
    unittest.main()
