"""本地真实 PPO/GRPO/Agent trainer 的测试专用奖励模型注入器。

不修改 study/upstream 源码。使用 runpy 启动明确允许的 trainer；只将
LMForRewardModel 替换为固定规则 scorer，避免下载外部 reward checkpoint。
验证算法链路而非训练质量；真实训练请使用可信本地 reward 模型。
"""
import re
import runpy
from pathlib import Path
import sys

ALLOWED={"train_ppo.py","train_grpo.py","train_agent.py"}

class MockRewardModel:
    """测试用标量 reward：含简单数字5加分，有非空回答加少量分。

    接受与 LMForRewardModel 相同构造参数；不持有模型、GPU 或网络资源。
    不适用于真实奖励建模，不能证明模型能力提高。
    """
    def __init__(self,*args,**kwargs):
        pass
    def get_score(self,messages,answer):
        text=str(answer)
        return float(bool(re.search(r"\b5\b",text)))+.1*float(bool(text.strip()))

def main():
    script=Path(sys.argv[1]).resolve()
    if script.name not in ALLOWED or script.parent!=Path.cwd().resolve():
        raise ValueError("run only an allowed trainer in the workspace trainer directory")
    sys.path.insert(0,str(script.parent.parent))
    import trainer.trainer_utils as utils
    utils.LMForRewardModel=MockRewardModel
    sys.argv=[str(script),*sys.argv[2:]]
    print("TEST ONLY: deterministic mock reward, not a learned reward model",flush=True)
    runpy.run_path(str(script),run_name="__main__")

if __name__=="__main__":
    main()
