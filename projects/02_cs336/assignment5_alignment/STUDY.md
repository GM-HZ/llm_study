# CS336 作业 5 · Alignment · 中文学习入口

固定上游版本 `c2734a26308710949fe13226960a1e8cece94b7e`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

[题目 PDF](cs336_spring2026_assignment5_alignment.pdf)、[DPO 测试](tests/test_dpo.py)、[GRPO 测试](tests/test_grpo.py)

本次提供学习导航和验收问题。按本作业 `AGENTS.md` 的教学边界，学生源码和测试保持原样。

## 调用链

```text
读 handout 的回答 mask、参考策略和组内比较要求，再定位对应测试
```

## 找到可以验证的中间量

先写清 prompt/response mask 和奖励的维度。用全相同奖励和不同回答长度做边界检查。

通过 Git diff 可核验本分支仅新增此指南。
