# CS336 作业 2 · Systems · 中文学习入口

固定上游版本 `ca8bc81a59b70516f7ebb2da4808daade877c736`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

[题目 PDF](cs336_assignment2_systems.pdf)、[Attention 测试](tests/test_attention.py)、[分布式测试](tests/test_ddp.py)

本次提供学习导航和验收问题。按本作业 `AGENTS.md` 的教学边界，学生源码和测试保持原样。

## 调用链

```text
先定位单设备语义，再比较多 rank 规约、分片和梯度同步要求
```

## 找到可以验证的中间量

把基线输出、梯度、显存和耗时分别记录。仅在对应硬件上报告性能与多进程结果。

通过 Git diff 可核验本分支仅新增此指南。
