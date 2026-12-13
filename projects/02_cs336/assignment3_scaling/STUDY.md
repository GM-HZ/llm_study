# CS336 作业 3 · Scaling · 中文学习入口

固定上游版本 `03e9372992e913061b9e78b5cfcb62ad8a87de35`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

[题目 PDF](cs336_assignment3_scaling.pdf)、[API 测试](tests/test_api.py)、[调度器测试](tests/test_scheduler.py)

本次提供学习导航和验收问题。按本作业 `AGENTS.md` 的教学边界，学生源码和测试保持原样。

## 调用链

```text
预算和配置信息 → 作业调度 → 指标 → scaling 分析
```

## 找到可以验证的中间量

拟合前先用模拟小样本核对单位、预算和启动记录。保留主测量值与拟合残差。

通过 Git diff 可核验本分支仅新增此指南。
