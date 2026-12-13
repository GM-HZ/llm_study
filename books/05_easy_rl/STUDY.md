# EasyRL · 中文学习入口

固定上游版本 `e40ddcf777d46a37b67f7cd0dec26c9b5f3d4494`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

[DQN Notebook](notebooks/DQN.ipynb)

本次注释范围：[`notebooks/DQN.ipynb`](notebooks/DQN.ipynb)。

## 调用链

```text
环境转移 → ReplayBuffer → policy_net 对所选动作估值 → target_net 构造目标 → 更新
```

## 找到可以验证的中间量

取相同的奖励和下一状态，给 done 分别设 0 和 1，比较目标值；观察对应 cell 的 detach。

源码、Notebook 或章节中的新增注释以 `STUDY:` 标识。主仓库的校验工具按对应类型检查源码等价性。
