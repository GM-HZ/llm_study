# verl PPO/GRPO 数学核心 · 中文学习入口

固定上游版本 `bb7ae42ac4a935d43973ac60b1470db97e08dc49`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

[优势估计和策略损失](verl/trainer/ppo/core_algos.py)

本次注释范围：[`verl/trainer/ppo/core_algos.py`](verl/trainer/ppo/core_algos.py)。

## 调用链

```text
rollout 的 token reward → GAE 或组内 GRPO 优势 → ratio/clip → masked loss
```

## 找到可以验证的中间量

构造两条同组响应，检查掩码为零的位置是否对 loss 有贡献，再对比组内标准化的开关。

源码、Notebook 或章节中的新增注释以 `STUDY:` 标识。主仓库的校验工具按对应类型检查源码等价性。
