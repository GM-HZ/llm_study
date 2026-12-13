# RLHF Book 配套源码 · 中文学习入口

固定上游版本 `5748db338e28c6ef674a4b6cc2077890bc681d8d`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

[离线偏好损失](code/direct_alignment/loss.py) 与 [在线策略梯度损失](code/policy_gradients/loss.py)

本次注释范围：[`code/direct_alignment/loss.py`](code/direct_alignment/loss.py)、[`code/policy_gradients/loss.py`](code/policy_gradients/loss.py)。

## 调用链

```text
labels 位移 → 逐 token log-prob → 序列 margin 或 rollout ratio → masked loss
```

## 找到可以验证的中间量

构造一个含 padding 的 chosen/rejected 对，检查每种归约的分母。再对照 GRPO 中旧策略、参考策略和当前策略各自出现在哪里。

源码、Notebook 或章节中的新增注释以 `STUDY:` 标识。主仓库的校验工具按对应类型检查源码等价性。
