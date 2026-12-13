# CS336 作业 1 · Basics · 中文学习入口

固定上游版本 `a158843b20107949f1a8d7df1b05cd33b9166712`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

[题目 PDF](cs336_assignment1_basics.pdf)、[Tokenizer 测试](tests/test_tokenizer.py)、[模型测试](tests/test_model.py)

本次提供学习导航和验收问题。按本作业 `AGENTS.md` 的教学边界，学生源码和测试保持原样。

## 调用链

```text
先按 handout 阅读 tokenizer 与模型边界，再用参考测试理解输入、输出、shape 和误差容差
```

## 找到可以验证的中间量

自行检查一个短文本 round-trip、一组 causal mask 和一次参数更新。先描述每个不变量，再写实现。

通过 Git diff 可核验本分支仅新增此指南。
