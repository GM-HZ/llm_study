# llm.c CPU GPT-2 路径 · 中文学习入口

固定上游版本 `f1e2ace651495b74ae22d45d1723443fd00ecd3a`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

[训练核心](train_gpt2.c)

本次注释范围：[`train_gpt2.c`](train_gpt2.c)。

## 调用链

```text
二进制 checkpoint → 连续参数/激活 → forward → backward → AdamW
```

## 找到可以验证的中间量

在 T=3、C=4、NH=2 的例子中，从 qkv 寻址公式推导单个 head 的偏移与因果访问范围。

源码、Notebook 或章节中的新增注释以 `STUDY:` 标识。主仓库的校验工具按对应类型检查源码等价性。
