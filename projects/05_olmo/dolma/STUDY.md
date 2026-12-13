# Dolma 文本去重 · 中文学习入口

固定上游版本 `669f534823b08d266a8fff01f8a1c916a5a56576`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

[去重 CLI](python/dolma/cli/deduper.py)

本次注释范围：[`python/dolma/cli/deduper.py`](python/dolma/cli/deduper.py)。

## 调用链

```text
输入语料路径和去重单元 → Bloom filter 配置 → 后端去重
```

## 找到可以验证的中间量

用两段相同文档和一段共享 n-gram 的文档写出期望保留策略，并区分 Bloom filter 命中与确定重复。

源码、Notebook 或章节中的新增注释以 `STUDY:` 标识。主仓库的校验工具按对应类型检查源码等价性。
