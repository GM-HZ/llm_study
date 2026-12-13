# DataTrove MinHash 去重 · 中文学习入口

固定上游版本 `9c0691e8a4f7f394046075fcb287875725cd6580`。依赖、设备和运行入口参见本仓库上游 README、题目 PDF 或对应章节。

## 阅读入口

[MinHash pipeline](src/datatrove/pipeline/dedup/minhash.py)

本次注释范围：[`src/datatrove/pipeline/dedup/minhash.py`](src/datatrove/pipeline/dedup/minhash.py)。

## 调用链

```text
文档 → shingle/签名 → 同桶候选对 → 连通分量 → 去重输出
```

## 找到可以验证的中间量

用三篇文档组成 A-B、B-C 两条候选边，跟踪连通分量和移除记录如何回到原分片位置。

源码、Notebook 或章节中的新增注释以 `STUDY:` 标识。主仓库的校验工具按对应类型检查源码等价性。
