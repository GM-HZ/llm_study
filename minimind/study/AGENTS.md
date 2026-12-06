# study/ 注释镜像规则

继承 ../AGENTS.md。此目录保留上游执行语义，只添加独立的 `# STUDY:` 解释行。不得在本目录混入优化或行为修改；研究变更在 examples/ 或明确记录的实验分支实现。更新注释前核查实际符号、shape、公式、dtype、mask、梯度及边界。修改后从 minimind/ 执行 `python tools/verify_annotations.py`，验证文本和 AST；保留原始许可及上游版本。外部权重和训练数据不得提交。
