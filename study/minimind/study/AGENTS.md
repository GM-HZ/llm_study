# study/ 注释镜像规则

继承 ../AGENTS.md。此目录保留上游执行语义，只添加独立的 `# STUDY:` 解释行。不得在本目录混入优化或行为修改；研究变更在 examples/ 或明确记录的实验分支实现。更新注释前核查实际符号、shape、公式、dtype、mask、梯度及边界。修改后从 minimind/ 执行 `python tools/verify_annotations.py`，验证文本和 AST；保留原始许可及上游版本。外部权重和训练数据不得提交。

类型与命名规范的特殊边界：本目录是可逆的注释镜像，保留上游既有简写和未标注签名，不增加 Python 类型注解或修改变量名称；在 STUDY 注释中明确输入/输出类型、张量契约及原名称的完整语义。正式 typed 改写在独立实现或明确实验分支完成，须保持来源、许可并进行等价性验证。

设备兼容边界：原版设备选择、torch.cuda/AMP、NCCL 及其他后端行为均保留。新增 STUDY 注释可解释 CPU/MPS/CUDA/ROCm 的真实差异与限制，但不得通过添加 .to(device)、改 autocast、重命名或 fallback 改变行为。适配在自主代码/独立改写中实施；参考 [全局硬件规范](../../../docs/standards/hardware-compatibility.md) 和 [MiniMind 设备矩阵](../docs/hardware-support.md)。
