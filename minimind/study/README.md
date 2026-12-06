# MiniMind 学习注释版

本目录镜像固定上游版本的全部 Python 入口和 tokenizer/config/requirements/LICENSE。保留上游 Apache-2.0 许可；仅新增 `# STUDY:` 注释，不有意改变算法或默认参数。上游原版在 [../upstream](../upstream/)；独立小实验在 [../examples](../examples/)。

阅读顺序： [24章课程](../README.md) → [架构](../docs/architecture.md) → model/model_minimind.py → dataset/lm_dataset.py → trainer/train_pretrain.py → SFT/LoRA/DPO/RL/Agent/蒸馏 → eval_llm.py/scripts。全局符号与布局见 [张量契约](../docs/tensor-shapes.md)。

注释重点覆盖文件职责、调用链、核心类/函数、关键张量操作、梯度、数值稳定、并行、I/O、边界条件；未声称每个普通赋值或构造函数均有独立长注释。新增注释使用独立前缀，后续以 `python tools/verify_annotations.py` 从 minimind/ 检查去掉注释后的文本及 AST 与原版一致。

此目录可作为真实训练源码选择；本地 [分阶段运行指南](../docs/local-validation.md) 使用隔离工作目录，不直接污染注释版或上游基线。注释不是对上游 bug 的修复；已知风险见训练时序与各章节。
