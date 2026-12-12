# 可逆注释镜像

只添加独立的 `# STUDY: ` 注释行（冒号后有空格）。解释原名、输入输出、形状与公式、mask、dtype、梯度和边界。不得改类型、命名、布局、设备选择、AMP 或通信行为。后端限制见[设备矩阵](../docs/hardware-support.md)。

修改后在 `study/minimind/` 运行 `python tools/verify_annotations.py`，剥离注释后的 Python 文本及抽象语法树（AST）须与 upstream 一致。核对新增注释的技术含义，脚本只检查源码一致性。
