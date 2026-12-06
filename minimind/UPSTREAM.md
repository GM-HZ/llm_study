# 上游基线与许可证

- 项目：[jingyaogong/minimind](https://github.com/jingyaogong/minimind)
- 分支：master
- 固定 commit：[`96de8920ad12d888fb5c1c8ab4a42065f4c2ed98`](https://github.com/jingyaogong/minimind/tree/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98)
- 上游 commit 日期：2026-11-26（UTC）
- 固定 Git tree：`408851142696db22acda37f779e13784fde9f94d`
- 许可证：[Apache-2.0](upstream/LICENSE)（保留上游原文）
- 导入方式：将此版本的 31 个非 images/ 文件保留在 `upstream/`，保留原始内容与文件 mode；每个文本文件的 Git blob SHA 与上游校验一致。未导入 images/ 下二进制图片、GIF，不含 Git 历史、权重或训练语料。上游 README 中引用的本地图片因此可能不显示，完整图文请访问固定 commit。
- 上游源码未作算法修改。本仓库的独立教学代码位于 examples/，教程位于 docs/，实验记录位于 experiments/。后续如移植或注释改写应明确标注修改并保留版权和许可证。
- 版本选择以检索时 master 为基线，不自动随上游更新。本文不保证上游所有训练脚本均已运行或所有硬件兼容。

## 可独立核验

在能访问 GitHub 的本地环境克隆上述上游并 checkout 固定 commit；对每个导入的相对路径比较 `git hash-object` 与 `git ls-tree` 的 blob SHA。学习文档所指的类/函数均以该固定版本为准。

## 学习注释镜像

本轮建立 study/，镜像全部22个 Python 文件（含两个空 __init__.py）及运行所需 tokenizer/config/requirements/LICENSE，增加独立 STUDY 注释。原始 upstream/ 不变。注释版去标记行文本与上游逐文件对照；本地使用 tools/verify_annotations.py 额外验证 AST。行为变化或优化应通过独立实验分支记录，不得混入注释镜像。
