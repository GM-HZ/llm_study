# 第三方项目中文注释分支

`projects/` 中的仓库是独立克隆。本目录保存学习分支相对固定上游的文本补丁，以及源码一致性检查。每份补丁增加 `STUDY.md`（学习入口、源码地图和调用链）以及源码中的 `# STUDY:` 注释。上游文件的许可保留在各自仓库。

| 本地目录 | 固定上游 commit | 本地学习 commit | 可恢复补丁 |
|---|---|---|---|
| `projects/01_minimind` | `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98` | `2b630f0` | [minimind.patch](minimind.patch) |
| `projects/03_nanochat` | `92d63d4e8bb4df75c3b71618f31ddde2378b2bcd` | `f641fc8` | [nanochat.patch](nanochat.patch) |
| `projects/04_smollm` | `438be18dae658a638f3a6976fdf5190bb6d68619` | `5e6b950` | [smollm-text.patch](smollm-text.patch) |

## 重克隆后恢复

确保独立仓库的工作区干净。从主仓库根目录运行以下命令。示例是 MiniMind，其他两个项目替换表中的目录、基线和补丁文件名。已有 `codex/study-annotations` 时可以直接切换过去，跳过应用补丁。

```bash
repo=projects/01_minimind
base=96de8920ad12d888fb5c1c8ab4a42065f4c2ed98
patch_file="$PWD/study/project-annotations/minimind.patch"

# 浅克隆缺少固定版本时获取该版本。
git -C "$repo" cat-file -e "$base^{commit}" || \
  git -C "$repo" fetch --depth 1 origin "$base"

git -C "$repo" switch -c codex/study-annotations "$base"
git -C "$repo" apply --index --whitespace=error "$patch_file"
git -C "$repo" commit -m "docs: restore Chinese study annotations"
.venv/bin/python study/project-annotations/verify_annotations.py "$repo" "$base"
```

恢复目标是同样的 Git 文件树。重新提交使用本机作者与时间，因此会生成新的 commit ID。三个补丁均已在临时 Git 索引中从固定基线应用，并核对结果与本地学习分支的 tree ID 一致。

## 验证记录

2026-12-12，Apple Silicon macOS，Python 3.11.15，PyTorch 2.15.0，CPU。拓展测试依赖安装在临时目录，项目依赖仍按各自上游配置。

| 项目 | 静态一致性 | 原版与注释版的运行对照 |
|---|---|---|
| MiniMind | 22 个 Python 文件去标记字节相同、AST 相同、编译通过 | 使用主仓库 `study/minimind/examples/minimind_smoke.py` 的 `check_model`，对照固定上游和注释分支。FP32 dense loss、MoE aux loss 相同，原有 backward、更新、因果性、KV cache、greedy 和 checkpoint 回读检查均通过。 |
| nanochat | 36 个 Python 文件去标记字节相同、AST 相同、编译通过 | 两版本分别执行 `python -m pytest -q tests/test_engine.py tests/test_attention_fallback.py`，均 13 通过、10 跳过。另以 seed 42 对照小型 GQA GPT 的 loss、梯度字节摘要与 prefill/decode 输出。该验证用根 PyTorch 2.15.0，项目固定的 2.9.1 未实测。 |
| SmolLM 文本 | 22 个 Python 文件通过文本、AST 和编译检查；21 个训练 YAML 通过文本和解析值检查 | 对照同版本 `text/evaluation/smollm2/math_utils.py` 的四个固定输入，覆盖 boxed 答案、千位分隔、GSM8K 参考答案和分数格式规范化。 |

完整训练、GPU kernel、多卡通信及 SmolLM 的外部训练和评测框架未运行。SmolLM 视觉链路未纳入本补丁。注释增加的行会改变 traceback 的行号。
