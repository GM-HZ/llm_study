"""核对独立上游仓库的学习分支，避免注释补丁混入源码行为改动。"""

import argparse
import ast
from collections import Counter
import json
import re
import subprocess
from pathlib import Path


def git_output(repository: Path, *arguments: str) -> bytes:
    """在指定独立仓库执行只读 Git 查询，失败时保留 Git 的错误。"""
    return subprocess.check_output(["git", "-C", str(repository), *arguments])


def without_study(source: bytes) -> bytes:
    """剔除独立注释行，保留其他行及其换行符。"""
    return b"".join(line for line in source.splitlines(keepends=True) if not line.lstrip().startswith(b"# STUDY: "))


def verify_python(original: bytes, annotated: bytes, filename: str) -> None:
    """检查 AST 并编译源码，捕捉插入字符串体或语法结构的情况。"""
    if ast.dump(ast.parse(original, filename)) != ast.dump(ast.parse(annotated, filename)):
        raise ValueError(f"Python AST 发生变化 {filename}")
    compile(annotated, filename, "exec", dont_inherit=True)


def verify_notebook(original: bytes, annotated: bytes, filename: str) -> None:
    """逐个检查改动的 Python 单元，保留输出、单元位置和 notebook 元数据。"""
    before = json.loads(original)
    after = json.loads(annotated)
    for original_cell, annotated_cell in zip(before["cells"], after["cells"], strict=True):
        if original_cell["source"] == annotated_cell["source"]:
            continue
        if original_cell["cell_type"] != "code" or annotated_cell["cell_type"] != "code":
            raise ValueError(f"Notebook 修改了非代码单元 {filename}")
        original_source: bytes = "".join(original_cell["source"]).encode()
        annotated_source: bytes = "".join(annotated_cell["source"]).encode()
        if without_study(annotated_source) != original_source:
            raise ValueError(f"Notebook 代码行为候选变更 {filename}")
        verify_python(original_source, annotated_source, filename)
        annotated_cell["source"] = original_cell["source"]
    if after != before:
        raise ValueError(f"Notebook 结构、输出或元数据发生变化 {filename}")


def verify_markdown(original: bytes, annotated: bytes, filename: str) -> None:
    """只允许在 Markdown 的 Python 围栏内加入注释，核对受影响代码块。"""
    fences = re.compile(rb"^\x60{3}[^\r\n]*\r?$", re.MULTILINE)
    blocks = re.compile(rb"^\x60{3}(?:python\b|\{\.python\b)[^\r\n]*\r?\n(.*?)^\x60{3}[ \t]*\r?$", re.MULTILINE | re.DOTALL)
    if fences.findall(original) != fences.findall(annotated):
        raise ValueError(f"Markdown 代码围栏改变 {filename}")
    checked_annotations: int = 0
    for old, new in zip(blocks.findall(original), blocks.findall(annotated), strict=True):
        if old != new:
            if without_study(new) != old:
                raise ValueError(f"Markdown Python 代码块发生变化 {filename}")
            verify_python(old, new, filename)
            checked_annotations += len(new.splitlines()) - len(old.splitlines())
    if checked_annotations != len(annotated.splitlines()) - len(original.splitlines()):
        raise ValueError(f"Markdown 注释出现在 Python 围栏之外 {filename}")


def verify_c(repository: Path, original: bytes, annotated: bytes, filename: str) -> None:
    """以相同的路径预处理两个 C 版本，比较进入编译器的文本。"""
    source_dir: Path = (repository / filename).resolve().parent
    command: list[str] = ["cc", "-E", "-P", "-x", "c", "-I", str(source_dir), "-"]
    before: bytes = subprocess.check_output(command, input=original)
    after: bytes = subprocess.check_output(command, input=annotated)
    if before != after:
        raise ValueError(f"C 预处理结果发生变化 {filename}")


def verify_annotations(repository: Path, baseline: str, revision: str) -> Counter[str]:
    """比较两个 Git 快照，只允许新增 STUDY.md 和独立的 STUDY 注释行。

    先要求剥除标记后的字节完全一致，再检查解释器或配置加载器看见的结构。
    两层检查一起防止把貌似注释的内容插入字符串或 YAML 块标量。
    """
    changes: bytes = git_output(repository, "diff", "--no-renames", "--name-status", "-z", baseline, revision)
    change_fields: list[bytes] = changes.rstrip(b"\0").split(b"\0") if changes else []
    counts: Counter[str] = Counter()
    for change, path_bytes in zip(change_fields[::2], change_fields[1::2], strict=True):
        filename: str = path_bytes.decode("utf-8")
        suffix: str = Path(filename).suffix
        if (change, filename) == (b"A", "STUDY.md"):
            counts["学习指南"] += 1
            continue
        if change != b"M" or suffix not in {".py", ".yaml", ".yml", ".ipynb", ".md", ".c"}:
            raise ValueError(f"不属于注释补丁的变更 {change!r} {filename}")
        original_entry: bytes = git_output(repository, "ls-tree", baseline, "--", filename)
        annotated_entry: bytes = git_output(repository, "ls-tree", revision, "--", filename)
        if original_entry.split(b" ", 1)[0] != annotated_entry.split(b" ", 1)[0]:
            raise ValueError(f"文件权限或类型发生变化 {filename}")
        original: bytes = git_output(repository, "show", f"{baseline}:{filename}")
        annotated: bytes = git_output(repository, "show", f"{revision}:{filename}")
        if suffix == ".c":
            # C 的诊断宏会读取 __LINE__。把原有空行用作注释位置并验证行号保持一致。
            stripped: bytes = re.sub(rb"^[ \t]*// STUDY: [^\r\n]*", b"", annotated, flags=re.MULTILINE)
        else:
            stripped = without_study(annotated)
        if suffix != ".ipynb" and stripped != original:
            raise ValueError(f"去掉 STUDY 注释后与上游字节不一致 {filename}")
        if suffix == ".py":
            verify_python(original, annotated, filename)
        elif suffix == ".ipynb":
            verify_notebook(original, annotated, filename)
        elif suffix == ".md":
            verify_markdown(original, annotated, filename)
        elif suffix == ".c":
            verify_c(repository, original, annotated, filename)
        else:
            import yaml

            if yaml.safe_load(original) != yaml.safe_load(annotated):
                raise ValueError(f"YAML 配置值发生变化 {filename}")
        counts[suffix] += 1
    if not counts:
        raise ValueError("未发现已提交的学习指南或源码注释")
    return counts


def main() -> None:
    """从主仓库根目录运行，比较指定的上游 commit 和注释分支。"""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("baseline")
    parser.add_argument("revision", nargs="?", default="HEAD")
    args: argparse.Namespace = parser.parse_args()
    counts: Counter[str] = verify_annotations(args.repository, args.baseline, args.revision)
    print("注释一致性检查通过 " + "，".join(f"{kind} {count} 个" for kind, count in counts.items()))


if __name__ == "__main__":
    main()
