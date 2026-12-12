"""核对独立上游仓库的学习分支，避免注释补丁混入源码行为改动。"""

import argparse
import ast
import subprocess
from pathlib import Path


def git_output(repository: Path, *arguments: str) -> bytes:
    """在指定独立仓库执行只读 Git 查询，失败时保留 Git 的错误。"""
    return subprocess.check_output(["git", "-C", str(repository), *arguments])


def verify_annotations(repository: Path, baseline: str, revision: str) -> tuple[int, int]:
    """比较两个 Git 快照，只允许新增 STUDY.md 和独立的 STUDY 注释行。

    先要求剥除标记后的字节完全一致，再检查解释器或配置加载器看见的结构。
    两层检查一起防止把貌似注释的内容插入字符串或 YAML 块标量。
    """
    changes: bytes = git_output(repository, "diff", "--no-renames", "--name-status", "-z", baseline, revision)
    change_fields: list[bytes] = changes.rstrip(b"\0").split(b"\0") if changes else []
    source_count: int = 0
    config_count: int = 0
    for change, path_bytes in zip(change_fields[::2], change_fields[1::2], strict=True):
        filename: str = path_bytes.decode("utf-8")
        suffix: str = Path(filename).suffix
        if (change, filename) == (b"A", "STUDY.md"):
            continue
        if change != b"M" or suffix not in {".py", ".yaml", ".yml"}:
            raise ValueError(f"不属于注释补丁的变更 {change!r} {filename}")
        original_entry: bytes = git_output(repository, "ls-tree", baseline, "--", filename)
        annotated_entry: bytes = git_output(repository, "ls-tree", revision, "--", filename)
        if original_entry.split(b" ", 1)[0] != annotated_entry.split(b" ", 1)[0]:
            raise ValueError(f"文件权限或类型发生变化 {filename}")
        original: bytes = git_output(repository, "show", f"{baseline}:{filename}")
        annotated: bytes = git_output(repository, "show", f"{revision}:{filename}")
        stripped: bytes = b"".join(
            line for line in annotated.splitlines(keepends=True)
            if not line.lstrip().startswith(b"# STUDY: ")
        )
        if stripped != original:
            raise ValueError(f"去掉 STUDY 注释后与上游字节不一致 {filename}")
        if suffix == ".py":
            if ast.dump(ast.parse(original, filename)) != ast.dump(ast.parse(annotated, filename)):
                raise ValueError(f"Python AST 发生变化 {filename}")
            compile(annotated, filename, "exec", dont_inherit=True)
            source_count += 1
        else:
            import yaml

            if yaml.safe_load(original) != yaml.safe_load(annotated):
                raise ValueError(f"YAML 配置值发生变化 {filename}")
            config_count += 1
    if source_count + config_count == 0:
        raise ValueError("未发现已提交的源码注释")
    return source_count, config_count


def main() -> None:
    """从主仓库根目录运行，比较指定的上游 commit 和注释分支。"""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("baseline")
    parser.add_argument("revision", nargs="?", default="HEAD")
    args: argparse.Namespace = parser.parse_args()
    source_count, config_count = verify_annotations(args.repository, args.baseline, args.revision)
    print(f"注释一致性检查通过，Python {source_count} 个，YAML {config_count} 个")


if __name__ == "__main__":
    main()
