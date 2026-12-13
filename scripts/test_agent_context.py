"""从仓库根目录运行，核对 Agent 入口和 MiniMind 的静态约定。

只读本地文件和 Git 索引，无需安装模型依赖。镜像内容另由原有的
study/minimind/tools/verify_annotations.py 验证。教学解释仍需人工审查。
"""

from pathlib import Path
import re
import subprocess
import tomllib
import unittest

ROOT: Path = Path(__file__).resolve().parents[1]
MINIMIND: Path = ROOT / "study/minimind"


class AgentContextTests(unittest.TestCase):
    """用实际路径和依赖声明检查规则所依赖的仓库事实。"""

    def test_instruction_links(self) -> None:
        """检查主仓库指令中的行内相对路径，避免跟进本地第三方克隆。"""
        # Git 索引限定检查范围，不递归扫描虚拟环境或独立仓库。
        paths: bytes = subprocess.check_output(
            ["git", "ls-files", "-z", "*AGENTS.md", "*AGENTS.override.md"], cwd=ROOT
        )
        instructions: list[Path] = [
            ROOT / path.decode()
            for path in paths.split(b"\0")
            if path and not path.startswith((b"books/", b"projects/"))
        ]
        self.assertIn(ROOT / "AGENTS.md", instructions)
        for document in instructions:
            for link in re.findall(
                r"\]\(([^)]+)\)", document.read_text(encoding="utf-8")
            ):
                target: str = link.partition("#")[0]
                if target and "://" not in target:
                    with self.subTest(document=document, target=target):
                        self.assertTrue((document.parent / target).exists())

    def test_study_sources(self) -> None:
        """确保一次普通克隆可获得每个索引入口，目录下不能只留下子模块指针。"""
        index: Path = ROOT / "study/project-annotations/README.md"
        paths: list[str] = re.findall(
            r"^\| `((?:books|projects)/[^`]+)` \|",
            index.read_text(encoding="utf-8"),
            re.M,
        )
        self.assertEqual(len(set(paths)), 27)
        entries: bytes = subprocess.check_output(
            ["git", "ls-files", "--stage", "-z", "--", "books", "projects"], cwd=ROOT
        )
        files: set[str] = set()
        for entry in entries.split(b"\0"):
            if entry:
                self.assertFalse(entry.startswith(b"160000 "), entry)
                files.add(entry.split(b"\t", 1)[1].decode())
        for path in paths:
            with self.subTest(path=path):
                self.assertIn(f"{path}/STUDY.md", files)
                self.assertTrue(
                    any(
                        name.startswith(f"{path}/")
                        and name.endswith(
                            (".py", ".ipynb", ".c", ".tex", ".mdx", ".ts")
                        )
                        for name in files
                    )
                )

    def test_smoke_dependencies(self) -> None:
        """两个安装入口应列出相同的依赖和版本范围，忽略次序与独立注释。"""
        with (MINIMIND / "pyproject.toml").open("rb") as source:
            extra: list[str] = tomllib.load(source)["project"]["optional-dependencies"][
                "smoke"
            ]
        lines: list[str] = (
            (MINIMIND / "requirements-smoke.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        requirements: list[str] = [
            line.strip()
            for line in lines
            if line.strip() and not line.lstrip().startswith("#")
        ]
        self.assertCountEqual(extra, requirements)

    def test_mirror_files(self) -> None:
        """原校验器按上游遍历，额外检查镜像里是否混入新 Python 文件。"""
        upstream: Path = MINIMIND / "upstream"
        mirror: Path = MINIMIND / "study"
        originals: set[Path] = {
            path.relative_to(upstream) for path in upstream.rglob("*.py")
        }
        self.assertTrue(originals)
        self.assertEqual(
            originals, {path.relative_to(mirror) for path in mirror.rglob("*.py")}
        )


if __name__ == "__main__":
    unittest.main()
