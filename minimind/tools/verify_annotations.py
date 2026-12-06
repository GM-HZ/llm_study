"""核对 study/ 注释版与 upstream/ 原版的 Python 源码契约。

流程：读取对应 Python 文件→剔除独立 STUDY 注释行→文本比较→AST 比较。
AST 比较可发现误插入多行字符串等非注释位置的问题。无需 PyTorch。
"""
import ast
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def verify():
    """遍历上游 Python 文件，返回通过校验的文件数；异常立即失败。"""
    count=0
    for original in sorted((ROOT/"upstream").rglob("*.py")):
        rel=original.relative_to(ROOT/"upstream")
        annotated=ROOT/"study"/rel
        if not annotated.is_file():
            raise FileNotFoundError(annotated)
        src=original.read_text(encoding="utf-8")
        dst=annotated.read_text(encoding="utf-8")
        stripped="".join(line for line in dst.splitlines(keepends=True)
                         if not line.lstrip().startswith("# STUDY: "))
        if stripped!=src:
            raise AssertionError(f"non-comment text changed: {rel}")
        if ast.dump(ast.parse(src),include_attributes=False)!=ast.dump(ast.parse(dst),include_attributes=False):
            raise AssertionError(f"AST changed: {rel}")
        count+=1
    return count

if __name__=="__main__":
    print(f"annotation text and AST checks passed: {verify()} Python files")
