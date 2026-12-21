"""工作区隔离。

安全边界：
- ``path(name)`` 只允许落在 root 之内：绝对路径、``..`` 逃逸、
  以及经符号链接跳出 root 的路径一律拒绝（抛 ValueError），
  不做「悄悄改名落回 root」的兜底——调用方必须知道自己写错了。
- root 本身若是危险目录（文件系统根、用户 home、当前工作目录、
  系统目录等）直接拒绝，尤其 ``clean=True`` 会 rmtree 整个 root，
  绝不能让它指向这些位置。
"""
from __future__ import annotations

import os
import shutil

# 无论 clean 与否都不允许当工作区 root 的系统目录（其本身）。
_DANGEROUS_ROOTS = {
    "/", "/bin", "/boot", "/dev", "/etc", "/home", "/lib", "/lib64",
    "/opt", "/proc", "/root", "/sbin", "/sys", "/usr", "/var",
    "/System", "/Library", "/Applications",
}


def _is_dangerous_root(resolved: str) -> bool:
    if resolved in _DANGEROUS_ROOTS:
        return True
    home = os.path.realpath(os.path.expanduser("~"))
    cwd = os.path.realpath(os.getcwd())
    # home / 当前工作目录（项目根）本身不行：clean 会整目录删掉；
    # 它们的祖先目录同样危险。
    for protected in (home, cwd):
        if resolved == protected or protected.startswith(resolved + os.sep):
            return True
    return False


class Workspace:
    def __init__(self, root: str = "data/workspaces", clean: bool = False):
        if not root or not str(root).strip():
            raise ValueError("workspace root 不能为空")
        resolved = os.path.realpath(os.path.expanduser(str(root)))
        if _is_dangerous_root(resolved):
            raise ValueError(
                f"拒绝把危险目录当作 workspace root: {resolved}"
                "（文件系统根 / home / 当前目录 / 系统目录均不允许，"
                "clean 时会整目录删除）")
        self.root = resolved
        if clean and os.path.exists(self.root):
            # 删之前再校验一次（防构造期间 cwd 变化等情况）。
            if _is_dangerous_root(os.path.realpath(self.root)):
                raise ValueError(f"拒绝清理危险目录: {self.root}")
            shutil.rmtree(self.root)
        os.makedirs(self.root, exist_ok=True)

    def path(self, name: str) -> str:
        """返回 root 内 name 对应的目录（不存在则创建）。

        name 必须是相对路径且解析后仍在 root 之内；绝对路径、
        ``..`` 逃逸、符号链接逃逸一律抛 ValueError。
        """
        if not name or not str(name).strip():
            raise ValueError("workspace 子路径不能为空")
        raw = str(name).strip()
        if os.path.isabs(os.path.expanduser(raw)):
            raise ValueError(f"workspace 子路径不允许绝对路径: {name!r}")
        # realpath 同时折叠 .. 并解析已存在的符号链接。
        target = os.path.realpath(os.path.join(self.root, raw))
        if target == self.root:
            raise ValueError(f"workspace 子路径不能就是 root 本身: {name!r}")
        if not target.startswith(self.root + os.sep):
            raise ValueError(
                f"workspace 子路径逃逸出 root: {name!r} -> {target}（root={self.root}）")
        os.makedirs(target, exist_ok=True)
        # 创建后再验一次：中间段若被换成符号链接，realpath 可能已跳出去。
        real = os.path.realpath(target)
        if not real.startswith(self.root + os.sep):
            raise ValueError(
                f"workspace 子路径经符号链接逃逸出 root: {name!r} -> {real}")
        return target
