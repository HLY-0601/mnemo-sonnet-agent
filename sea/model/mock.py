"""sea.model.mock — MockBackend 的导入路径。

MockBackend 本体定义在 sea.model.base 中（与 ModelBackend 接口同文件），
本模块只做转发，保证 `from sea.model.mock import MockBackend` 这一
既有导入路径（sea/model/__init__.py、sea/model/cascade.py、
scripts/cascade_demo.py 均在用）成立。
"""
from .base import MockBackend

__all__ = ["MockBackend"]
