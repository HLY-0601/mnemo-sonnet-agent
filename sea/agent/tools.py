"""工具注册表：Agent 能调用的原子能力。"""
from __future__ import annotations

import os
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..types import MemoryLayer
from ..util import run_isolated, safe_eval

ToolFn = Callable[..., str]
_REGISTRY: Dict[str, Dict[str, Any]] = {}
_LOCAL = threading.local()
DEFAULT_ROOT = "data/workspaces/main"
MAX_FILE_READ_BYTES = 256 * 1024
MAX_FILE_WRITE_CHARS = 1_000_000


def get_workspace_root() -> str:
    return getattr(_LOCAL, "root", DEFAULT_ROOT)


def set_workspace_root(path: str) -> None:
    _LOCAL.root = path


def register_tool(name: str, description: str, args: Dict[str, str], schema_only: bool = False):
    def deco(fn: ToolFn) -> ToolFn:
        _REGISTRY[name] = {"fn": fn, "description": description, "args": dict(args),
                           "schema_only": schema_only}
        return fn
    return deco


def list_tools() -> List[Dict[str, Any]]:
    return [{"name": n, "description": m["description"], "args": dict(m["args"])}
            for n, m in _REGISTRY.items()]


def tools_prompt() -> str:
    return "\n".join(
        f"- {n}({', '.join(m['args'].keys())}): {m['description']}"
        for n, m in _REGISTRY.items())


def run_tool(name: str, **kwargs) -> str:
    """按注册表声明的参数白名单调用工具。

    白名单外的参数（如注入的 root 改工作区根目录）整单拒绝、不执行；
    工具内部的 root 等参数只能由宿主代码直接调用函数时传入。
    """
    if name not in _REGISTRY:
        return f"[错误] 未知工具 {name}。可用工具: {', '.join(_REGISTRY)}"
    allowed = set(_REGISTRY[name]["args"])
    extra = sorted(set(kwargs) - allowed)
    if extra:
        return (f"[错误] 工具 {name} 不允许参数: {', '.join(extra)}"
                f"（允许: {', '.join(sorted(allowed)) or '无'}）")
    try:
        return str(_REGISTRY[name]["fn"](**kwargs))
    except Exception as e:
        return f"[工具异常] {type(e).__name__}: {e}"


@register_tool("calculator", "计算算术表达式，如 (12+8)*3/5", {"expression": "算术表达式"})
def calculator(expression: str) -> str:
    try:
        return str(safe_eval(expression))
    except Exception as e:
        return f"[计算失败] {e}"


@register_tool("python_exec", "【只有用户直接给代码时才用】在受限沙箱中执行 Python 代码片段。"
                "用户说「查查X / 了解X」时用 search，不要自己写 print", {"code": "Python 代码"})
def python_exec(code: str) -> str:
    ok, _, out = run_isolated(code)
    return out.strip() or "(无输出)"


def _resolve_path(path: str, root: Optional[str] = None) -> Tuple[str, str]:
    """把 path 解析为工作区内的真实路径，返回 (绝对路径, 相对路径)。

    realpath 校验（含符号链接）：越界直接抛 ValueError，绝不改道到
    工作区内同名文件。模型回显的工作区前缀（绝对/相对 root）会被剥掉。
    """
    if not isinstance(path, str) or not path.strip():
        raise ValueError("路径不能为空")
    if "\x00" in path:
        raise ValueError("路径含非法字符")
    raw_root = root or get_workspace_root()
    base = os.path.realpath(raw_root)
    p = path.strip().replace("\\", "/")
    prefixes = []
    for cand in (base, str(raw_root), os.path.relpath(base, os.getcwd())):
        c = (cand or "").replace("\\", "/").rstrip("/")
        if c and c not in prefixes:
            prefixes.append(c)
    for _ in range(8):
        hit = False
        for pre in prefixes:
            if p == pre:
                raise ValueError("路径指向工作区根目录本身，不是文件")
            if p.startswith(pre + "/"):
                p, hit = p[len(pre) + 1:], True
                break
        if not hit:
            break
    if not p or p == ".":
        raise ValueError("路径指向工作区根目录本身，不是文件")
    candidate = os.path.realpath(p) if os.path.isabs(p) \
        else os.path.realpath(os.path.join(base, p))
    if candidate == base:
        raise ValueError("路径指向工作区根目录本身，不是文件")
    if os.path.commonpath([candidate, base]) != base:
        raise ValueError(f"路径越界: {path!r} 不在工作区内，已拒绝")
    return candidate, os.path.relpath(candidate, base)


@register_tool("file_write", "把内容写入工作区文件", {"path": "相对路径", "content": "文件内容"})
def file_write(path: str, content: Optional[str] = None, root: Optional[str] = None) -> str:
    try:
        full, rel = _resolve_path(path, root)
    except ValueError as e:
        return f"[错误] {e}"
    if content is None:
        content = f"# {rel}\n\n（由 Agent 创建，内容待补充）\n"
    elif not isinstance(content, str):
        content = str(content)
    if len(content) > MAX_FILE_WRITE_CHARS:
        return f"[错误] 内容过长（{len(content)} 字符，上限 {MAX_FILE_WRITE_CHARS}）"
    if os.path.isdir(full):
        return f"[错误] {rel} 是目录，不能写入"
    try:
        os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(content)
    except OSError as e:
        return f"[错误] 写入失败 {rel}: {e}"
    return f"已写入 {rel}（{len(content)} 字符）"


@register_tool("file_read", "读取工作区文件内容", {"path": "相对路径"})
def file_read(path: str, root: Optional[str] = None) -> str:
    try:
        full, rel = _resolve_path(path, root)
    except ValueError as e:
        return f"[错误] {e}"
    if not os.path.exists(full):
        return f"[错误] 文件不存在: {rel}"
    if not os.path.isfile(full):
        return f"[错误] {rel} 不是普通文件"
    try:
        size = os.path.getsize(full)
        with open(full, "rb") as f:
            data = f.read(MAX_FILE_READ_BYTES + 1)
    except OSError as e:
        return f"[错误] 读取失败 {rel}: {e}"
    text = data[:MAX_FILE_READ_BYTES].decode("utf-8", errors="replace")
    if size > MAX_FILE_READ_BYTES or len(data) > MAX_FILE_READ_BYTES:
        text += (f"\n[文件过大已截断: 共 {size} 字节，"
                 f"只显示前 {MAX_FILE_READ_BYTES} 字节]")
    return text


_KB = {
    "transformer": "Transformer 由 Vaswani 等人在 2017 年提出，核心是自注意力机制。",
    "lora": "LoRA 通过低秩矩阵分解微调，只训练 A/B 两个小矩阵。",
    "react": "ReAct 让模型交替输出思考(Thought)与行动(Action)。",
    "reflexion": "Reflexion 让 Agent 对失败轨迹做语言反思，不改动模型权重。",
    "mem0": "mem0 是面向 Agent 的记忆层，提供跨会话的事实抽取与检索。",
    "graphiti": "Graphiti 构建带双时序边的知识图谱。",
    "voyager": "Voyager 用可执行技能库积累能力。",
}


@register_tool(
    "search",
    "【查外部世界】查百科知识、技术文档、概念含义等**新信息**。"
    "当用户问「什么是X」「查查X」「了解X」时用这个",
    {"query": "检索词"})
def search(query: str) -> str:
    query = str(query or "")
    q = query.lower()
    hits = [v for k, v in _KB.items() if k in q or k in query]
    if not hits:
        hits = [v for v in _KB.values() if any(tok in v for tok in q.split()[:3])]
    return "\n".join(f"- {h}" for h in hits) if hits else "未检索到相关内容"


_GLOBAL_MEMORY = None


def bind_memory(memory) -> None:
    global _GLOBAL_MEMORY
    _GLOBAL_MEMORY = memory


@register_tool(
    "memory_search",
    "【查自己的过去】只在你自己过去的对话记录与经验里翻找。"
    "只有用户说「以前」「记得吗」「上次」时才用；查新知识一律用 search",
    {"query": "检索词"})
def memory_search(query: str, top_k: int = 3) -> str:
    if _GLOBAL_MEMORY is None:
        return "（记忆引擎未绑定）"
    try:
        k = max(1, min(20, int(top_k)))
    except (TypeError, ValueError):
        k = 3
    hits = _GLOBAL_MEMORY.recall(str(query or ""), top_k=k)
    if not hits:
        return "未检索到相关记忆"
    return "\n".join(f"- [{h.item.kind}] {h.item.text[:200]}（相关度 {h.score:.2f}）" for h in hits)


@register_tool("memory_remember", "把重要信息写入长期记忆", {"text": "要记住的内容"})
def memory_remember(text: str) -> str:
    if _GLOBAL_MEMORY is None:
        return "（记忆引擎未绑定）"
    text = str(text or "")
    _GLOBAL_MEMORY.remember(text, layer=MemoryLayer.SEMANTIC, kind="note", salience=0.7)
    return f"已记住：{text[:60]}"


@register_tool("finish", "结束任务并给出最终答案", {"answer": "最终答案"})
def finish(answer: str) -> str:
    return str(answer)
