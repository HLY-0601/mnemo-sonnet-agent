"""统一模型层抽象。"""
from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

Message = Dict[str, str]
MODEL_FAMILY = "Mnemo-Sonnet"
MODEL_TAGLINE = "记忆驱动的自我进化模型（Memory-native Self-evolving Model）"
BASE_VARIANT = "base"
MOCK_VARIANT = "base-mock"


@dataclass
class GenerationConfig:
    temperature: float = 0.2
    max_tokens: int = 512
    stop: List[str] = field(default_factory=list)
    json_mode: bool = False


class ModelBackend(ABC):
    name: str = "backend"

    @abstractmethod
    def generate(self, messages: List[Message],
                 config: Optional[GenerationConfig] = None) -> str:
        ...

    def reload(self, adapter_path: Optional[str]) -> None:
        return None

    @property
    def variant(self) -> str:
        return getattr(self, "_version", self.name)

    @property
    def version(self) -> str:
        return f"{MODEL_FAMILY}/{self.variant}"

    def describe(self) -> str:
        return f"{self.version} [{self.name}] — {MODEL_TAGLINE}"


def extract_json(text: str) -> Dict[str, Any]:
    """从模型输出里提取第一个 JSON **对象**。

    - 非 dict 的合法 JSON（list / str / number / null）明确抛
      ValueError，不把 list 冒充 dict 返回给调用方 .get() 崩掉；
    - 前缀噪声、markdown 代码围栏、多余的 ``}``（旧 depth 计数会
      被打到负数后永远找不到对象）、坏对象里嵌着好对象，都靠
      逐个 ``{`` 位置试 ``raw_decode`` 解决，不再手工数 depth。
    """
    if not isinstance(text, str):
        raise TypeError(f"extract_json 需要 str，得到 {type(text).__name__}")
    s = text.strip()
    if s.startswith("```"):
        # 去掉首行围栏（``` / ```json）和尾围栏，不用 strip("`")
        # 那样会误删正文首尾的反引号。
        s = re.sub(r"^```[A-Za-z0-9_-]*\s*\n?", "", s)
        s = re.sub(r"\n?```\s*$", "", s).strip()
    try:
        obj = json.loads(s)
    except Exception:
        obj = None
        parsed = False
    else:
        parsed = True
    if parsed:
        if isinstance(obj, dict):
            return obj
        raise ValueError(
            f"模型输出是合法 JSON 但不是对象（{type(obj).__name__}）：{s[:200]}")
    decoder = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(s[i:])
        except Exception:
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"无法从模型输出中解析 JSON：{s[:200]}")


# ── 算术表达式提取（cascade 规则层与 mock 共用） ─────────────────────
_NUM = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
_EXPR_RE = re.compile(
    r"(?<![\d.,])\(?\s*-?\s*" + _NUM +
    r"(?:\s*\)?\s*(?:\*\*|[-+*/%])\s*\(?\s*-?\s*" + _NUM + r")*\s*\)?")
_OP_RE = re.compile(r"(?:\d|\))\s*(?:\*\*|[-+*/%])\s*\(?\s*-?\s*(?:\d|\.\d)")
_DATE_RE = re.compile(r"^\d{4}\s*[-/]\s*\d{1,2}\s*[-/]\s*\d{1,2}$")
_YEAR_RANGE_RE = re.compile(r"^(?:19|20)\d\d\s*[-~]\s*(?:19|20)\d\d$")
_FULLWIDTH = str.maketrans("０１２３４５６７８９．，－−", "0123456789.,--")


def _clean_expr(expr: str) -> str:
    expr = expr.strip()
    # 千分位逗号去掉：calculator 的 safe_eval 会把 1,000 解析成元组。
    expr = re.sub(r"(?<=\d),(?=\d)", "", expr)
    # 削掉不配对的尾随右括号 / 开头左括号。
    while expr.endswith(")") and expr.count(")") > expr.count("("):
        expr = expr[:-1].rstrip()
    while expr.startswith("(") and expr.count("(") > expr.count(")"):
        expr = expr[1:].lstrip()
    return expr.strip()


def extract_expression(text: str) -> Optional[str]:
    """从任务原文里抠算术表达式；抠不到返回 None。

    处理：负号（``-5 + 3`` / ``5 * -3``）、千分位（``1,000 + 2``，
    返回时去逗号）、单数字（``计算 5``）、跳年份/日期
    （``2026年计算 100 + 200`` 不把 2026 当表达式，
    ``2026-12-21 计算 5 + 6`` 不把日期当减法）。
    优先取带二元运算符的候选，其次取非日期成分的单数字。
    """
    if not text:
        return None
    s = str(text).translate(_FULLWIDTH)
    cands = []
    for m in _EXPR_RE.finditer(s):
        expr = _clean_expr(m.group(0))
        if not expr or not any(c.isdigit() for c in expr):
            continue
        nxt = s[m.end():m.end() + 1]
        has_op = bool(_OP_RE.search(expr))
        bare = not has_op
        is_year = bool(re.fullmatch(r"(?:19|20)\d\d", expr))
        # 日期成分：裸数字紧跟 年/月/日/号（2026年 / 12月 / 21日）。
        date_part = bare and bool(nxt) and nxt in "年月日号"
        date_like = bool(_DATE_RE.match(expr) or _YEAR_RANGE_RE.match(expr))
        cands.append({"expr": expr, "has_op": has_op, "is_year": is_year,
                      "date_part": date_part, "date_like": date_like,
                      "next": nxt})
    if not cands:
        return None
    # 1) 带运算符的真表达式；日期样候选（2026-12-21）若后面还有
    #    真表达式、或紧跟 日/号，则跳过它。
    for i, c in enumerate(cands):
        if not c["has_op"]:
            continue
        if c["date_like"] and ((c["next"] and c["next"] in "日号年月")
                                or any(o["has_op"] and not o["date_like"]
                                       for o in cands[i + 1:])):
            continue
        return c["expr"]
    # 2) 单数字：跳过日期成分（有其它候选时）。
    for c in cands:
        if not c["date_part"]:
            return c["expr"]
    # 3) 只剩日期成分：年份本身不是表达式；月/日这类单数字可返回。
    for c in cands:
        if not c["is_year"]:
            return c["expr"]
    return None


_CODE_RE = re.compile(
    r"\b(?:print|len|range|sum|list|dict|set|open|sorted|max|min)\s*\("
    r"|\bdef\s+\w+\s*\("
    r"|\bfor\s+\w+\s+in\b"
    r"|\bwhile\s+.+:"
    r"|\b(?:os|sys)(?:\.\w+)+\s*\("
    r"|(?:^|[;：:]\s*)(?:import|from)\s+[\w.]+",
    re.MULTILINE)


def has_code_keyword(text: str) -> bool:
    """文本里是否真的含可执行代码特征。

    只认强特征：``print(`` 等调用、``def f(``、``for x in``、
    ``os.getcwd()`` 这类调用、行首 import。裸的 ``for ``（英文
    search for …）和裸的 ``os.``（查 os.path 是什么）**不算**——
    旧版把它们当硬特征，会劫持正常的 search 任务。
    """
    return bool(text) and bool(_CODE_RE.search(str(text)))


class MockBackend(ModelBackend):
    name = "mock"

    def __init__(self, flaky: Optional[bool] = None):
        self._flaky = flaky if flaky is not None else os.getenv("SEA_MOCK_FLAKY", "0") == "1"
        self._flaky_used = False
        self._version = MOCK_VARIANT

    def _pick_tool(self, task: str) -> Dict[str, Any]:
        t = task.lower()
        file_hit = re.search(r"[\w\-]+(?:\.[\w\-]+)+", task)
        # 顺序要紧：先代码（执行 print(1+1) 含 + 和数字，旧顺序被
        # calculator 抢走），再写文件，再翻记忆，再计算，最后搜索。
        if has_code_keyword(task) or (
                any(k in t for k in ("执行", "运行", "跑")) and "(" in task and ")" in task):
            body = task
            for verb in ("执行代码", "运行代码", "执行", "运行", "跑一下", "跑"):
                if body.startswith(verb):
                    body = body[len(verb):]
                    break
            return {"tool": "python_exec",
                    "args": {"code": body.strip().strip("：: ") or "print(1+1)"}}
        if any(k in t for k in ("写入", "写文件", "保存", "编写", "生成", "文档",
                                "创建", "导出", "新建")) and file_hit:
            path = file_hit.group(0)
            return {"tool": "file_write",
                    "args": {"path": path, "content": f"# {task[:40]}\n"}}
        if any(k in t for k in ("上次", "以前", "之前", "记得", "历史")):
            return {"tool": "memory_search", "args": {"query": task}}
        expr = extract_expression(task)
        if expr and (_OP_RE.search(expr) or any(
                k in t for k in ("计算", "算一算", "等于", "得多少", "求值"))):
            return {"tool": "calculator", "args": {"expression": expr}}
        if any(k in t for k in ("搜索", "查一下", "是什么", "什么是", "查查",
                                "讲讲", "了解", "介绍", "谁是", "search")):
            return {"tool": "search", "args": {"query": task}}
        if any(k in t for k in ("运行", "执行代码", "执行", "python")):
            return {"tool": "python_exec", "args": {"code": "print(1+1)"}}
        return {"tool": "memory_search", "args": {"query": task}}

    @staticmethod
    def _last_observation(messages: List[Message]) -> Optional[str]:
        """从对话里找最后一条观察消息的正文（没有则 None）。

        react.py 在观察之后还会追加一条 STEP_HINT / FINALIZE 提示消息，
        所以观察通常不是最后一条 —— 收尾作答必须回溯到观察本身，
        而不是回显最后那条提示（旧行为导致 mock 驱动的判分恒为 False）。
        """
        for m in reversed(messages):
            if m.get("role") != "user":
                continue
            content = m.get("content") or ""
            for prefix in ("observation:", "观察：", "观察:"):
                if content.startswith(prefix):
                    return content[len(prefix):].strip()
        return None

    def generate(self, messages: List[Message],
                 config: Optional[GenerationConfig] = None) -> str:
        last = (messages[-1].get("content") or "") if messages else ""
        # 首条 user 是原始任务；后面的 user 是观察/提示，
        # 不能拼进来污染工具选择。
        task_text = next((m.get("content") or "" for m in messages
                          if m.get("role") == "user"), last)
        n_assistant = sum(1 for m in messages if m.get("role") == "assistant")
        if ("复盘" in last or "反思" in last) and "失败" in last:
            return json.dumps({"diagnosis": "上一轮直接给出了结论，没有先用工具核实",
                               "lesson": "遇到含数值的问题，必须先调用工具核算",
                               "next_plan": "第一步调用 calculator 核算，第二步作答"},
                              ensure_ascii=False)
        obs = self._last_observation(messages)
        if obs is not None:
            if self._flaky and not self._flaky_used:
                self._flaky_used = True
                return json.dumps({"thought": "我已经知道答案了", "final": "大概是 42"},
                                  ensure_ascii=False)
            return json.dumps({"thought": "工具已返回结果",
                               "final": f"根据工具结果：{obs[:300]}"},
                              ensure_ascii=False)
        if n_assistant >= 1:
            return json.dumps({"thought": "已有足够信息",
                               "final": f"综合已有信息：{last[:160]}"},
                              ensure_ascii=False)
        action = self._pick_tool(task_text)
        return json.dumps({"thought": f"需要先核实信息，调用 {action['tool']}",
                           "action": action}, ensure_ascii=False)
