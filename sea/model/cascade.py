"""两阶段级联后端：推理模型负责「想」，协议层负责「写格式」。"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Set

from sea.model.base import (GenerationConfig, Message, ModelBackend,
                            extract_expression, extract_json,
                            has_code_keyword)
from sea.model.numpy_backend import NumpyBackend

_PLANNER_TEMPLATE = """你是一个任务分析器。从下面的工具清单里选出该用的工具，并给出参数。

可用工具（只能用这些名字，不要自己发明）：
{tools}

按这个格式输出，两行：
工具名：<这里填工具名>
参数：<这里填参数值，必须原样抄自用户的任务描述，不要改写、不要翻译>

示例：
用户：什么是Elasticsearch？
工具名：search
参数：Elasticsearch

用户：计算 (17 + 88) * 4 等于多少？
工具名：calculator
参数：(17 + 88) * 4

用户：查查 Zyzzogeton
工具名：search
参数：Zyzzogeton

用户：上次我们是怎么配置 Nginx 的？
工具名：memory_search
参数：Nginx

⚠️ 特别注意这三组容易混淆的工具：
- 「什么是X / 查查X / 了解X」= 查新知识 → search
- 「上次 / 以前 / 记得吗」= 翻自己的历史 → memory_search
- 只有用户原话里**已经写出代码**（如 print(1+1)）→ python_exec
  用户只是提到一个名词、想查它是什么 → 那是 search，不要自己写 print

不要输出 JSON，不要自己计算，不要解释。只要上面两行。"""

_TOOL_HINTS = [
    ("calculator", ("计算", "算", "求值", "等于多少", "得多少", "数值", "加", "减", "乘", "除")),
    ("search", ("什么是", "查", "搜索", "检索", "了解", "讲讲", "介绍", "谁", "查询")),
    ("file_write", ("写入", "写文件", "创建文件", "新建", "导出", "保存", "生成")),
    ("file_read", ("读取", "读文件", "打开", "查看文件", "内容")),
    ("python_exec", ("执行", "运行", "跑", "代码")),
    ("memory_search", ("以前", "之前", "记得", "历史", "经验")),
    ("memory_remember", ("记住", "记下", "保存这条")),
]

_ARG_KEY_OF = {
    "calculator": "expression",
    "search": "query",
    "file_write": "path",
    "file_read": "path",
    "python_exec": "code",
    "memory_search": "query",
    "memory_remember": "text",
    "finish": "answer",
}

KNOWN_TOOLS = frozenset(_ARG_KEY_OF)


def _validate_tools(tools: Optional[List[str]]) -> Optional[List[str]]:
    """白名单校验：未知工具名直接报错，不静默当成「没有这个工具」。"""
    if tools is None:
        return None
    cleaned = []
    for t in tools:
        t = str(t).strip()
        if t and t not in cleaned:
            cleaned.append(t)
    unknown = [t for t in cleaned if t not in KNOWN_TOOLS]
    if unknown:
        raise ValueError(
            f"工具白名单含未知工具 {unknown}（已知: {sorted(KNOWN_TOOLS)}）")
    if not cleaned:
        raise ValueError("工具白名单不能为空列表（不限制请传 None）")
    return cleaned


def planner_prompt(tools: Optional[List[str]] = None) -> str:
    tools = _validate_tools(tools)
    try:
        from sea.agent.tools import list_tools
        items = list_tools()
        if tools:
            items = [t for t in items if t["name"] in set(tools)]
        tools_txt = "\n".join(
            f"- {t['name']}({', '.join(t['args'].keys())}): {t['description']}"
            for t in items)
    except ValueError:
        raise
    except Exception:
        tools_txt = ("- calculator(expression): 计算算术表达式\n"
                    "- search(query): 检索资料\n"
                    "- file_write(path): 写文件\n"
                    "- file_read(path): 读文件\n"
                    "- python_exec(code): 执行 Python 代码")
        if tools:
            keep = [ln for ln in tools_txt.splitlines()
                    if any(ln.startswith(f"- {t}(") for t in tools)]
            tools_txt = "\n".join(keep)
    return _PLANNER_TEMPLATE.format(tools=tools_txt)


_SEARCH_INTENT = ("什么是", "是什么", "查查", "查一下", "搜索", "检索",
                  "了解", "讲讲", "介绍", "怎么用", "用法", "search for",
                  "what is", "how to use")
_EXEC_INTENT = ("执行", "运行", "跑一下", "跑", "execute", "run ")


def _certain_tool(task: str) -> Optional[str]:
    """任务特征**唯一确定**工具时返回工具名，否则 None。

    这是规则层唯一允许「覆盖 planner」的地方，条件极严：
    只看任务本身的**硬特征**，不猜语义、不碰 planner 的输出。

    目前只有一条规则成立：任务里出现真代码（print( / def f( /
    for x in / os.getcwd() 等强特征）→ 执行代码。裸的 ``for ``
    （search for Nginx）和裸的 ``os.``（什么是 os.path）不算，
    且任务带明确搜索意图又无执行意图时不劫持——那是 search。
    """
    if not has_code_keyword(task):
        return None
    t = task.lower()
    if any(k in t for k in _SEARCH_INTENT) and not any(
            k in t for k in _EXEC_INTENT):
        return None
    return "python_exec"


def _looks_like_code(text: str) -> bool:
    """判断文本里是否真的含可执行代码（而不是一个普通名词）。"""
    if has_code_keyword(text):
        return True
    return text.count("(") > 0 and text.count(")") > 0


def _tokenize_for_match(text: str):
    out, buf = [], ""
    for ch in text:
        if ord(ch) < 128 and (ch.isalnum() or ch in "._-"):
            buf += ch
        else:
            if buf:
                out.append(buf)
                buf = ""
            if ord(ch) >= 128 and not ch.isspace():
                out.append(ch)
    if buf:
        out.append(buf)
    return out


def _json_action(plan: str) -> Optional[Dict[str, Any]]:
    """planner 直接给出结构化 action JSON 时返回 action 里的工具名等信息。"""
    try:
        obj = extract_json(plan)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    act = obj.get("action")
    return act if isinstance(act, dict) else None


def _tool_from_json(plan: str) -> Optional[str]:
    """planner 直接给出结构化 action JSON 时，采信它明说的工具名。

    只取「工具名」这一个字段；参数一律不采信 planner 自带的 args，
    仍由 _extract 从任务原文重新抠取 —— 保持「规则层不编造」。
    非 JSON（真实推理模型的自然语言输出）走原路径，行为不变。
    """
    act = _json_action(plan)
    cand = act.get("tool") if act else None
    if isinstance(cand, str) and cand in _ARG_KEY_OF:
        return cand
    return None


def _thought_of(plan: str) -> str:
    """JSON 形态的 plan 取其 thought 字段，自然语言形态则截取原文。"""
    act = _json_action(plan)
    if act is not None:
        try:
            obj = extract_json(plan)
        except Exception:
            obj = {}
        t = obj.get("thought") if isinstance(obj, dict) else None
        if isinstance(t, str) and t.strip():
            return t.strip()
        return "已按 planner 给出的结构化结论执行"
    return plan.strip()


def _param_of(plan: str) -> Optional[str]:
    m = re.search(r"参数\s*[:：]\s*(.+)", plan)
    if not m:
        return None
    return m.group(1).strip().strip("。.、,，\"'“”") or None


_PATH_RE = re.compile(r"[\w.\-]+(?:/[\w.\-]+)*\.\w+|[\w.\-]+/[\w.\-]+")


def _path_of(raw: Optional[str], task: str) -> Optional[str]:
    """file_write/file_read 的 path：整串是任务子串且像路径则用整串，
    否则从参数/任务里抠文件名样 token。"""
    for src in (raw, task):
        if not src:
            continue
        if src is raw and raw in task and (
                _PATH_RE.fullmatch(raw)
                or re.fullmatch(r"[A-Za-z0-9_.\-/]+", raw)):
            return raw
        m = _PATH_RE.search(src)
        if m and m.group(0) in task:
            return m.group(0)
    return None


def _file_content_of(plan: str, task: str, path: str) -> Optional[str]:
    """从任务原文提取 file_write 的 content；提取不到返回 None
    （只给 path，工具层用占位内容，与旧行为一致）。"""
    # planner JSON 自带 content 且能在任务原文里找到 → 采信。
    act = _json_action(plan)
    if act and isinstance(act.get("args"), dict):
        c = act["args"].get("content")
        if isinstance(c, str) and c.strip() and c.strip() in task:
            return c.strip()
    # 「内容是/为：X」到结尾
    m = re.search(r"内容\s*(?:(?:是|为)\s*[:：]?|[:：])\s*(.+)$", task, re.DOTALL)
    if m:
        c = m.group(1).strip().strip("「『“\"'").rstrip("」』”\"'。")
        if c and c != path:
            return c
    # 把「X」写入 path
    m = re.search(r"把\s*[「『“\"'](.+?)[」』”\"']\s*(?:写入|写到|保存到|存入|写进)",
                  task, re.DOTALL)
    if m and m.group(1).strip() and m.group(1).strip() != path:
        return m.group(1).strip()
    # 写入 path：X
    m = re.search(re.escape(path) + r"\s*[:：]\s*(.+)$", task, re.DOTALL)
    if m:
        c = m.group(1).strip().strip("「『“\"'").rstrip("」』”\"'。")
        if c:
            return c
    # 任务里唯一的引号串（且不是 path 本身）
    quoted = [q.strip() for q in
              re.findall(r"[「『“\"']([^「『“”」』\"']{1,500})[」』”\"']", task)]
    quoted = [q for q in quoted if q and q != path]
    if len(quoted) == 1:
        return quoted[0]
    return None


class CascadeBackend(ModelBackend):
    name = "cascade"

    def __init__(self, planner: ModelBackend, formatter: Optional[ModelBackend] = None,
                 verbose: bool = False, tools: Optional[List[str]] = None):
        self.planner = planner
        self.tools = _validate_tools(tools)
        self.formatter = formatter
        self.verbose = verbose
        self.model_name_or_path = f"cascade({planner.name}+{formatter.name if formatter else 'rule'})"
        self._version = "cascade"
        self.last_plan = ""
        self.last_source = ""

    @property
    def _allowed(self) -> Optional[Set[str]]:
        return set(self.tools) if self.tools else None

    @staticmethod
    def _extract(plan: str, task: str,
                 allowed: Optional[Set[str]] = None) -> Optional[Dict[str, Any]]:
        tool = _tool_from_json(plan)
        if tool is None:
            m_tool = re.search(r"工具名\s*[:：]\s*([A-Za-z_]\w*)", plan)
            tool = m_tool.group(1) if m_tool else None
            if tool is not None and tool not in _ARG_KEY_OF:
                tool = None

        if tool is None:
            for name in _ARG_KEY_OF:
                if re.search(rf"\b{name}\b", plan):
                    tool = name
                    break

        if tool is None:
            for name, kws in _TOOL_HINTS:
                if any(k in plan for k in kws):
                    tool = name
                    break

        if tool is None:
            return None
        if allowed is not None and tool not in allowed:
            return None

        arg_key = _ARG_KEY_OF[tool]
        raw = _param_of(plan)

        if tool == "calculator":
            if has_code_keyword(task):
                return None
            # planner 参数整串是任务子串且像表达式 → 优先用它
            # （任务里有多个数字/表达式时，planner 指的那个才对）。
            if raw and raw in task and re.fullmatch(
                    r"[\d\s+\-*/().,%eE]+", raw) and any(c.isdigit() for c in raw):
                expr = extract_expression(raw)
                if expr:
                    return {"tool": tool, "args": {arg_key: expr}}
            expr = extract_expression(task)
            if not expr:
                return None
            return {"tool": tool, "args": {arg_key: expr}}

        if tool == "python_exec":
            if not _looks_like_code(task):
                return None
            body = task
            for verb in ("执行代码", "运行代码", "执行", "运行", "跑一下", "跑"):
                if body.startswith(verb):
                    body = body[len(verb):]
                    break
            body = body.strip().strip("：: ")
            if not body or not _looks_like_code(body):
                return None
            return {"tool": tool, "args": {arg_key: body}}

        if tool in ("file_write", "file_read"):
            path = _path_of(raw, task)
            if not path:
                return None
            args = {arg_key: path}
            if tool == "file_write":
                content = _file_content_of(plan, task, path)
                if content is not None:
                    args["content"] = content
            return {"tool": tool, "args": args}

        # 通用参数：整串子串优先——planner 参数原样出现在任务里
        # 就用整串（"New York" / "Elasticsearch 集群"），不要
        # 先切 token 再挑最长碎片把参数砍半。
        if raw:
            if raw in task:
                return {"tool": tool, "args": {arg_key: raw}}
            words = _tokenize_for_match(task)
            if raw in words:
                return {"tool": tool, "args": {arg_key: raw}}
            for w in sorted(words, key=len, reverse=True):
                if w in raw and len(w) > 1:
                    return {"tool": tool, "args": {arg_key: w}}

        words = _tokenize_for_match(task)
        cands = re.findall(r'["\'“"]([^"\'“”]{1,120})["\'“”]', plan)
        # planner JSON 自带的字符串值（thought / args 里的整串 query）
        # 不采信——参数必须从任务原文重新抠，不能把 planner 的
        # 整句回声当参数。自然语言 plan 里的引号短语则保留。
        if _json_action(plan) is not None:
            try:
                obj = extract_json(plan)
            except Exception:
                obj = {}

            def _strings(o):
                if isinstance(o, str):
                    yield o
                elif isinstance(o, dict):
                    for v in o.values():
                        yield from _strings(v)
                elif isinstance(o, list):
                    for v in o:
                        yield from _strings(v)

            banned = set(_strings(obj))
            cands = [c for c in cands if c not in banned]
        cands += re.findall(r"[A-Za-z_][\w.\-]*", plan)
        cands += re.findall(r"[\u4e00-\u9fa5]{2,8}", plan)
        best = ""
        for c in cands:
            c = c.strip()
            if c in _ARG_KEY_OF or c in ("thought", "action", "final", "args"):
                continue
            # 子串命中即可（短语参数），不必恰好是一个 token。
            if len(c) > len(best) and (c in task or c in words):
                best = c
        if not best:
            return None
        return {"tool": tool, "args": {arg_key: best}}

    def generate(self, messages: List[Message],
                 config: Optional[GenerationConfig] = None) -> str:
        task = self._task_of(messages)
        if not task:
            return "{}"

        # 已有观察结果 → 收尾作答，不重复发同一个 action
        # （旧版无视历史，ReAct 里会把同一工具调用到步数耗尽）。
        obs = self._last_observation(messages)
        if obs is not None:
            self.last_source = "observation_final"
            return json.dumps(
                {"thought": "工具已返回结果",
                 "final": f"根据工具结果：{obs[:300]}"},
                ensure_ascii=False)

        plan = self._call_planner(task)
        self.last_plan = plan
        if self.verbose:
            print(f"[cascade] 阶段1 推理:\n{plan[:400]}")

        # 阶段2a：确定性纠正 —— 任务硬特征唯一确定工具时，覆盖 planner
        # （但不覆盖白名单：白名单不许的工具照样不许）。
        certain = _certain_tool(task)
        if certain is not None and (self._allowed is None
                                    or certain in self._allowed):
            hit2 = self._extract(f"工具名：{certain}", task,
                                 allowed=self._allowed)
            if hit2:
                self.last_source = "rule_certain"
                if self.verbose:
                    print(f"[cascade] 确定性纠正: planner 说 "
                          f"{self._tool_in(plan)} → 按任务硬特征改为 {certain}")
                return json.dumps(
                    {"thought": f"任务含代码特征，规则层判定为 {certain}"
                                f"（planner 原判 {self._tool_in(plan)}）",
                     "action": {"tool": certain, "args": hit2["args"]}},
                    ensure_ascii=False)

        # 阶段2b：规则提取（忠于输入，零幻觉）
        hit = self._extract(plan, task, allowed=self._allowed)
        if hit:
            self.last_source = "rule"
            out = json.dumps(
                {"thought": _thought_of(plan)[:120] or "已分析任务",
                 "action": {"tool": hit["tool"], "args": hit["args"]}},
                ensure_ascii=False)
            if self.verbose:
                print(f"[cascade] 阶段2 规则提取 → {out}")
            return out

        if self.formatter is not None:
            try:
                out = self.formatter.generate(messages, config)
                if self._allowed is not None and not self._formatter_ok(out):
                    if self.verbose:
                        print(f"[cascade] formatter 输出不在白名单内，弃用: {out[:120]}")
                else:
                    self.last_source = "formatter"
                    if self.verbose:
                        print(f"[cascade] 阶段2 回退 formatter → {out}")
                    return out
            except Exception as e:
                if self.verbose:
                    print(f"[cascade] formatter 失败: {e}")

        self.last_source = "fallback"
        return json.dumps({"thought": "无法从分析中提取工具调用",
                           "final": ""}, ensure_ascii=False)

    def _formatter_ok(self, out: str) -> bool:
        """formatter 输出的 action 工具必须在白名单内（final 放行）。"""
        try:
            obj = extract_json(out)
        except Exception:
            return False
        act = obj.get("action")
        if not isinstance(act, dict):
            return "final" in obj
        return act.get("tool") in (self._allowed or set())

    def _call_planner(self, task: str) -> str:
        msgs = [{"role": "system", "content": planner_prompt(self.tools)},
                {"role": "user", "content": task}]
        cfg = GenerationConfig(temperature=0.2, max_tokens=512)
        last = None
        for call in (lambda: self.planner.generate(msgs, config=cfg),
                     lambda: self.planner.generate(msgs)):
            try:
                out = call()
                if out and out.strip():
                    return out
                last = "返回空"
            except TypeError as e:
                last = e
                continue
            except Exception as e:
                self.last_source = "planner_error"
                if self.verbose:
                    print(f"[cascade] planner 故障: {type(e).__name__}: {e}")
                return ""
        self.last_source = "planner_error"
        if self.verbose:
            print(f"[cascade] planner 无有效输出: {last}")
        return ""

    @staticmethod
    def _tool_in(plan: str) -> str:
        m = re.search(r"工具名\s*[:：]\s*([A-Za-z_]\w*)", plan)
        return m.group(1) if m else "?"

    @staticmethod
    def _task_of(messages: List[Message]) -> str:
        users = [m.get("content") or "" for m in messages
                 if m.get("role") == "user"]
        if not users:
            return ""
        task = users[0]
        for marker in ("（上一轮失败", "\n你的子任务", "\n总体目标"):
            if marker in task:
                task = task.split(marker)[0]
        return task.strip()

    @staticmethod
    def _last_observation(messages: List[Message]) -> Optional[str]:
        for m in reversed(messages or []):
            if m.get("role") != "user":
                continue
            content = m.get("content") or ""
            for prefix in ("observation:", "观察：", "观察:"):
                if content.startswith(prefix):
                    return content[len(prefix):].strip()
        return None

    def describe(self) -> str:
        f = self.formatter.describe() if self.formatter else "（无，纯规则）"
        return f"Cascade: planner={self.planner.describe()} | 协议层={f}"


def build_cascade(planner_kind: str = "mock", api_model: str = "deepseek-chat",
                  formatter_path: str = "models/mnemo_sonnet_evo5.npz",
                  verbose: bool = False,
                  tools: Optional[List[str]] = None) -> CascadeBackend:
    kind = (planner_kind or "mock").strip().lower()
    if kind == "api":
        from sea.model.api import APIBackend
        planner = APIBackend(model=api_model)
    elif kind in ("local", "hf"):
        from sea.model.local import HFBackend
        planner = HFBackend(os.path.expanduser(api_model))
    elif kind == "mock":
        from sea.model.mock import MockBackend
        planner = MockBackend()
    else:
        raise ValueError(
            f"未知 planner_kind: {planner_kind!r}（可选: api / local / mock）；"
            "不静默降级为 mock")
    formatter = None
    if formatter_path:
        formatter_path = os.path.expanduser(formatter_path)
        try:
            formatter = NumpyBackend(formatter_path, constrained=True)
        except Exception as e:
            print(f"⚠️ 协议层加载失败，退化为纯规则: {e}")
    return CascadeBackend(planner=planner, formatter=formatter,
                          verbose=verbose, tools=tools)
