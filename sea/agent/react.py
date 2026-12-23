"""ReAct Agent：思考 → 行动 → 观察 → 反思（Reflexion）→ 复盘沉淀。"""
from __future__ import annotations
import inspect, json, math, os, re, shutil, sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from ..model.base import GenerationConfig, extract_json
from ..types import EventType, MemoryLayer, Trajectory, new_id
from ..util import truncate
from . import prompts
from .tools import bind_memory, get_workspace_root, run_tool, tools_prompt

# 数字提取：带负号（且负号不紧贴前一个数字，避免把 3-5 的减号当负号）、
# 千分位、小数；前后边界防止 6 匹配到 600 / 16 里的一部分。
_NUM_RE = re.compile(
    r"(?<![\d.,])(-?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+))"
    r"(?![\d]|\.\d)")
_FULLWIDTH = str.maketrans("０１２３４５６７８９．－", "0123456789.-")


def _extract_numbers(text: str) -> List[float]:
    normalized = str(text).translate(_FULLWIDTH).replace("−", "-")
    out = []
    for m in _NUM_RE.findall(normalized):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            continue
    return out


@dataclass
class AgentConfig:
    max_steps: int = 6
    max_retries: int = 1
    temperature: float = 0.2
    max_tokens: int = 512
    reflect_on_fail: bool = True
    inject_memory: bool = True
    skill_route_min_confidence: float = 0.7
    skill_route_min_score: float = 0.55
    # 默认不清工作区：只有显式设 True 才会在 run 前删除重建（且有安全校验）。
    fresh_workspace: bool = False


class ReActAgent:
    def __init__(self, backend, memory=None, name="agent", config=None):
        self.backend = backend
        self.memory = memory
        self.name = name
        self.cfg = config or AgentConfig()
        try:
            self.cfg.max_steps = max(1, int(self.cfg.max_steps))
        except (TypeError, ValueError):
            self.cfg.max_steps = 6
        try:
            self.cfg.max_retries = max(0, int(self.cfg.max_retries))
        except (TypeError, ValueError):
            self.cfg.max_retries = 1
        if self.memory is not None:
            bind_memory(self.memory)

    # -- 工作区 -----------------------------------------------------------
    def _prepare_fresh_workspace(self, traj: Trajectory) -> bool:
        """fresh_workspace 时删除重建工作区；根目录不安全则拒绝删除并记事件。"""
        root = get_workspace_root()
        real = os.path.realpath(root)
        home = os.path.realpath(os.path.expanduser("~"))
        cwd = os.path.realpath(os.getcwd())

        def _is_ancestor_or_equal(ancestor: str, path: str) -> bool:
            return os.path.commonpath([ancestor, path]) == ancestor

        unsafe = (
            os.path.islink(root)
            or len([p for p in real.split(os.sep) if p]) <= 1
            or _is_ancestor_or_equal(real, cwd)
            or _is_ancestor_or_equal(real, home)
            or (os.path.exists(real) and not os.path.isdir(real)))
        if unsafe:
            traj.add(EventType.ERROR, {
                "reason": f"fresh_workspace 拒绝删除不安全的工作区根目录: {root!r}"})
            return False
        try:
            if os.path.isdir(real):
                shutil.rmtree(real)
            os.makedirs(real, exist_ok=True)
        except OSError as e:
            traj.add(EventType.ERROR, {
                "reason": f"fresh_workspace 清理失败 {root!r}: {type(e).__name__}: {e}"})
            return False
        return True

    def _generate(self, messages, config) -> str:
        raw = self.backend.generate(messages, config)
        if raw is None:
            return ""
        return raw if isinstance(raw, str) else str(raw)

    # -- 主流程 -------------------------------------------------------------
    def run(self, task, expected=None, session_id=None, metadata=None):
        task = str(task)
        session_id = session_id or new_id("sess")
        try:
            version = str(self.backend.version)
        except Exception:
            version = "unknown"
        traj = Trajectory(task=task, session_id=session_id, agent_id=self.name,
                          model_version=version,
                          metadata=dict(metadata) if isinstance(metadata, dict) else {})
        traj.add(EventType.TASK, {"task": task})
        if self.memory is not None:
            bind_memory(self.memory)
        if self.cfg.fresh_workspace:
            self._prepare_fresh_workspace(traj)
        memory_block = ""
        if self.memory and self.cfg.inject_memory:
            try:
                self.memory.remember(task, layer=MemoryLayer.WORKING,
                                     kind="task", salience=0.4)
                memory_block = self.memory.build_context(task, k=4) or "（暂无相关记忆）"
            except Exception as e:
                traj.add(EventType.ERROR,
                         {"reason": f"记忆注入失败: {type(e).__name__}: {e}"})
                memory_block = "（暂无相关记忆）"
        routed, result = self._try_skill_route(task)
        if routed:
            traj.add(EventType.ACTION, {"tool": f"skill:{result[0]}", "args": result[2]})
            traj.add(EventType.OBSERVATION, {"result": result[1]})
            traj.final_answer = result[1]
            traj.success = self._judge(traj.final_answer, expected)
            traj.score = self._score(traj)
            traj.add(EventType.FINAL, {"answer": traj.final_answer})
            self._persist(traj)
            return traj
        attempt = 0
        while True:
            attempt += 1
            backend_failed = False
            messages = self._build_messages(task, memory_block, traj)
            for step in range(self.cfg.max_steps):
                try:
                    raw = self._generate(messages, GenerationConfig(
                        temperature=self.cfg.temperature,
                        max_tokens=self.cfg.max_tokens))
                except Exception as e:  # backend 异常不让整个 run 崩掉
                    backend_failed = True
                    traj.add(EventType.ERROR, {
                        "reason": f"模型后端异常: {type(e).__name__}: {e}"})
                    if not traj.final_answer:
                        traj.final_answer = self._best_observation(traj) or \
                            f"[模型后端异常] {type(e).__name__}: {e}"
                    break
                try:
                    parsed = extract_json(raw)
                except Exception:
                    parsed = None
                if not isinstance(parsed, dict):
                    traj.add(EventType.ERROR, {
                        "raw": raw[:300],
                        "reason": "输出不是 JSON 对象" if parsed is not None
                                  else "JSON 解析失败"})
                    hint = raw.strip()[:80].replace("\n", "\\n")
                    messages.append({"role": "user", "content":
                                     f"你的输出无法解析为 JSON 对象（收到的是：{hint!r}）。"
                                     f"请只输出一个 JSON 对象，不要有任何前缀、解释或 markdown 代码块。"})
                    continue
                thought = str(parsed.get("thought", "") or "")
                action = parsed.get("action")
                if isinstance(action, str):
                    action = {"tool": action, "args": {}}
                elif not isinstance(action, dict):
                    action = {}
                tool = str(action.get("tool", "") or "")
                args = action.get("args")
                if args is None:
                    args = {}
                if not isinstance(args, dict):
                    traj.add(EventType.ERROR, {
                        "raw": raw[:300], "reason": "action.args 不是 JSON 对象"})
                    messages.append({"role": "user", "content":
                                     "action.args 必须是 JSON 对象，如 {\"expression\": \"1+1\"}。"})
                    continue
                if tool and tool != "finish":
                    ev = traj.add(EventType.ACTION,
                                  {"thought": thought, "tool": tool, "args": args})
                    try:
                        obs = run_tool(tool, **args)
                    except Exception as e:
                        obs = f"工具调用失败：{type(e).__name__}: {e}"
                    traj.add(EventType.OBSERVATION,
                             {"tool": tool, "result": obs}, parent=ev.id)
                    messages.append({"role": "assistant",
                                     "content": json.dumps(parsed, ensure_ascii=False)})
                    is_last = step >= self.cfg.max_steps - 2
                    nudge = prompts.FINALIZE if is_last else prompts.STEP_HINT
                    messages.append({"role": "user",
                                     "content": prompts.OBSERVATION.format(result=obs)})
                    messages.append({"role": "user", "content": nudge})
                    continue
                if tool == "finish":
                    answer = args.get("answer", "")
                    traj.final_answer = answer if isinstance(answer, str) else \
                        json.dumps(answer, ensure_ascii=False, default=str)
                    traj.add(EventType.FINAL,
                             {"thought": thought, "answer": traj.final_answer})
                    break
                if "final" in parsed:
                    final = parsed["final"]
                    traj.final_answer = final if isinstance(final, str) else \
                        json.dumps(final, ensure_ascii=False, default=str)
                    traj.add(EventType.FINAL,
                             {"thought": thought, "answer": traj.final_answer})
                    break
                traj.add(EventType.ERROR,
                         {"raw": raw[:300], "reason": "既无 action 也无 final"})
                messages.append({"role": "user", "content":
                                 "每条输出必须包含 action（调用工具）或 final（给出最终答案）之一。"})
            else:
                traj.add(EventType.ERROR, {"reason": "达到最大步数仍未作答"})
                if not traj.final_answer:
                    traj.final_answer = self._best_observation(traj)
            traj.success = self._judge(traj.final_answer, expected)
            traj.score = self._score(traj)
            # expected=None 时 success=None（未知），不强制反思重试；
            # 只有明确判失败（False）且 backend 没挂才反思。
            if traj.success is False and not backend_failed \
                    and self.cfg.reflect_on_fail and attempt <= self.cfg.max_retries:
                reason = self._failure_reason(traj, expected)
                reflection = self._reflect(task, traj.final_answer, reason)
                traj.reflections.append(reflection)
                traj.add(EventType.REFLECTION, {"content": reflection})
                memory_block += f"\n【上一次失败的经验】{reflection}"
                traj.metadata["prev_answer"] = traj.final_answer
                traj.final_answer = ""
                continue
            break
        traj.add(EventType.SYSTEM, {"attempts": attempt, "score": traj.score})
        self._persist(traj)
        return traj

    # -- 技能路由 -------------------------------------------------------------
    def _try_skill_route(self, task):
        if not self.memory:
            return False, ()
        try:
            hits = self.memory.skills.search(
                task, top_k=1,
                min_confidence=self.cfg.skill_route_min_confidence)
            if not hits:
                return False, ()
            skill, score = hits[0]
            if score < self.cfg.skill_route_min_score:
                return False, ()
            kwargs = self._infer_skill_args(skill, task)
            if kwargs is None:
                return False, ()
            ok, _ = self.memory.skills.validate(skill)
            if not ok:
                return False, ()
            result, msg = self.memory.skills.execute(skill.name, **kwargs)
            if result is None:
                return False, ()
            return True, (skill.name, f"{msg} → 结果: {result}", kwargs)
        except Exception as e:
            print(f"[agent] 技能路由失败，退回 ReAct: {type(e).__name__}: {e}",
                  file=sys.stderr)
            return False, ()

    @staticmethod
    def _infer_skill_args(skill, task):
        # Read run()'s signature from the AST; never execute skill code
        # in this process just to inspect it.
        import ast as _ast
        try:
            tree = _ast.parse(skill.code)
        except SyntaxError:
            return None
        run = next((n for n in tree.body
                    if isinstance(n, (_ast.FunctionDef, _ast.AsyncFunctionDef))
                    and n.name == "run"), None)
        if run is None or isinstance(run, _ast.AsyncFunctionDef):
            return None
        args = run.args
        positional = [a.arg for a in args.posonlyargs + args.args]
        required = positional[:len(positional) - len(args.defaults)]
        required += [a.arg for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is None]
        numbers = _extract_numbers(task)
        kwargs = {}
        for i, pname in enumerate(required):
            if i < len(numbers):
                kwargs[pname] = numbers[i]
            else:
                return None
        return kwargs

    # -- 判分 / 反思 -------------------------------------------------------------
    @staticmethod
    def _judge(answer, expected):
        """判分：expected 为 None/空 → None（未知，不强制反思）；
        数字按数值+边界比较（6≠600、-5≠5）；文本按词边界子串比较。"""
        if expected is None or (isinstance(expected, str) and not expected.strip()):
            return None
        if answer is None or not str(answer).strip():
            return False
        a, e = str(answer).strip(), str(expected).strip()
        if a.lower() == e.lower():
            return True
        nums_e, nums_a = _extract_numbers(e), _extract_numbers(a)
        if nums_e and all(any(math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9)
                              for y in nums_a) for x in nums_e):
            return True
        pattern = re.escape(e.lower())
        if e[0].isascii() and e[0].isalnum():
            pattern = r"(?<![a-z0-9.\-])" + pattern
        if e[-1].isascii() and e[-1].isalnum():
            pattern = pattern + r"(?![a-z0-9])"
        return re.search(pattern, a.lower()) is not None

    @staticmethod
    def _score(traj):
        base = 1.0 if traj.success else 0.2
        if traj.success is None:
            base = 0.6
        eff = max(0.0, 1.0 - 0.08 * max(0, traj.n_steps - 2))
        err = 0.9 if any(e.type == EventType.ERROR for e in traj.events) else 1.0
        return round(max(0.0, min(1.0, base * 0.75 + eff * 0.25) * err), 3)

    @staticmethod
    def _failure_reason(traj, expected):
        if expected:
            return f"标准答案是 {expected}，你的回答是 {truncate(traj.final_answer, 120)}"
        return "未得出可靠结论"

    def _reflect(self, task, answer, reason):
        messages = [{"role": "user", "content": prompts.REFLECT.format(
            task=task, answer=truncate(answer, 300), reason=reason)}]
        try:
            raw = self._generate(messages, GenerationConfig(temperature=0.1))
        except Exception as e:
            return f"反思生成失败（{type(e).__name__}: {e}）；下次先用工具核实再作答"
        try:
            d = extract_json(raw)
        except Exception:
            return raw[:300]
        if not isinstance(d, dict):
            return raw[:300]
        joined = "；".join(str(d.get(k, "")) for k in
                           ("diagnosis", "lesson", "next_plan") if d.get(k))
        return joined or raw[:300]

    _INFO_TOOLS = ("calculator", "python_exec", "search", "file_read", "memory_search", "skill")
    _RECEIPT_TOOLS = ("file_write", "memory_remember", "finish")

    def _best_observation(self, traj):
        obs = [e.content for e in traj.events if e.type == EventType.OBSERVATION]
        if not obs:
            return ""

        def rank(c):
            tool = str(c.get("tool", ""))
            if any(t in tool for t in self._INFO_TOOLS):
                return (0, tool)
            if any(t in tool for t in self._RECEIPT_TOOLS):
                return (2, tool)
            return (1, tool)

        for tier in (0, 1, 2):
            hit = [c for c in obs if rank(c)[0] == tier]
            if hit:
                return str(hit[-1].get("result", ""))
        return ""

    def _build_messages(self, task, memory_block, traj):
        system = prompts.SYSTEM.format(tools=tools_prompt(),
                                       memory=memory_block or "（无）",
                                       fewshot=prompts.fewshot_prompt())
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": task}]
        if traj.reflections:
            prev = traj.metadata.get("prev_answer") or "（空）"
            messages.append({"role": "user", "content":
                             f"（上一轮失败，答案是：{truncate(prev, 150)}；请吸取上面的经验重新作答）"})
        return messages

    def _persist(self, traj):
        if not self.memory:
            return
        try:
            summary = (f"任务：{truncate(traj.task, 120)} | "
                       f"结论：{truncate(traj.final_answer, 200)} | "
                       f"成功={traj.success} 分数={traj.score} 步数={traj.n_steps}")
            self.memory.remember(summary, layer=MemoryLayer.EPISODIC, kind="episode",
                                 meta={"traj_id": traj.id, "score": traj.score},
                                 salience=0.3 + 0.6 * traj.score)
            for r in traj.reflections:
                self.memory.remember(r, layer=MemoryLayer.SEMANTIC, kind="reflection",
                                     meta={"traj_id": traj.id}, salience=0.75)
        except Exception as e:
            print(f"[agent] 轨迹沉淀失败: {type(e).__name__}: {e}", file=sys.stderr)
