#!/usr/bin/env python3
"""Mnemo-Sonnet 固化测试（纯 stdlib + numpy，一条命令跑完）。

    python tests/run_tests.py

覆盖：
1. sea.* 全部模块可导入；
2. sea.agent.prompts 模板可 format、fewshot_prompt 非空；
3. MemoryItem / Skill / TemporalFact 序列化往返（to_dict ↔ from_dict）；
4. 级联 13 例：mock planner 与 demo planner 各 13/13（直接调
   CascadeBackend，不走子进程）；
5. MockBackend 驱动的 ReAct 至少 1 个 calculator 任务 success=True
   （回归第 4 项修复：收尾 final 取观察结果而非回显提示）。
"""
from __future__ import annotations

import importlib
import json
import os
import pkgutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

FAILURES = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'✓' if cond else '✗'} {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(f"{name}: {detail}")


def test_imports() -> None:
    print("[1] 全包导入")
    import sea
    mods = ["sea"] + sorted(
        m.name for m in pkgutil.walk_packages(sea.__path__, prefix="sea."))
    bad = []
    for name in mods:
        try:
            importlib.import_module(name)
        except Exception as e:  # noqa: BLE001
            bad.append(f"{name}: {type(e).__name__}: {e}")
    check(f"sea.* 共 {len(mods)} 个模块导入", not bad, "; ".join(bad))


def test_prompts() -> None:
    print("[2] prompts 模板")
    from sea.agent import prompts
    try:
        s = prompts.SYSTEM.format(tools="T", memory="M", fewshot="F")
        check("SYSTEM.format", "T" in s and "M" in s and "F" in s)
    except Exception as e:  # noqa: BLE001
        check("SYSTEM.format", False, str(e))
    try:
        check("OBSERVATION.format", prompts.OBSERVATION.format(result="R") == "观察：R")
    except Exception as e:  # noqa: BLE001
        check("OBSERVATION.format", False, str(e))
    try:
        r = prompts.REFLECT.format(task="t", answer="a", reason="r")
        check("REFLECT.format", "t" in r and "a" in r and "r" in r)
    except Exception as e:  # noqa: BLE001
        check("REFLECT.format", False, str(e))
    check("fewshot_prompt 非空", len(prompts.fewshot_prompt()) > 50)


def test_serialization() -> None:
    print("[3] 数据类序列化往返")
    from sea.types import MemoryItem, MemoryLayer, Skill, TemporalFact
    it = MemoryItem(layer=MemoryLayer.EPISODIC, kind="episode", text="你好",
                    salience=0.7, meta={"k": 1})
    back = MemoryItem.from_dict(it.to_dict())
    check("MemoryItem 往返", back == it, f"{back} != {it}")
    json.dumps(it.to_dict())  # 必须可 JSON 序列化（落盘用）
    sk = Skill(name="add", description="加法", code="def run(a, b):\n    return a + b",
               tags=["math"])
    check("Skill 往返", Skill.from_dict(sk.to_dict()) == sk)
    tf = TemporalFact(subject="Sky", predicate="版本", obj="0.35.6", source="test")
    check("TemporalFact 往返", TemporalFact.from_dict(tf.to_dict()) == tf)


def _load_cascade_demo():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "cascade_demo", os.path.join(ROOT, "scripts", "cascade_demo.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cascade() -> None:
    print("[4] 级联 13 例")
    from sea.model.cascade import CascadeBackend
    from sea.model.mock import MockBackend
    demo = _load_cascade_demo()
    for label, planner in [("mock", MockBackend()), ("demo", demo._DemoPlanner())]:
        backend = CascadeBackend(planner=planner, formatter=None)
        ok = 0
        for task, tool, args in demo.CASES:
            raw = backend.generate([{"role": "user", "content": task}])
            try:
                hit = json.loads(raw).get("action") == {"tool": tool, "args": args}
            except Exception:
                hit = False
            ok += int(hit)
        check(f"级联（{label} planner）", ok == len(demo.CASES),
              f"{ok}/{len(demo.CASES)}")


def test_react_mock() -> None:
    print("[5] MockBackend 驱动 ReAct")
    from sea.agent import AgentConfig, ReActAgent
    from sea.model.mock import MockBackend
    agent = ReActAgent(MockBackend(), memory=None, config=AgentConfig())
    traj = agent.run("计算 (128 + 72) * 3 等于多少？", expected="600")
    check("calculator 任务 success=True", traj.success is True,
          f"success={traj.success}, final={traj.final_answer!r}")


def main() -> int:
    test_imports()
    test_prompts()
    test_serialization()
    test_cascade()
    test_react_mock()
    if FAILURES:
        print(f"\n失败 {len(FAILURES)} 项：")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("\n全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
