#!/usr/bin/env python3
"""回归测试：2026-12-21 大更新修复的安全/逻辑问题。

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


class TestToolsSafety(unittest.TestCase):
    def test_root_injection_rejected(self):
        from sea.agent.tools import run_tool
        out = run_tool("file_read", path="passwd", root="/etc")
        self.assertIn("错误", out)
        self.assertNotIn("root:", out)

    def test_path_escape_rejected(self):
        from sea.agent.tools import run_tool
        out = run_tool("file_read", path="../../etc/passwd")
        self.assertIn("错误", out)

    def test_safe_eval_power_capped(self):
        from sea.util import safe_eval
        self.assertEqual(safe_eval("(128 + 72) * 3"), 600)
        with self.assertRaises(Exception):
            safe_eval("9**9**9")

    def test_safe_exec_timeout(self):
        from sea.util import safe_exec, safe_exec_failed
        g, out = safe_exec("while True:\n    pass", timeout=0.5)
        self.assertTrue(safe_exec_failed(g, out))


class TestMemory(unittest.TestCase):
    def test_corrupt_json_quarantined(self):
        from sea.util import read_json
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "items.json")
            with open(p, "w") as f:
                f.write("{broken")
            self.assertEqual(read_json(p, []), [])
            self.assertTrue(any(".corrupt-" in n for n in os.listdir(d)))

    def test_skill_add_and_chinese_search(self):
        from sea.memory.skill_library import SkillLibrary
        with tempfile.TemporaryDirectory() as d:
            lib = SkillLibrary(root=d)
            lib.add("add", description="计算两个数字的和",
                    code="def run(a, b):\n    return a + b",
                    tests="assert run(1, 2) == 3")
            hits = lib.search("帮我计算数字的和")
            self.assertTrue(hits and hits[0][0].name == "add")
            val, msg = lib.execute(hits[0][0].name, a=2, b=3)
            self.assertEqual(val, 5)

    def test_bad_skill_fails_validation(self):
        from sea.memory.skill_library import SkillLibrary
        from sea.types import Skill
        with tempfile.TemporaryDirectory() as d:
            lib = SkillLibrary(root=d)
            bad = Skill(name="bad", description="x", code="def run(:",
                        tests="assert True")
            ok, _ = lib.validate(bad)
            self.assertFalse(ok)


class TestCascade(unittest.TestCase):
    def _gen(self, task):
        from sea.model.cascade import CascadeBackend
        from sea.model.mock import MockBackend
        raw = CascadeBackend(planner=MockBackend(), formatter=None).generate(
            [{"role": "user", "content": task}])
        return json.loads(raw)

    def test_search_for_not_hijacked(self):
        out = self._gen("search for Docker 是什么")
        self.assertNotEqual(out.get("action", {}).get("tool"), "python_exec")

    def test_calculator_negative_and_year(self):
        out = self._gen("2026年计算 -5+3 等于多少？")
        expr = out["action"]["args"]["expression"].replace(" ", "")
        self.assertEqual(expr, "-5+3")


class TestOrch(unittest.TestCase):
    def test_cycle_rejected(self):
        from sea.orch.orchestrator import Orchestrator
        from sea.orch.dag import Task
        orch = Orchestrator(executor=lambda t, deps: t.name)
        orch.add_task(Task(name="a", depends_on=["b"]))
        orch.add_task(Task(name="b", depends_on=["a"]))
        with self.assertRaises(Exception):
            orch.run()

    def test_workspace_escape_rejected(self):
        from sea.orch.workspace import Workspace
        with tempfile.TemporaryDirectory() as d:
            ws = Workspace(root=os.path.join(d, "ws"))
            with self.assertRaises(Exception):
                ws.path("../escape")


class TestBuildBackend(unittest.TestCase):
    def test_unknown_kind_raises(self):
        from sea.model import build_backend
        with self.assertRaises(ValueError):
            build_backend(kind="numpyy")


if __name__ == "__main__":
    unittest.main()
