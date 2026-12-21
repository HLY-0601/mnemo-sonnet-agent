"""评测器：黄金集 A/B 测试。

逐题隔离异常：一题崩（agent 抛错、题目缺 task、轨迹缺字段）
只记该题失败（score=0 计入分母），不拖垮整轮评测，
错误明细放在返回的 errors / results 里，不假装没发生。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional


class Evaluator:
    def __init__(self, golden: Optional[List[Dict]] = None):
        self.golden = golden or []

    def run(self, agent, tasks: Optional[List[Dict]] = None) -> Dict[str, Any]:
        if tasks is None:
            tasks = self.golden
        results: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []
        for t in tasks or []:
            task_text = t.get("task") if isinstance(t, dict) else None
            try:
                if not task_text:
                    raise ValueError(f"题目缺 task 字段: {t!r}")
                traj = agent.run(task_text, expected=t.get("expected"))
                if traj is None:
                    raise ValueError("agent.run 返回 None")
                success = bool(getattr(traj, "success", False))
                score = getattr(traj, "score", 0.0)
                if not isinstance(score, (int, float)) \
                        or not math.isfinite(score):
                    raise ValueError(f"轨迹 score 非法: {score!r}")
                results.append({"task": task_text, "success": success,
                                "score": float(score), "error": None})
            except Exception as e:  # 逐题隔离，不中断整轮
                err = f"{type(e).__name__}: {e}"
                results.append({"task": task_text, "success": False,
                                "score": 0.0, "error": err})
                errors.append({"task": task_text, "error": err})
        n = len(results)
        passed = sum(1 for r in results if r["success"])
        return {"pass_rate": passed / n if n else 0,
                "avg_score": sum(r["score"] for r in results) / n if n else 0,
                "n": n, "errors": errors, "results": results}
