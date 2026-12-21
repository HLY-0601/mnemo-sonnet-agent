"""自动进化闭环：诊断 → 策略 → 训练 → A/B → promote/rollback。"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List

from ..types import Trajectory
from ..util import read_json, write_json
from .sft_builder import SFTBuilder


class EvolutionLoop:
    def __init__(self, root: str = "data/evolution", min_score: float = 0.75,
                 min_samples: int = 4, promote_min_delta: float = 0.0,
                 circuit_break_delta: float = -0.05):
        for name, val in (("min_score", min_score),
                          ("promote_min_delta", promote_min_delta),
                          ("circuit_break_delta", circuit_break_delta)):
            if not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{name} 必须为有限数，得到 {val!r}")
        if circuit_break_delta > 0:
            raise ValueError("circuit_break_delta 应为负数（跌幅熔断线）")
        self.root = os.path.expanduser(str(root))
        os.makedirs(self.root, exist_ok=True)
        self.min_score = min_score
        self.min_samples = min_samples
        self.promote_min_delta = promote_min_delta
        self.circuit_break_delta = circuit_break_delta
        self.history = read_json(os.path.join(self.root, "history.json"), [])
        if not isinstance(self.history, list):
            self.history = []

    def collect_trajectories(self, trajs: List[Trajectory]) -> List[Trajectory]:
        return [t for t in trajs or []
                if getattr(t, "success", None)
                and isinstance(getattr(t, "score", None), (int, float))
                and math.isfinite(t.score) and t.score >= self.min_score]

    def build_sft(self, trajs: List[Trajectory]) -> List[Dict]:
        """与 SFTBuilder 同一套过滤+协议 JSON（旧版不滤失败轨迹、
        用 str(dict) 冒充 JSON、final 键写成 answer）。"""
        return SFTBuilder(min_score=self.min_score).build(trajs)

    def evaluate(self, baseline: float, candidate: float) -> str:
        """A/B 判定。promote 必须真有提升：delta>0 且达到阈值。

        旧版 promote_min_delta=0 时 delta>=0 即 promote——
        持平也「晋升」，等于没门槛。
        """
        for name, val in (("baseline", baseline), ("candidate", candidate)):
            if not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{name} 必须为有限数，得到 {val!r}")
        delta = candidate - baseline
        if delta < self.circuit_break_delta:
            return "circuit_break"
        # 1e-9 容差：0.85-0.80 在浮点下是 0.049999…，不该卡掉恰达阈值。
        if delta > 0 and delta >= self.promote_min_delta - 1e-9:
            return "promote"
        return "rollback"

    def record(self, entry: Dict):
        self.history.append(entry)
        write_json(os.path.join(self.root, "history.json"), self.history)
