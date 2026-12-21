"""SFT 数据构建器：从轨迹提取训练样本。

过滤与格式（旧版的坑）：
- 只收 success 且 score >= min_score 的轨迹（EvolutionLoop.build_sft
  旧版不做这层过滤，失败轨迹也进训练集）；
- assistant 目标必须是协议 JSON：action 事件转
  ``{"thought": ..., "action": {"tool": ..., "args": ...}}``，
  final 事件转 ``{"thought": ..., "final": <answer>}``——旧版直接
  dump 事件 content，final 键变成了 answer，训出来的模型不认协议；
- 同 task 多条轨迹保留分数最高的一条，不保留先到的；
- 没有 final 的残缺轨迹丢弃；事件 content 缺键/非 dict 不崩。
"""
from __future__ import annotations

import json
import math
from typing import Dict, List

from ..types import Trajectory


def _event_type(e) -> str:
    t = getattr(e, "type", "")
    return getattr(t, "value", str(t))


def trajectory_to_messages(t: Trajectory) -> List[Dict]:
    msgs: List[Dict] = []
    for e in getattr(t, "events", []) or []:
        content = e.content if isinstance(getattr(e, "content", None), dict) else {}
        et = _event_type(e)
        if et == "task":
            text = content.get("task") or getattr(t, "task", "")
            if text:
                msgs.append({"role": "user", "content": str(text)})
        elif et == "action":
            if isinstance(content.get("action"), dict):
                payload = {"thought": content.get("thought", ""),
                           "action": content["action"]}
            elif content.get("tool"):
                payload = {"thought": content.get("thought", ""),
                           "action": {"tool": content["tool"],
                                      "args": content.get("args") or {}}}
            else:
                continue
            msgs.append({"role": "assistant",
                         "content": json.dumps(payload, ensure_ascii=False)})
        elif et == "observation":
            result = content.get("result", "")
            msgs.append({"role": "user",
                         "content": f"observation: {str(result)[:200]}"})
        elif et == "final":
            answer = content.get("answer", content.get("final", ""))
            payload = {}
            if content.get("thought"):
                payload["thought"] = content["thought"]
            payload["final"] = str(answer)
            msgs.append({"role": "assistant",
                         "content": json.dumps(payload, ensure_ascii=False)})
        # plan / reflection / error / system 不进 SFT
    return msgs


class SFTBuilder:
    def __init__(self, min_score: float = 0.75):
        if not math.isfinite(min_score):
            raise ValueError(f"min_score 必须有限，得到 {min_score!r}")
        self.min_score = min_score

    def build(self, trajs: List[Trajectory]) -> List[Dict]:
        best: Dict[str, Dict] = {}
        for t in trajs or []:
            score = getattr(t, "score", 0.0)
            if not getattr(t, "success", None):
                continue
            if not isinstance(score, (int, float)) or not math.isfinite(score) \
                    or score < self.min_score:
                continue
            msgs = trajectory_to_messages(t)
            if not msgs or msgs[0]["role"] != "user":
                continue
            # 必须以 final 收尾（残缺轨迹不训）。
            try:
                last = json.loads(msgs[-1]["content"])
            except Exception:
                continue
            if msgs[-1]["role"] != "assistant" or "final" not in last:
                continue
            sample = {"messages": msgs,
                      "meta": {"score": score,
                               "model_version": getattr(t, "model_version", "")}}
            prev = best.get(t.task)
            if prev is None or score > prev["meta"]["score"]:
                best[t.task] = sample
        return list(best.values())
