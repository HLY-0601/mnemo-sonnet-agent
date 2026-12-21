#!/usr/bin/env python3
"""Mnemo-Sonnet 一键演示（零依赖，离线可跑）。

    python scripts/run_demo.py

两段：
1) 级联演示 —— MockBackend 当 planner（模拟推理模型），协议层把它的
   结论转成规范工具调用 JSON；若 models/ 下已有训练好的 .npz 权重，
   自动挂上当 formatter 兜底，否则纯规则。
2) 融合演示 —— FusedAgent(MockBackend + MemoryEngine) 跑一个带工具的
   任务，打印最终答案。Agent 参数与记忆目录来自 config/default.yaml。
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from sea.agent import AgentConfig  # noqa: E402
from sea.fusion import FusedAgent  # noqa: E402
from sea.memory import MemoryEngine  # noqa: E402
from sea.model.cascade import CascadeBackend  # noqa: E402
from sea.model.mock import MockBackend  # noqa: E402
from sea.model.numpy_backend import NumpyBackend  # noqa: E402
from sea.util import load_config  # noqa: E402

DEMO_CASES = [
    ("计算 (132 + 868) * 3 等于多少？", "calculator", {"expression": "(132 + 868) * 3"}),
    ("什么是Quuxblort？", "search", {"query": "Quuxblort"}),
    ("把结果写入 report.md", "file_write", {"path": "report.md"}),
    ("执行 print(1+1)", "python_exec", {"code": "print(1+1)"}),
]


def agent_config_from(cfg: dict) -> AgentConfig:
    fields = {f.name for f in dataclasses.fields(AgentConfig)}
    kw = {k: v for k, v in (cfg.get("agent") or {}).items() if k in fields}
    return AgentConfig(**kw)


def main() -> None:
    cfg = load_config(os.path.join(ROOT, "config", "default.yaml"))

    print("=== 1) 级联：planner 想，协议层写格式 ===")
    evo_path = os.path.join(ROOT, "models", "mnemo_sonnet_evo1.npz")
    formatter = NumpyBackend(evo_path, constrained=True) if os.path.exists(evo_path) else None
    print(f"  formatter: {formatter.describe() if formatter else '（无权重，纯规则）'}")
    cascade = CascadeBackend(planner=MockBackend(), formatter=formatter)
    ok = 0
    for task, tool, args in DEMO_CASES:
        raw = cascade.generate([{"role": "user", "content": task}])
        try:
            hit = json.loads(raw).get("action") == {"tool": tool, "args": args}
        except Exception:
            hit = False
        ok += int(hit)
        print(f"  {'✓' if hit else '✗'} {task}  →  {raw[:120]}")
    print(f"  级联用例: {ok}/{len(DEMO_CASES)}")

    print("\n=== 2) 融合：模型 × Agent × 记忆 ===")
    mem_cfg = cfg.get("memory") or {}
    mem_root = mem_cfg.get("root", "data/memory")
    if not os.path.isabs(mem_root):
        mem_root = os.path.join(ROOT, mem_root)
    memory = MemoryEngine(root=mem_root,
                          embedder_kind=mem_cfg.get("embedder", "hashing"))
    agent = FusedAgent(backend=MockBackend(), memory=memory,
                       config=agent_config_from(cfg))
    task = "计算 (128 + 72) * 3 等于多少？"
    print(f"  任务: {task}")
    print(f"  final: {agent.chat(task)}")
    print(f"  模型卡: {agent.model_card()}")


if __name__ == "__main__":
    main()
