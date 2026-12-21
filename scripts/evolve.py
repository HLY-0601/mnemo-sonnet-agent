#!/usr/bin/env python3
"""跑一轮进化闭环：评测 → 执行任务 → 收集轨迹 → 构建 SFT → A/B → 记录。

    python scripts/evolve.py --tasks examples/tasks.json --golden examples/golden.json

流程（sea/evolution 的设计）：
1. Evaluator 在黄金集上测基线分；
2. Agent 在任务集上逐个执行，得到轨迹；
3. EvolutionLoop.collect_trajectories 按分数门槛筛轨迹，
   SFTBuilder 把合格轨迹转成 SFT 样本，写 data/evolution/sft.jsonl
   （train_lora.py 的默认输入）；
4. Evaluator 再测一次黄金集作为候选分，EvolutionLoop.evaluate 给出
   promote / rollback / circuit_break 判定并 record 进 history.json。

后端与各项门槛来自 config/default.yaml（model.* / evolution.*）。
config 里 allow_auto_train=false 时（默认）只产出 SFT 数据、不真训练，
与「真训练需要 torch 环境」一致。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from sea.agent import AgentConfig, ReActAgent  # noqa: E402
from sea.evolution import Evaluator, EvolutionLoop, SFTBuilder  # noqa: E402
from sea.memory import MemoryEngine  # noqa: E402
from sea.model import build_backend  # noqa: E402
from sea.util import load_config  # noqa: E402


def _anchor(path):
    """相对路径锚定到仓库 ROOT，不随启动 cwd 漂移。"""
    if not path:
        return path
    path = os.path.expanduser(str(path))
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def _anchor_model_path(path):
    """本地权重/适配器路径锚 ROOT；hub id（如 Qwen/...）原样保留。"""
    if not path or os.path.isabs(os.path.expanduser(str(path))):
        return path
    if str(path).endswith(".npz") or os.path.exists(os.path.join(ROOT, str(path))):
        return os.path.join(ROOT, str(path))
    return path


def _load_tasks(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="examples/tasks.json")
    ap.add_argument("--golden", default="examples/golden.json")
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "default.yaml"))
    args = ap.parse_args()

    cfg = load_config(_anchor(args.config))
    workdir = _anchor(cfg.get("workdir", "data"))
    evo_cfg = cfg.get("evolution") or {}
    mem_cfg = cfg.get("memory") or {}
    model_cfg = cfg.get("model") or {}

    agent_fields = {f.name for f in dataclasses.fields(AgentConfig)}
    agent_cfg = AgentConfig(**{k: v for k, v in (cfg.get("agent") or {}).items()
                               if k in agent_fields})
    backend = build_backend(
        kind=model_cfg.get("kind", "auto"),
        model_name_or_path=_anchor_model_path(model_cfg.get("name_or_path")),
        adapter_path=_anchor_model_path(model_cfg.get("adapter_path")))
    memory = MemoryEngine(root=_anchor(mem_cfg.get("root", "data/memory")),
                          embedder_kind=mem_cfg.get("embedder", "hashing"))
    agent = ReActAgent(backend, memory=memory, config=agent_cfg)
    print(f"后端: {backend.describe()}")

    tasks = _load_tasks(_anchor(args.tasks))
    golden = _load_tasks(_anchor(args.golden))
    evaluator = Evaluator(golden)

    baseline = evaluator.run(agent, golden)
    print(f"基线（黄金集 {baseline['n']} 题）: pass_rate={baseline['pass_rate']:.2f} "
          f"avg_score={baseline['avg_score']:.3f}")

    trajs = [agent.run(t["task"], expected=t.get("expected")) for t in tasks]
    n_pass = sum(1 for t in trajs if t.success)
    print(f"任务集: {n_pass}/{len(trajs)} 成功")

    evo_root = os.path.join(workdir, "evolution")
    loop = EvolutionLoop(
        root=evo_root,
        min_score=evo_cfg.get("min_score_for_sft", 0.75),
        min_samples=evo_cfg.get("min_samples_to_train", 4),
        promote_min_delta=evo_cfg.get("promote_min_delta", 0.0),
        circuit_break_delta=evo_cfg.get("circuit_break_delta", -0.05))
    good = loop.collect_trajectories(trajs)
    samples = SFTBuilder(min_score=loop.min_score).build(trajs)
    sft_path = os.path.join(evo_root, "sft.jsonl")
    if samples:
        tmp_path = sft_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        os.replace(tmp_path, sft_path)
        sft_note = sft_path
    elif os.path.exists(sft_path):
        # 本轮无样本：旧 sft.jsonl 必须失效，否则 train_lora 会
        # 拿上一轮的过期数据继续训，还以为是本轮产出。
        os.remove(sft_path)
        sft_note = f"（无样本，已删除旧文件 {sft_path}，防止误训过期数据）"
    else:
        sft_note = "（无样本，未写文件）"
    print(f"合格轨迹 {len(good)} 条 → SFT 样本 {len(samples)} 条"
          f"（门槛 min_samples={loop.min_samples}，已达标={len(samples) >= loop.min_samples}）")
    print(f"SFT 数据: {sft_note}")

    candidate = evaluator.run(agent, golden)
    print(f"候选（黄金集 {candidate['n']} 题）: pass_rate={candidate['pass_rate']:.2f} "
          f"avg_score={candidate['avg_score']:.3f}")
    decision = loop.evaluate(baseline["avg_score"], candidate["avg_score"])
    auto_train = bool(evo_cfg.get("allow_auto_train", False))
    def _summary(r):
        return {"pass_rate": r["pass_rate"], "avg_score": r["avg_score"],
                "n": r["n"], "errors": r.get("errors", [])}
    entry = {"baseline": _summary(baseline), "candidate": _summary(candidate),
             "decision": decision,
             "n_trajectories": len(trajs), "n_sft_samples": len(samples),
             "backend": backend.describe(), "auto_train": auto_train}
    loop.record(entry)
    print(f"A/B 判定: {decision}（Δavg_score={candidate['avg_score'] - baseline['avg_score']:+.3f}）")
    print(f"history: {os.path.join(evo_root, 'history.json')}")
    if not auto_train:
        print("allow_auto_train=false：本轮只产出 SFT 数据，真训练走 "
              "scripts/train_lora.py（需要 torch 环境）。")


if __name__ == "__main__":
    main()
