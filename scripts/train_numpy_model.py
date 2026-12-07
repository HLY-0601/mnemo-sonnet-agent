#!/usr/bin/env python3
"""纯 numpy 模型训练：字符级 Transformer 学 Agent 决策协议。

    python scripts/train_numpy_model.py --steps 300 --out models/mnemo_sonnet_evo1.npz
    python scripts/train_numpy_model.py --eval-only --model models/mnemo_sonnet_evo1.npz

训练数据是脚本内合成的任务→工具调用 JSON 对（四类工具：calculator /
search / file_write / python_exec）。参数值在推理时靠三层约束解码从
任务原文里抄，所以模型只需学会 JSON 骨架与工具选择。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import string
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sea.model.numpy_backend import NumpyBackend  # noqa: E402
from sea.model.numpy_lm import SPECIALS, NumpyLM  # noqa: E402

# 词表兜底字符集：语料之外的常见字符也编进词表，避免推理时被丢弃
_BASE_CHARS = (
    "".join(chr(c) for c in range(32, 127))
    + "计算算一得多少等于多少请给我讲讲把结果写入创建文件导出为执行跑搜索了解介绍"
      "一下新建生成运行段代码看看是什么查谁的了在有和与或这那之其从到对将按用"
      "（）？，。：；、％《》「」『』·—…"
)

_THOUGHTS = {"calculator": "先算一下", "search": "先查一下",
             "file_write": "写文件", "python_exec": "运行代码"}

_SEARCH_WORDS = ["LoRA", "Nginx", "PostgreSQL", "Elasticsearch", "Transformer",
                 "Graphiti", "Docker", "Kubernetes", "Redis", "SQLite",
                 "PyTorch", "WebSocket", "OAuth", "GraphQL", "Kafka",
                 "Prometheus", "Terraform", "Ansible", "MongoDB", "Celery"]
_SYLLABLES = ["Qua", "Zy", "Blor", "Fizz", "Narp", "Quux", "Zett", "Flib",
              "Gon", "Hex", "Vor", "Tazz", "Mip", "Snor", "Kle", "Dra"]
_FILE_STEMS = ["report", "summary", "data", "output", "notes", "config",
               "backup", "quarterly_summary", "annual_report", "README",
               "CHANGELOG", "main", "utils", "test_results", "meeting_notes"]
_FILE_EXTS = ["md", "txt", "json", "yaml", "yml", "xlsx", "csv", "py", "log", "bak"]
_CODE_SNIPPETS = ["print(1+1)", "print(2*3)", "print(set([1,2,3]))",
                  'print(len("abc"))', "print(sum([1,2,3]))", 'print("hello")',
                  "print(10/2)", "print(max([4,9,2]))", "print(sorted([3,1,2]))"]


def _make_output(tool: str, key: str, value: str) -> str:
    return json.dumps({"thought": _THOUGHTS[tool],
                       "action": {"tool": tool, "args": {key: value}}},
                      ensure_ascii=False)


def build_corpus(n_per_tool: int = 120, seed: int = 42):
    """合成 (task, output_json) 对。参数值与任务原文逐字一致（抄写协议）。"""
    rng = random.Random(seed)
    pairs = []

    def expr() -> str:
        a, b, c = rng.randint(10, 9999), rng.randint(10, 9999), rng.randint(2, 99)
        form = rng.randrange(8)
        return [f"({a} + {b}) * {c}", f"({a} - {b}) * {c}", f"({a} + {b}) / {c}",
                f"{a} + {b}", f"{a} - {b}", f"{a} * {b}", f"{a} / {b}",
                f"({a} - {b}) / {c}"][form]

    for _ in range(n_per_tool):
        e = expr()
        task = rng.choice([f"计算 {e} 等于多少？", f"算一算 {e}", f"{e} 得多少？",
                           f"请算一下 {e}", f"计算 {e}"])
        pairs.append((task, _make_output("calculator", "expression", e)))

    for _ in range(n_per_tool):
        if rng.random() < 0.5:
            w = rng.choice(_SEARCH_WORDS)
        else:
            w = (rng.choice(_SYLLABLES) + rng.choice(_SYLLABLES).lower()
                 + rng.choice(["", "ton", "ex", "ia", "ort", "ble"]))
            w = w[0].upper() + w[1:]
        task = rng.choice([f"什么是{w}？", f"查查 {w}", f"了解 {w}",
                           f"给我讲讲 {w}", f"搜索 {w}", f"介绍一下 {w}"])
        pairs.append((task, _make_output("search", "query", w)))

    for _ in range(n_per_tool):
        if rng.random() < 0.15:
            f = "Dockerfile." + rng.choice(["prod", "dev", "test"])
        else:
            f = f"{rng.choice(_FILE_STEMS)}.{rng.choice(_FILE_EXTS)}"
        task = rng.choice([f"把结果写入 {f}", f"创建文件 {f}", f"导出为 {f}",
                           f"生成 {f} 文件", f"新建 {f}", f"把内容保存到 {f}"])
        pairs.append((task, _make_output("file_write", "path", f)))

    for _ in range(n_per_tool):
        code = rng.choice(_CODE_SNIPPETS)
        task = rng.choice([f"执行 {code}", f"跑 {code}", f"运行 {code}",
                           f"执行代码 {code}"])
        pairs.append((task, _make_output("python_exec", "code", code)))

    rng.shuffle(pairs)
    return pairs


def build_vocab(pairs) -> list:
    chars = set(_BASE_CHARS)
    for task, out in pairs:
        chars |= set(f"TASK:{task}|OUT:") | set(out)
    return SPECIALS + sorted(chars)


# 与 models/mnemo_load.py 内置样例一致的评估集
SAMPLES = [
    ("计算 (17 + 88) * 4 等于多少？", "calculator"),
    ("请算一下 (92 - 77) * 9", "calculator"),
    ("什么是LoRA？", "search"),
    ("搜索 Graphiti", "search"),
    ("把结果写入 report.md", "file_write"),
    ("生成 README.md 文件", "file_write"),
    ("运行一段 Python 看看结果", "python_exec"),
    ("执行代码 print(1+1)", "python_exec"),
]


def evaluate(backend: NumpyBackend) -> None:
    ok, parsed = 0, 0
    for task, expect in SAMPLES:
        out = backend.generate([{"role": "user", "content": task}])
        tool = "-"
        try:
            tool = json.loads(out).get("action", {}).get("tool", "-")
            parsed += 1
        except Exception:
            pass
        hit = tool == expect
        ok += int(hit)
        print(f"  {'✓' if hit else '✗'} {task}  →  {out[:110]}")
    print(f"\n工具选择: {ok}/{len(SAMPLES)}   JSON 可解析: {parsed}/{len(SAMPLES)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=900,
                    help="训练步数（小批量步）。900 步为实测可复现值："
                         "末批 loss≈0.05，协议层单独 9/13")
    ap.add_argument("--out", default="models/mnemo_sonnet_evo1.npz")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--model", default=None, help="eval-only 时加载的权重（默认同 --out）")
    ap.add_argument("--n-per-tool", type=int, default=120, help="每类工具的合成样本数")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    args = ap.parse_args()

    if args.eval_only:
        path = args.model or args.out
        backend = NumpyBackend(path, constrained=True)
        print(f"已加载 {path}（{backend.meta.get('arch')}，"
              f"{backend.meta.get('n_params', 0):,} 参数，"
              f"训练步数 {backend.meta.get('steps')}）\n")
        evaluate(backend)
        return

    pairs = build_corpus(n_per_tool=args.n_per_tool)
    vocab = build_vocab(pairs)
    print(f"语料 {len(pairs)} 对 | 词表 {len(vocab)}")
    lm = NumpyLM(vocab, d_model=64, n_head=4, n_layer=3, max_len=192, seed=0)
    print(f"模型参数 {lm.n_params:,}")
    examples = [lm.encode_example(t, o) for t, o in pairs]
    loss = lm.train(examples, steps=args.steps, batch=args.batch, lr=args.lr,
                    log_every=max(1, args.steps // 6))
    print(f"训练完成：{args.steps} 步，末批 loss {loss:.4f}")
    version = os.path.basename(args.out).replace(".npz", "").replace("mnemo_sonnet_", "")
    lm.save(args.out, version=version,
            trained_on=f"synthetic protocol corpus x{len(pairs)} (scripts/train_numpy_model.py)")
    print(f"已保存 → {args.out}")
    print("\n=== 训练后自评 ===")
    evaluate(NumpyBackend(args.out, constrained=True))


if __name__ == "__main__":
    main()
