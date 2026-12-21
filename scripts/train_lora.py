#!/usr/bin/env python3
"""真基座 LoRA 微调：用进化闭环产出的 SFT 数据训练适配器。

    python scripts/train_lora.py --model Qwen/Qwen2.5-0.5B-Instruct \
        --data data/evolution/sft.jsonl --out data/evolution/adapter_1

数据格式与 sea/evolution 的 SFTBuilder 输出一致：每行一个 JSON，
{"messages": [{"role": ..., "content": ...}, ...], "meta": {...}}。
训练完的适配器可由 sea.model.local.HFBackend(model, adapter_path=...)
加载，或经 FusedAgent.hot_swap 热换。

训练目标只算 assistant 段的 loss（user / observation 段 label
置 -100），超长样本整条丢弃、不截断（截断会把 final 答案切掉
还拿残缺目标训练）。

⚠️ 未实测：本脚本编写环境无 torch / transformers / peft，未能真实
运行验证（仅通过 py_compile 语法检查与纯逻辑单测）。在装好依赖的
机器上首次运行时，请先用小数据冒烟。依赖：torch, transformers,
peft, accelerate。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _load_jsonl(path: str):
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"SFT 数据第 {i} 行不是合法 JSON: {e}")
    return rows


def _render(tokenizer, messages) -> str:
    """优先用基座自带的 chat template；没有就退回简单的角色拼接。"""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=False)
    parts = [f"{m['role']}: {m['content']}" for m in messages]
    text = "\n".join(parts)
    eos = getattr(tokenizer, "eos_token", None)
    if eos:
        text += eos
    return text


def _assistant_spans(text: str, messages):
    """assistant 内容在渲染文本中的字符区间（顺序查找，找不到返回 None）。"""
    spans, pos = [], 0
    for m in messages:
        if m.get("role") != "assistant":
            continue
        content = m.get("content") or ""
        if not content:
            continue
        i = text.find(content, pos)
        if i < 0:
            return None
        spans.append((i, i + len(content)))
        pos = i + len(content)
    return spans or None


def _encode_example(tokenizer, messages, max_len: int):
    """编码一条样本，返回 ({"input_ids","labels"}, None) 或 (None, 丢弃原因)。

    labels 只在 assistant 段（及其紧随的 EOS/im_end）有值，
    其余 -100；总长超过 max_len 整条丢弃，不截断。
    """
    if not isinstance(messages, list) or not messages:
        return None, "invalid"
    for m in messages:
        if not isinstance(m, dict) or not isinstance(m.get("content"), str) \
                or m.get("role") not in ("system", "user", "assistant"):
            return None, "invalid"
    text = _render(tokenizer, messages)
    spans = _assistant_spans(text, messages)
    if spans is None:
        return None, "invalid"
    try:
        enc = tokenizer(text, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        offsets = enc.get("offset_mapping")
    except Exception:
        enc = tokenizer(text)
        ids = list(enc["input_ids"])
        offsets = None
    if len(ids) > max_len:
        return None, "too_long"
    labels = [-100] * len(ids)
    if offsets and len(offsets) == len(ids):
        for s, e in spans:
            for i, (a, b) in enumerate(offsets):
                if a == b:  # BOS 等特殊 token，无字符区间
                    continue
                if a < e and b > s:  # 与 assistant 段重叠
                    labels[i] = ids[i]
            # 紧随 assistant 段的 EOS / im_end 也要学（学会停）。
            for i, (a, b) in enumerate(offsets):
                if a >= e:
                    seg = text[a:b]
                    if ids[i] == getattr(tokenizer, "eos_token_id", None) \
                            or seg in ("<|im_end|>", "<|endoftext|>",
                                       "</s>", "<eos>"):
                        labels[i] = ids[i]
                    break
    else:
        # 无 offset mapping 的慢速 tokenizer：用前缀 token 数定位
        # （边界 token 合并可能差一位，属可接受近似）。
        for s, e in spans:
            start = len(tokenizer(text[:s])["input_ids"])
            end = len(tokenizer(text[:e])["input_ids"])
            for i in range(start, min(end, len(ids))):
                labels[i] = ids[i]
            if end < len(ids) and ids[end] == getattr(
                    tokenizer, "eos_token_id", None):
                labels[end] = ids[end]
    if all(v == -100 for v in labels):
        return None, "invalid"
    return {"input_ids": ids, "labels": labels}, None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--data", default="data/evolution/sft.jsonl")
    ap.add_argument("--out", default="data/evolution/adapter_1")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    args = ap.parse_args()
    for name in ("epochs", "lr", "batch", "max_len", "lora_r", "lora_alpha"):
        if getattr(args, name) <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} 必须为正数")
    # evolve.py 把 sft.jsonl 写在 ROOT 下；相对路径在 cwd 找不到时锚 ROOT。
    if not os.path.isabs(args.data) and not os.path.exists(args.data):
        anchored = os.path.join(ROOT, args.data)
        if os.path.exists(anchored):
            args.data = anchored

    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import (AutoModelForCausalLM, AutoTokenizer,
                                  Trainer, TrainingArguments)
    except ImportError as e:
        raise SystemExit(
            f"缺少依赖（{e.name}）。请先安装：pip install torch transformers peft accelerate\n"
            "注意：本脚本未经实测，首次运行请先小数据冒烟。")

    rows = _load_jsonl(args.data)
    if not rows:
        raise SystemExit(f"SFT 数据为空：{args.data}（先跑 scripts/evolve.py 产出）")
    print(f"SFT 样本 {len(rows)} 条 | 基座 {args.model}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32)
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))

    # 预编码：只 assistant 算 loss；超长/无效样本整条丢弃并报数。
    encoded, dropped = [], {"too_long": 0, "invalid": 0}
    for row in rows:
        item, reason = _encode_example(
            tokenizer, row.get("messages") if isinstance(row, dict) else None,
            args.max_len)
        if item is None:
            dropped[reason] = dropped.get(reason, 0) + 1
        else:
            encoded.append(item)
    print(f"可用样本 {len(encoded)} 条"
          f"（丢弃超长 {dropped['too_long']}、无效 {dropped['invalid']}；"
          f"max_len={args.max_len}，只 assistant 段算 loss）")
    if not encoded:
        raise SystemExit(
            "没有可用样本（全部超长或无效）；调大 --max-len 或检查 SFT 数据")

    class SFTData(torch.utils.data.Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            return self.items[i]

    def collate(batch):
        maxlen = max(len(b["input_ids"]) for b in batch)
        pad = tokenizer.pad_token_id
        input_ids, labels, attn = [], [], []
        for b in batch:
            n = maxlen - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [pad] * n)
            labels.append(b["labels"] + [-100] * n)
            attn.append([1] * len(b["input_ids"]) + [0] * n)
        return {"input_ids": torch.tensor(input_ids),
                "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(attn)}

    trainer = Trainer(
        model=model, train_dataset=SFTData(encoded), data_collator=collate,
        args=TrainingArguments(
            output_dir=args.out, num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch,
            learning_rate=args.lr, logging_steps=5, save_strategy="no",
            report_to=[]))
    trainer.train()
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"适配器已保存 → {args.out}")


if __name__ == "__main__":
    main()
