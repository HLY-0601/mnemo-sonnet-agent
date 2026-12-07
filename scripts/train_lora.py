#!/usr/bin/env python3
"""真基座 LoRA 微调：用进化闭环产出的 SFT 数据训练适配器。

    python scripts/train_lora.py --model Qwen/Qwen2.5-0.5B-Instruct \
        --data data/evolution/sft.jsonl --out data/evolution/adapter_1

数据格式与 sea/evolution 的 SFTBuilder 输出一致：每行一个 JSON，
{"messages": [{"role": ..., "content": ...}, ...], "meta": {...}}。
训练完的适配器可由 sea.model.local.HFBackend(model, adapter_path=...)
加载，或经 FusedAgent.hot_swap 热换。

⚠️ 未实测：本脚本编写环境无 torch / transformers / peft，未能真实
运行验证（仅通过 py_compile 语法检查）。在装好依赖的机器上首次运行
时，请先用小数据冒烟。依赖：torch, transformers, peft, accelerate。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _load_jsonl(path: str):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _render(tokenizer, messages) -> str:
    """优先用基座自带的 chat template；没有就退回简单的角色拼接。"""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=False)
    parts = []
    for m in messages:
        parts.append(f"{m['role']}: {m['content']}")
    return "\n".join(parts) + "\nassistant:"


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

    class SFTData(torch.utils.data.Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            text = _render(tokenizer, self.rows[i]["messages"])
            enc = tokenizer(text, truncation=True, max_length=args.max_len)
            ids = enc["input_ids"]
            return {"input_ids": ids, "labels": list(ids)}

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
        model=model, train_dataset=SFTData(rows), data_collator=collate,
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
