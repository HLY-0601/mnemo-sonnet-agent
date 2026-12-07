#!/usr/bin/env python3
"""真基座 LoRA 微调：用进化闭环产出的 SFT 数据训练协议层。

    python scripts/train_lora.py --sft data/evolution/sft.jsonl \
        --base Qwen/Qwen2.5-0.5B-Instruct --out models/mnemo_lora

需要 torch / transformers / peft 环境；缺依赖直接退出，不降级。
SFT 数据来自 scripts/evolve.py（data/evolution/sft.jsonl，JSONL 每行一条）。

⚠️ 本文件未实测：本机无 torch 环境，仅通过 py_compile 语法检查。
   首次实跑前请核对：
   - transformers 的 apply_chat_template 对 pad 的处理（建议强制
     tokenizer.pad_token = tokenizer.eos_token）；
   - 显卡分不清时把 device_map 改 "cpu" 先跑通 1 步；
   - save_pretrained 后的 adapter 用 ModelBackend.reload() 指向该目录。
"""
from __future__ import annotations

import argparse
import json
import os

def load_sft(path: str) -> list:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", default="data/evolution/sft.jsonl")
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="models/mnemo_lora")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    args = ap.parse_args()

    try:
        import torch
        from transformers import (AutoModelForCausalLM, AutoTokenizer,
                                  TrainingArguments, Trainer)
        from peft import LoraConfig, get_peft_model
    except ImportError as e:
        raise SystemExit(
            f"缺少依赖：{e.name}。本脚本需要 torch / transformers / peft：\n"
            "  pip install torch transformers peft datasets")

    rows = load_sft(args.sft)
    if not rows:
        raise SystemExit(f"SFT 数据为空：{args.sft}（先跑 scripts/evolve.py）")
    print(f"SFT 样本 {len(rows)} 条，基座 {args.base}")

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32)
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    def collate(batch):
        from torch.nn.utils.rnn import pad_sequence
        input_ids, labels = [], []
        for item in batch:
            ids = tok(item["prompt"]).input_ids
            tgt = tok(item["response"] + tok.eos_token, add_special_tokens=False).input_ids
            full = ids + tgt
            input_ids.append(torch.tensor(full[:-1], dtype=torch.long))
            labels.append(torch.tensor(full[1:], dtype=torch.long))
        padding = Pad to the right with pad token id
        out_ids = pad_sequence(input_ids, batch_first=True, padding_value=tok.pad_token_id)
        out_lab = pad_sequence(labels, batch_first=True, padding_value=-100)
        return {"input_ids": out_ids, "labels": out_lab,
                "attention_mask": (out_ids != tok.pad_token_id).long()}

    class ListDS(torch.utils.data.Dataset):
        def __init__(self, data):
            self.data = data
        def __len__(self):
            return len(self.data)
        def __getitem__(self, i):
            return self.data[i]

    targs = TrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        logging_steps=5, save_strategy="no", report_to=[], fp16=torch.cuda.is_available())
    trainer = Trainer(model=model, args=targs, train_dataset=ListDS(rows), data_collator=collate)
    trainer.train()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"已保存 LoRA adapter → {args.out}")


if __name__ == "__main__":
    main()
