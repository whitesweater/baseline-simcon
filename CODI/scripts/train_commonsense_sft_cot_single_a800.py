#!/usr/bin/env python3
"""Train/evaluate CommonsenseQA explicit CoT SFT with PEFT LoRA.

This script intentionally mirrors the myy/Coconut COT-SFT semantics
(cot=True, coconut=False, no latent tokens) while using the CODI cached
CommonsenseQA-GPT4omini dataset and answer-letter evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

CHOICES = set("ABCDE")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CommonsenseQA SFT-CoT single-A800 trainer/evaluator")
    p.add_argument("--target", required=True, choices=["qwen3_06b", "gpt2", "llama3b"])
    p.add_argument("--model_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--result_dir", required=True)
    p.add_argument("--run_name", required=True)
    p.add_argument("--dataset", default="zen-E/CommonsenseQA-GPT4omini")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--model_max_length", type=int, default=512)
    p.add_argument("--num_train_epochs", type=float, default=8.0)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--per_device_train_batch_size", type=int, default=32)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--per_device_eval_batch_size", type=int, default=32)
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--lora_r", type=int, default=128)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--save_total_limit", type=int, default=3)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--max_train_samples", type=int, default=0)
    p.add_argument("--max_eval_samples", type=int, default=0)
    p.add_argument("--skip_train", action="store_true")
    p.add_argument("--eval_only_adapter", default="")
    return p.parse_args()


def prompt_for(question: str) -> str:
    return question.strip().replace("  ", " ") + "\nLet's think step by step.\n"


def response_for(cot: str, answer: str) -> str:
    cot = (cot or "").strip()
    if cot:
        return cot + "\nThe answer is: " + str(answer).strip()
    return "The answer is: " + str(answer).strip()


class SftCotDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], tokenizer, max_length: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        ex = self.rows[idx]
        prompt = prompt_for(ex["question"])
        response = response_for(ex.get("cot", ""), ex["answer"]) + self.tokenizer.eos_token
        prompt_ids = self.tokenizer(prompt, add_special_tokens=True)["input_ids"]
        response_ids = self.tokenizer(response, add_special_tokens=False)["input_ids"]
        input_ids = prompt_ids + response_ids
        labels = [-100] * len(prompt_ids) + response_ids
        if len(input_ids) > self.max_length:
            input_ids = input_ids[: self.max_length]
            labels = labels[: self.max_length]
            # Keep at least one supervised token; if a pathological prompt consumes all budget,
            # supervise the final token rather than crashing Trainer.
            if all(x == -100 for x in labels) and input_ids:
                labels[-1] = input_ids[-1]
        return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids)}


@dataclass
class DataCollator:
    tokenizer: Any

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        pad_id = self.tokenizer.pad_token_id
        batch_input, batch_mask, batch_labels = [], [], []
        for f in features:
            n = max_len - len(f["input_ids"])
            batch_input.append(f["input_ids"] + [pad_id] * n)
            batch_mask.append(f["attention_mask"] + [0] * n)
            batch_labels.append(f["labels"] + [-100] * n)
        return {
            "input_ids": torch.tensor(batch_input, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def choose_lora_targets(model) -> List[str]:
    module_names = {name.split(".")[-1] for name, _ in model.named_modules()}
    if {"q_proj", "v_proj"}.issubset(module_names):
        candidates = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    elif "c_attn" in module_names:
        candidates = ["c_attn", "c_proj", "c_fc"]
    else:
        candidates = ["q_proj", "v_proj"]
    selected = [x for x in candidates if x in module_names]
    if not selected:
        raise RuntimeError(f"Could not infer LoRA target modules from model modules; sample={sorted(list(module_names))[:50]}")
    return selected


def load_tokenizer(model_path: str):
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=False, local_files_only=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.model_max_length = max(getattr(tok, "model_max_length", 0) or 0, 512)
    return tok


def load_base_model(model_path: str, bf16: bool):
    dtype = torch.bfloat16 if bf16 else torch.float16
    return AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        local_files_only=True,
        trust_remote_code=True,
        device_map=None,
    )


def extract_choice(text: str) -> Optional[str]:
    # Decode only newly generated tokens, so A-E letters from the prompt choices are not visible here.
    patterns = [
        r"(?:the\s+)?answer\s+is\s*[:：]?\s*\(?\s*([A-E])\b",
        r"答案\s*[:：]?\s*([A-E])\b",
        r"(?:^|\n)\s*([A-E])\s*(?:$|[\).,:：\n])",
        r"\b([A-E])\b",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            c = m.group(1).upper()
            if c in CHOICES:
                return c
    return None


def batched(seq: List[Any], n: int):
    for i in range(0, len(seq), n):
        yield i, seq[i : i + n]


def evaluate(model, tokenizer, eval_rows: List[Dict[str, Any]], batch_size: int, max_new_tokens: int, result_dir: Path, run_name: str) -> Dict[str, Any]:
    result_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.padding_side = "left"
    model.eval()
    device = next(model.parameters()).device
    correct = 0
    total = 0
    total_output_tokens = 0
    pred_path = result_dir / "predictions.jsonl"
    started = time.time()
    with pred_path.open("w", encoding="utf-8") as out_f:
        for start_idx, rows in batched(eval_rows, batch_size):
            prompts = [prompt_for(r["question"]) for r in rows]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            prompt_lens = enc["attention_mask"].sum(dim=1).tolist()
            with torch.no_grad():
                generated = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
            for j, row in enumerate(rows):
                # With left padding, generated[j, enc.input_ids.shape[1]:] is the continuation.
                new_tokens = generated[j, enc["input_ids"].shape[1] :]
                text = tokenizer.decode(new_tokens, skip_special_tokens=True)
                pred = extract_choice(text)
                gold = str(row["answer"]).strip().upper()
                is_correct = pred == gold
                correct += int(is_correct)
                total += 1
                total_output_tokens += int(new_tokens.numel())
                out_f.write(json.dumps({
                    "idx": start_idx + j,
                    "gold": gold,
                    "pred": pred,
                    "correct": is_correct,
                    "output": text,
                    "question": row["question"],
                }, ensure_ascii=False) + "\n")
    elapsed = time.time() - started
    acc = correct / total if total else 0.0
    summary_dir = result_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    csv_path = summary_dir / "all_results.csv"
    row = {
        "model": run_name,
        "dataset": "commonsense",
        "run_id": "0",
        "accuracy": f"{acc}",
        "total_samples": str(total),
        "correct": str(correct),
        "elapsed_time_sec": f"{elapsed}",
        "ms_per_sample": f"{elapsed * 1000 / total:.1f}" if total else "0",
        "avg_output_tokens": f"{total_output_tokens / total:.1f}" if total else "0",
        "timestamp": time.strftime("%Y%m%d_%H%M%S"),
    }
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    summary = {
        "target": run_name,
        "accuracy": acc,
        "accuracy_percent": acc * 100,
        "correct": correct,
        "total": total,
        "csv": str(csv_path),
        "predictions": str(pred_path),
        "validated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    (result_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if correct > 0 and total > 0 and acc > 0:
        (result_dir / "success.marker").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("EVAL_SUMMARY", json.dumps(summary, ensure_ascii=False))
    return summary


def main() -> None:
    args = parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    result_dir = Path(args.result_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    print("CONFIG", json.dumps(vars(args), ensure_ascii=False, indent=2))
    ds = load_dataset(args.dataset)
    train_rows = list(ds["train"])
    eval_rows = list(ds["validation"])
    if args.max_train_samples and args.max_train_samples > 0:
        train_rows = train_rows[: args.max_train_samples]
    if args.max_eval_samples and args.max_eval_samples > 0:
        eval_rows = eval_rows[: args.max_eval_samples]
    print(f"DATA train={len(train_rows)} validation={len(eval_rows)}")

    tokenizer = load_tokenizer(args.model_path)
    tokenizer.padding_side = "right"

    adapter_dir = Path(args.eval_only_adapter) if args.eval_only_adapter else output_dir / "final_adapter"
    if args.skip_train:
        model = load_base_model(args.model_path, args.bf16)
        model = PeftModel.from_pretrained(model, str(adapter_dir), local_files_only=True)
        model.to("cuda")
    else:
        model = load_base_model(args.model_path, args.bf16)
        if args.gradient_checkpointing:
            model.config.use_cache = False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        targets = choose_lora_targets(model)
        print(f"LORA_TARGETS {targets}")
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=targets,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()
        train_dataset = SftCotDataset(train_rows, tokenizer, args.model_max_length)
        collator = DataCollator(tokenizer)
        targs = TrainingArguments(
            output_dir=str(output_dir),
            overwrite_output_dir=False,
            do_train=True,
            per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            num_train_epochs=args.num_train_epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            lr_scheduler_type="cosine",
            logging_steps=args.logging_steps,
            save_strategy="epoch",
            save_total_limit=args.save_total_limit,
            bf16=args.bf16,
            fp16=not args.bf16,
            report_to=[],
            remove_unused_columns=False,
            dataloader_num_workers=2,
            dataloader_pin_memory=True,
            gradient_checkpointing=args.gradient_checkpointing,
        )
        trainer = Trainer(model=model, args=targs, train_dataset=train_dataset, data_collator=collator, tokenizer=tokenizer)
        started = time.time()
        train_result = trainer.train()
        train_metrics = train_result.metrics
        train_metrics["train_wall_time_sec"] = time.time() - started
        trainer.save_model(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        (output_dir / "train_metrics.json").write_text(json.dumps(train_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("TRAIN_METRICS", json.dumps(train_metrics, ensure_ascii=False))
        model.config.use_cache = True
        model.to("cuda")

    summary = evaluate(model, tokenizer, eval_rows, args.per_device_eval_batch_size, args.max_new_tokens, result_dir, args.run_name)
    if summary["correct"] <= 0 or summary["total"] <= 0 or summary["accuracy"] <= 0:
        raise SystemExit(f"Invalid/zero eval result: {summary}")


if __name__ == "__main__":
    main()
