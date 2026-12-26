#!/usr/bin/env python3
"""
Paired Out-Of-Distribution (OOD) Holdout Evaluation (n=150, 75 EN / 75 RU)
comparing base Qwen3.5-4B (bf16) vs trained BF16 LoRA adapter (adapter_qwen35_4b).
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from train_and_eval_lora import OUT_DIR, mcnemar_exact_p
from train_qwen35_4b_lora import evaluate_split

MODEL_PATH = "Qwen/Qwen3.5-4B"
ADAPTER_DIR = OUT_DIR / "adapter_qwen35_4b"
HOLDOUT_PATH = OUT_DIR / "home_holdout_20261001.jsonl"


def main():
    rows = [json.loads(l) for l in HOLDOUT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[OOD Holdout Eval] n={len(rows)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, device_map="cuda:0")
    print("=== 1. BASE Qwen3.5-4B (bf16) on OOD Holdout (n=150) ===", flush=True)
    base_sum, base_det = evaluate_split(base_model, tokenizer, rows, batch_size=8)
    print("OOD_BASE:", json.dumps(base_sum, ensure_ascii=False), flush=True)

    lora_model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    print("=== 2. Qwen3.5-4B + BF16 LoRA on OOD Holdout (n=150) ===", flush=True)
    lora_sum, lora_det = evaluate_split(lora_model, tokenizer, rows, batch_size=8)
    print("OOD_LORA:", json.dumps(lora_sum, ensure_ascii=False), flush=True)

    both_ok = sum(1 for a, b in zip(base_det, lora_det) if a["task_ok"] and b["task_ok"])
    base_only = sum(1 for a, b in zip(base_det, lora_det) if a["task_ok"] and not b["task_ok"])
    lora_only = sum(1 for a, b in zip(base_det, lora_det) if not a["task_ok"] and b["task_ok"])
    both_fail = sum(1 for a, b in zip(base_det, lora_det) if not a["task_ok"] and not b["task_ok"])
    pval = mcnemar_exact_p(base_only, lora_only)

    out = {
        "split": "home_holdout_20261001",
        "n": len(rows),
        "baseline": base_sum,
        "lora": lora_sum,
        "delta_task_acc_pp": round(lora_sum["task_acc_pct"] - base_sum["task_acc_pct"], 1),
        "mcnemar": {
            "both_ok": both_ok,
            "base_only": base_only,
            "lora_only": lora_only,
            "both_fail": both_fail,
            "exact_p_value": pval,
        },
    }
    (OUT_DIR / "eval_ood_holdout_150.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("OOD_SUMMARY:", json.dumps({"delta_pp": out["delta_task_acc_pp"], "mcnemar": out["mcnemar"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
