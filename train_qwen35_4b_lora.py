#!/usr/bin/env python3
"""
BF16 LoRA Fine-Tuning & Paired Evaluation for Qwen/Qwen3.5-4B on Agro Route Lab (EN/RU).
Hardware: NVIDIA GeForce RTX 5060 Ti 16 GB VRAM (PyTorch CUDA, bfloat16, PEFT LoRA).
"""
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from train_and_eval_lora import (
    DATA_PATH,
    OUT_DIR,
    SYSTEM_PROMPT,
    make_target_json,
    make_user_prompt,
    mcnemar_exact_p,
    score_prediction,
)

MODEL_ID = os.environ.get("LORA_MODEL_PATH", "Qwen/Qwen3.5-4B")
ADAPTER_DIR = OUT_DIR / "adapter_qwen35_4b"


def apply_chat(tokenizer, msgs, add_generation_prompt: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)


@torch.no_grad()
def evaluate_split(model, tokenizer, rows: list[dict], batch_size: int = 8) -> tuple[dict, list[dict]]:
    model.eval()
    orig_padding = tokenizer.padding_side
    tokenizer.padding_side = "left"
    prompts = []
    for r in rows:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": make_user_prompt(r)},
        ]
        prompts.append(apply_chat(tokenizer, msgs, add_generation_prompt=True))

    results = []
    t0 = time.time()
    total_new_tokens = 0
    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i : i + batch_size]
        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        gen_ids = out[:, in_len:]
        total_new_tokens += int((gen_ids != tokenizer.pad_token_id).sum().item())
        decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        for row, pred in zip(rows[i : i + batch_size], decoded):
            if "</think>" in pred:
                pred = pred.split("</think>", 1)[1].strip()
            res = score_prediction(row, pred)
            res["id"] = row.get("id")
            res["category"] = row.get("category")
            res["language"] = row.get("language")
            results.append(res)
    elapsed = time.time() - t0
    tokenizer.padding_side = orig_padding

    n = len(results)
    by_cat = defaultdict(lambda: [0, 0])
    by_lang = defaultdict(lambda: [0, 0])
    for r in results:
        by_cat[r["category"]][1] += 1
        by_cat[r["category"]][0] += int(r["task_ok"])
        by_lang[r["language"]][1] += 1
        by_lang[r["language"]][0] += int(r["task_ok"])

    summary = {
        "n": n,
        "json_valid_pct": round(100 * sum(r["json_ok"] for r in results) / n, 1),
        "action_acc_pct": round(100 * sum(r["action_ok"] for r in results) / n, 1),
        "task_acc_pct": round(100 * sum(r["task_ok"] for r in results) / n, 1),
        "correct": sum(r["task_ok"] for r in results),
        "elapsed_sec": round(elapsed, 2),
        "tokens_per_sec": round(total_new_tokens / max(elapsed, 1e-6), 1),
        "by_category": {k: f"{v[0]}/{v[1]} ({round(100*v[0]/v[1], 1)}%)" for k, v in sorted(by_cat.items())},
        "by_language": {k: f"{v[0]}/{v[1]} ({round(100*v[0]/v[1], 1)}%)" for k, v in sorted(by_lang.items())},
    }
    return summary, results


def build_sft_examples(tokenizer, rows: list[dict], max_len: int = 768):
    examples = []
    for r in rows:
        prompt_msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": make_user_prompt(r)},
        ]
        full_msgs = prompt_msgs + [{"role": "assistant", "content": make_target_json(r)}]
        prompt_str = apply_chat(tokenizer, prompt_msgs, add_generation_prompt=True)
        full_str = apply_chat(tokenizer, full_msgs, add_generation_prompt=False)
        prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_str, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
        labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[min(len(prompt_ids), len(full_ids)):]
        if any(x != -100 for x in labels):
            examples.append((full_ids, labels))
    return examples


@torch.no_grad()
def compute_eval_loss(model, examples, pad_id: int, batch_size: int = 2) -> float:
    model.eval()
    losses = []
    for i in range(0, len(examples), batch_size):
        batch = examples[i : i + batch_size]
        ml = max(len(x[0]) for x in batch)
        input_ids = torch.tensor([x[0] + [pad_id] * (ml - len(x[0])) for x in batch], device=model.device)
        attn = (input_ids != pad_id).long()
        labels = torch.tensor([x[1] + [-100] * (ml - len(x[1])) for x in batch], device=model.device)
        out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
        losses.append(float(out.loss.item()))
    return round(sum(losses) / max(len(losses), 1), 4)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    rows = [json.loads(l) for l in DATA_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_rows = [r for r in rows if r.get("split") == "train"]
    dev_rows = [r for r in rows if r.get("split") == "dev"]
    test_rows = [r for r in rows if r.get("split") == "test"]
    print(f"[Qwen3.5-4B LoRA] train={len(train_rows)}, dev={len(dev_rows)}, test={len(test_rows)}", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )

    print("\n=== 1. BASELINE EVAL (Qwen3.5-4B bf16, test n=90) ===", flush=True)
    base_summary, base_details = evaluate_split(model, tokenizer, test_rows, batch_size=8)
    print("BASELINE:", json.dumps(base_summary, ensure_ascii=False), flush=True)

    print("\n=== 2. BF16 LoRA FINE-TUNING (r=16, alpha=32, all-linear, 3 epochs) ===", flush=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)", flush=True)

    train_ex = build_sft_examples(tokenizer, train_rows)
    dev_ex = build_sft_examples(tokenizer, dev_rows)

    epochs = 3
    batch_size = 1
    grad_accum = 8
    lr = 2e-4
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    total_steps = math.ceil(len(train_ex) / (batch_size * grad_accum)) * epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=1e-5)

    torch.cuda.reset_peak_memory_stats()
    t_train = time.time()
    history = []
    init_dev_loss = compute_eval_loss(model, dev_ex, tokenizer.pad_token_id)
    print(f"Epoch 0 | dev_loss={init_dev_loss}", flush=True)

    rng = random.Random(42)
    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_ex)))
        rng.shuffle(order)
        opt.zero_grad()
        ep_losses = []
        for step_idx, start in enumerate(range(0, len(order), batch_size), 1):
            batch = [train_ex[j] for j in order[start : start + batch_size]]
            ml = max(len(x[0]) for x in batch)
            pad_id = tokenizer.pad_token_id
            input_ids = torch.tensor([x[0] + [pad_id] * (ml - len(x[0])) for x in batch], device=model.device)
            attn = (input_ids != pad_id).long()
            labels = torch.tensor([x[1] + [-100] * (ml - len(x[1])) for x in batch], device=model.device)
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            loss = out.loss / grad_accum
            loss.backward()
            ep_losses.append(float(out.loss.item()))
            if step_idx % grad_accum == 0 or start + batch_size >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
        train_loss = round(sum(ep_losses) / max(len(ep_losses), 1), 4)
        dev_loss = compute_eval_loss(model, dev_ex, tokenizer.pad_token_id)
        history.append({"epoch": ep, "train_loss": train_loss, "dev_loss": dev_loss})
        print(f"Epoch {ep}/{epochs} | train_loss={train_loss} | dev_loss={dev_loss}", flush=True)

    train_sec = round(time.time() - t_train, 1)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_DIR))
    adapter_mb = round(sum(f.stat().st_size for f in ADAPTER_DIR.rglob("*") if f.is_file()) / (1024 * 1024), 2)
    print(f"Training done in {train_sec}s | Peak VRAM: {peak_vram_mb} MB | Adapter: {adapter_mb} MB", flush=True)

    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    print("\n=== 3. POST-LoRA EVAL (Qwen3.5-4B + LoRA, test n=90) ===", flush=True)
    lora_summary, lora_details = evaluate_split(model, tokenizer, test_rows, batch_size=8)
    print("LORA:", json.dumps(lora_summary, ensure_ascii=False), flush=True)

    both_ok = sum(1 for a, b in zip(base_details, lora_details) if a["task_ok"] and b["task_ok"])
    base_only = sum(1 for a, b in zip(base_details, lora_details) if a["task_ok"] and not b["task_ok"])
    lora_only = sum(1 for a, b in zip(base_details, lora_details) if not a["task_ok"] and b["task_ok"])
    both_fail = sum(1 for a, b in zip(base_details, lora_details) if not a["task_ok"] and not b["task_ok"])
    pval = mcnemar_exact_p(base_only, lora_only)

    report = {
        "model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "pytorch": torch.__version__,
        "splits": {"train": len(train_rows), "dev": len(dev_rows), "test": len(test_rows)},
        "lora_config": {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear", "dtype": "bfloat16", "epochs": epochs, "lr": lr},
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100 * trainable / total, 2),
        "init_dev_loss": init_dev_loss,
        "history": history,
        "train_sec": train_sec,
        "peak_vram_mb": peak_vram_mb,
        "adapter_mb": adapter_mb,
        "baseline_test": base_summary,
        "lora_test": lora_summary,
        "delta_task_acc_pp": round(lora_summary["task_acc_pct"] - base_summary["task_acc_pct"], 1),
        "mcnemar": {"both_ok": both_ok, "base_only": base_only, "lora_only": lora_only, "both_fail": both_fail, "exact_p_value": pval},
    }
    (OUT_DIR / "eval_report_qwen35_4b.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = f"""# Qwen3.5-4B BF16 LoRA Report (Agro Route Lab, RTX 5060 Ti 16 GB)

- **Base model:** `{MODEL_ID}` (`bfloat16`, `gradient_checkpointing`)
- **LoRA:** `r=16, alpha=32, all-linear` (`{trainable:,}` params = `{report['trainable_pct']}%`), 3 epochs, cosine LR `2e-4`
- **Cost:** `{train_sec}s` training | Peak VRAM `{peak_vram_mb} MB` | Adapter `{adapter_mb} MB`
- **Dev loss:** `{init_dev_loss}` -> `{history[0]['dev_loss']}` -> `{history[1]['dev_loss']}` -> `{history[2]['dev_loss']}`

## Held-Out Test (`n=90`)
- **Baseline (`Qwen3.5-4B` bf16):** Task Acc **{base_summary['task_acc_pct']}%** ({base_summary['correct']}/90) | JSON {base_summary['json_valid_pct']}% | Action {base_summary['action_acc_pct']}%
- **After LoRA (3 ep):** Task Acc **{lora_summary['task_acc_pct']}%** ({lora_summary['correct']}/90) | JSON {lora_summary['json_valid_pct']}% | Action {lora_summary['action_acc_pct']}%
- **Delta:** **{report['delta_task_acc_pp']:+.1f} pp** | **McNemar:** `lora_only={lora_only}`, `base_only={base_only}`, `p={pval}`
- **Baseline by category:** `{json.dumps(base_summary['by_category'], ensure_ascii=False)}`
- **LoRA by category:** `{json.dumps(lora_summary['by_category'], ensure_ascii=False)}`
- **Baseline by lang:** `{json.dumps(base_summary['by_language'], ensure_ascii=False)}`
- **LoRA by lang:** `{json.dumps(lora_summary['by_language'], ensure_ascii=False)}`
"""
    (OUT_DIR / "REPORT_QWEN35_4B.md").write_text(md, encoding="utf-8")
    print("\n=== DONE! SAVED REPORT_QWEN35_4B.md ===", flush=True)


if __name__ == "__main__":
    main()
