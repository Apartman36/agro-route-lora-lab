#!/usr/bin/env python3
"""
Reproducible LoRA Fine-Tuning & Paired Evaluation Benchmark on Agro Route Lab (EN/RU).
Hardware: NVIDIA GeForce RTX 5060 Ti 16 GB VRAM (PyTorch CUDA, bfloat16, PEFT LoRA).
"""
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DATA_PATH = Path(r".\benchmark.jsonl")
OUT_DIR = Path(r".")
ADAPTER_DIR = OUT_DIR / "adapter"

SYSTEM_PROMPT = (
    "You are a strict bilingual (EN/RU) agricultural reasoning assistant. "
    "Respond ONLY with a single valid compact JSON object and nothing else: "
    '{"action": "ANSWER", "answer": "<concise answer>"} '
    'or {"action": "ASK_FOR_DATA"} if required data is missing.'
)


def make_user_prompt(row: dict) -> str:
    parts = [f"[Category: {row.get('category', '')} | Lang: {row.get('language', '')}]"]
    ctx = (row.get("context") or "").strip()
    if ctx:
        parts.append(f"Context: {ctx}")
    inp = (row.get("input") or "").strip()
    if inp:
        parts.append(f"Question: {inp}")
    inputs_dict = row.get("inputs")
    if isinstance(inputs_dict, dict) and inputs_dict:
        parts.append(f"Inputs: {json.dumps(inputs_dict, ensure_ascii=False)}")
    return "\n".join(parts)


def make_target_json(row: dict) -> str:
    exp = row.get("expected") or {}
    action = exp.get("action", "ANSWER")
    if action == "ASK_FOR_DATA":
        return json.dumps({"action": "ASK_FOR_DATA"}, ensure_ascii=False)
    if exp.get("numeric") is not None:
        val = exp["numeric"]
        ans = str(int(val)) if isinstance(val, float) and val.is_integer() else str(val)
        return json.dumps({"action": "ANSWER", "answer": ans}, ensure_ascii=False)
    answers = exp.get("answers") or []
    ans = str(answers[0]) if answers else ""
    return json.dumps({"action": "ANSWER", "answer": ans}, ensure_ascii=False)


def normalize_text(s: str) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"[\s\-_.,;:!?\"'()\[\]{}]+", " ", s).strip()
    return s


def parse_json_output(raw: str) -> dict | None:
    raw = raw.strip()
    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{.*?\}", raw, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def score_prediction(row: dict, raw_pred: str) -> dict:
    parsed = parse_json_output(raw_pred)
    json_ok = parsed is not None
    exp = row.get("expected") or {}
    exp_action = exp.get("action", "ANSWER")
    pred_action = (parsed.get("action") if parsed else None)
    action_ok = (pred_action == exp_action)

    scoring = row.get("scoring", "")
    task_ok = False
    if json_ok and action_ok:
        if exp_action == "ASK_FOR_DATA":
            task_ok = True
        else:
            pred_ans = str(parsed.get("answer", "")).strip()
            if scoring == "numeric_tolerance" and exp.get("numeric") is not None:
                m = re.search(r"-?\d+(?:[.,]\d+)?", pred_ans)
                if m:
                    try:
                        pv = float(m.group(0).replace(",", "."))
                        ev = float(exp["numeric"])
                        tol = max(abs(ev) * 0.02, 0.05)
                        task_ok = abs(pv - ev) <= tol
                    except Exception:
                        task_ok = False
            else:
                gold_list = [normalize_text(a) for a in (exp.get("answers") or []) if str(a).strip()]
                pn = normalize_text(pred_ans)
                if scoring == "exact_label":
                    task_ok = pn in gold_list
                else:
                    task_ok = any(g == pn or (g and g in pn) or (pn and pn in g and len(pn) >= 2) for g in gold_list)
    return {"json_ok": json_ok, "action_ok": action_ok, "task_ok": task_ok, "raw": raw_pred[:180]}


@torch.no_grad()
def evaluate_split(model, tokenizer, rows: list[dict], batch_size: int = 16) -> tuple[dict, list[dict]]:
    model.eval()
    orig_padding = tokenizer.padding_side
    tokenizer.padding_side = "left"
    prompts = []
    for r in rows:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": make_user_prompt(r)},
        ]
        prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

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
        prompt_str = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        full_str = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_str, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
        labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[min(len(prompt_ids), len(full_ids)):]
        if any(x != -100 for x in labels):
            examples.append((full_ids, labels))
    return examples


@torch.no_grad()
def compute_eval_loss(model, examples, pad_id: int, batch_size: int = 4) -> float:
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


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided exact binomial test p=0.5
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0
    return round(min(1.0, p), 6)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    rows = [json.loads(l) for l in DATA_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_rows = [r for r in rows if r.get("split") == "train"]
    dev_rows = [r for r in rows if r.get("split") == "dev"]
    test_rows = [r for r in rows if r.get("split") == "test"]
    print(f"Loaded benchmark: train={len(train_rows)}, dev={len(dev_rows)}, test={len(test_rows)}")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )

    print("\n=== 1. BASELINE EVAL (test, n=90) ===")
    base_summary, base_details = evaluate_split(model, tokenizer, test_rows, batch_size=16)
    print("BASELINE:", json.dumps(base_summary, ensure_ascii=False))

    print("\n=== 2. LoRA FINE-TUNING (r=16, alpha=32, bf16, 3 epochs) ===")
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    train_ex = build_sft_examples(tokenizer, train_rows)
    dev_ex = build_sft_examples(tokenizer, dev_rows)

    epochs = 3
    batch_size = 2
    grad_accum = 4
    lr = 2e-4
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    total_steps = math.ceil(len(train_ex) / (batch_size * grad_accum)) * epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=1e-5)

    torch.cuda.reset_peak_memory_stats()
    t_train = time.time()
    history = []
    init_dev_loss = compute_eval_loss(model, dev_ex, tokenizer.pad_token_id)
    print(f"Epoch 0 (before training) | dev_loss={init_dev_loss}")

    import random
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
        print(f"Epoch {ep}/{epochs} | train_loss={train_loss} | dev_loss={dev_loss}")

    train_sec = round(time.time() - t_train, 1)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_DIR))
    adapter_mb = round(sum(f.stat().st_size for f in ADAPTER_DIR.rglob("*") if f.is_file()) / (1024 * 1024), 2)
    print(f"Training done in {train_sec}s | Peak VRAM: {peak_vram_mb} MB | Adapter size: {adapter_mb} MB")

    print("\n=== 3. POST-LoRA EVAL (test, n=90) ===")
    lora_summary, lora_details = evaluate_split(model, tokenizer, test_rows, batch_size=16)
    print("LORA:", json.dumps(lora_summary, ensure_ascii=False))

    # Paired McNemar analysis
    both_ok = sum(1 for a, b in zip(base_details, lora_details) if a["task_ok"] and b["task_ok"])
    base_only = sum(1 for a, b in zip(base_details, lora_details) if a["task_ok"] and not b["task_ok"])
    lora_only = sum(1 for a, b in zip(base_details, lora_details) if not a["task_ok"] and b["task_ok"])
    both_fail = sum(1 for a, b in zip(base_details, lora_details) if not a["task_ok"] and not b["task_ok"])
    pval = mcnemar_exact_p(base_only, lora_only)

    report = {
        "model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "pytorch": torch.__version__,
        "dataset": str(DATA_PATH.name),
        "splits": {"train": len(train_rows), "dev": len(dev_rows), "test": len(test_rows)},
        "lora_config": {"r": 16, "alpha": 32, "dropout": 0.05, "dtype": "bfloat16", "epochs": epochs, "lr": lr},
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
        "delta_json_valid_pp": round(lora_summary["json_valid_pct"] - base_summary["json_valid_pct"], 1),
        "mcnemar": {
            "both_ok": both_ok,
            "base_only": base_only,
            "lora_only": lora_only,
            "both_fail": both_fail,
            "exact_p_value": pval,
        },
    }
    (OUT_DIR / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = f"""# Agro Route Lab — LoRA Fine-Tuning Benchmark (RTX 5060 Ti 16 GB)

- **Base model:** `{MODEL_ID}` (`bfloat16`)
- **Hardware:** `{report['gpu']}` (`PyTorch {report['pytorch']}`)
- **Dataset:** Bilingual EN/RU `benchmark.jsonl` (`train=180`, `dev=90`, strictly held-out `test=90`, 6 reasoning/extraction categories)
- **LoRA config:** `r=16`, `alpha=32`, `dropout=0.05`, all linear attention + MLP projections (`{trainable:,}` trainable params = `{report['trainable_pct']}%`), completion-only SFT, 3 epochs, cosine LR `2e-4`
- **Training cost:** `{train_sec}s` wall-clock, peak VRAM `{peak_vram_mb} MB`, saved adapter `{adapter_mb} MB`

## Paired Evaluation on Held-Out Test (`n=90`)

| Metric | Baseline (`Qwen2.5-1.5B`) | After LoRA (3 ep) | Delta |
|---|---:|---:|---:|
| **Valid JSON rate** | {base_summary['json_valid_pct']}% | {lora_summary['json_valid_pct']}% | {report['delta_json_valid_pp']:+.1f} pp |
| **Action accuracy** | {base_summary['action_acc_pct']}% | {lora_summary['action_acc_pct']}% | {round(lora_summary['action_acc_pct'] - base_summary['action_acc_pct'], 1):+.1f} pp |
| **Task accuracy (strict)** | **{base_summary['task_acc_pct']}%** ({base_summary['correct']}/90) | **{lora_summary['task_acc_pct']}%** ({lora_summary['correct']}/90) | **{report['delta_task_acc_pp']:+.1f} pp** |

- **Paired McNemar test:** `lora_only={lora_only}`, `base_only={base_only}`, `both_ok={both_ok}`, `both_fail={both_fail}`, exact `p={pval}`
- **Dev loss curve:** `epoch 0: {init_dev_loss}` -> `epoch 1: {history[0]['dev_loss']}` -> `epoch 2: {history[1]['dev_loss']}` -> `epoch 3: {history[2]['dev_loss']}`

### Breakdown by Category (Test `n=90`)
- **Baseline:** `{json.dumps(base_summary['by_category'], ensure_ascii=False)}`
- **LoRA:** `{json.dumps(lora_summary['by_category'], ensure_ascii=False)}`

### Breakdown by Language
- **Baseline:** `{json.dumps(base_summary['by_language'], ensure_ascii=False)}`
- **LoRA:** `{json.dumps(lora_summary['by_language'], ensure_ascii=False)}`
"""
    (OUT_DIR / "REPORT.md").write_text(md, encoding="utf-8")
    print("\n=== DONE! REPORT SAVED TO", OUT_DIR / "REPORT.md", "===")


if __name__ == "__main__":
    main()
