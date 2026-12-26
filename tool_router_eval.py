#!/usr/bin/env python3
"""
2-Step Model-Driven Tool Router Evaluation for Agro Route LoRA Lab.

Step 1 (Router): When structured `inputs` are present, Qwen3.5-4B (base adapter
disabled, zero extra VRAM) inspects ONLY the user question, context, and inputs
(never the benchmark category!) and outputs `{"tool": "<name|NONE>"}`.
Step 2 (Executor / LoRA):
  - If a deterministic tool is selected (`gdd`, `vpd`, `et0`, `rain_deficit`,
    `heat_rain_alert`), `agro_tools.execute_tool` validates units/bounds and
    computes the exact answer; on `InputError` it fails closed to `ASK_FOR_DATA`.
  - If `NONE` is selected (or no structured inputs exist), the active LoRA
    adapter (`CE-LoRA` or `DFT-LoRA`) answers directly.

Logs full run metrics and per-sample tool traces into `experiments.sqlite`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from agro_tools import InputError, REQUIRED, execute_tool
from exp_logger import ExperimentLedger
from train_and_eval_lora import (
    OUT_DIR,
    SYSTEM_PROMPT,
    make_user_prompt,
    mcnemar_exact_p,
    parse_json_output,
    score_prediction,
)
from train_qwen35_4b_lora import apply_chat

MODEL_PATH = os.environ.get("LORA_MODEL_PATH", "Qwen/Qwen3.5-4B")

ROUTER_SYSTEM_PROMPT = (
    "You are a strict bilingual (EN/RU) tool router. "
    "Decide if the request requires running a deterministic calculator tool on the provided Inputs.\n"
    "Available tools:\n"
    '- "gdd": calculate Growing Degree Days (tmin, tmax, base).\n'
    '- "vpd": calculate Vapor Pressure Deficit (temperature, rh).\n'
    '- "et0": calculate FAO-56 reference evapotranspiration (temperature, rn, g, u2, es, ea, delta, gamma).\n'
    '- "rain_deficit": calculate precipitation deficit (target, rain).\n'
    '- "heat_rain_alert": evaluate compound heat+rain rule returning ALERT or OK '
    "(daily_min, daily_max, base_c, heat_threshold, daily_rain, rain_target_mm).\n"
    '- "NONE": for rule interpretation, extractive QA, tool-name-only selection, or when no calculator above applies.\n'
    'Respond ONLY with compact JSON: {"tool": "<tool_name_or_NONE>"}'
)

VALID_TOOLS = set(REQUIRED.keys())


def make_router_user_prompt(row: dict) -> str:
    """Strictly non-oracular prompt: omits benchmark category and expected labels."""
    parts = []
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


@torch.no_grad()
def generate_batch(model, tokenizer, prompts: list[str], max_new_tokens: int = 64, batch_size: int = 8) -> tuple[list[str], int]:
    model.eval()
    orig_padding = tokenizer.padding_side
    tokenizer.padding_side = "left"
    outputs: list[str] = []
    total_new_tokens = 0
    for i in range(0, len(prompts), batch_size):
        bp = prompts[i : i + batch_size]
        enc = tokenizer(bp, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        gen_ids = out[:, in_len:]
        total_new_tokens += int((gen_ids != tokenizer.pad_token_id).sum().item())
        decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        for pred in decoded:
            if "</think>" in pred:
                pred = pred.split("</think>", 1)[1].strip()
            outputs.append(pred.strip())
    tokenizer.padding_side = orig_padding
    return outputs, total_new_tokens


def evaluate_with_tool_router(
    peft_model: PeftModel,
    tokenizer,
    rows: list[dict],
    batch_size: int = 8,
) -> tuple[dict, list[dict]]:
    t0 = time.time()
    total_tokens = 0

    # Step 1: Route rows that have non-empty structured `inputs` using base model (adapter disabled)
    routed_indices = [i for i, r in enumerate(rows) if isinstance(r.get("inputs"), dict) and len(r["inputs"]) > 0]
    router_prompts = []
    for idx in routed_indices:
        msgs = [
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": make_router_user_prompt(rows[idx])},
        ]
        router_prompts.append(apply_chat(tokenizer, msgs, add_generation_prompt=True))

    router_raw_map: dict[int, str] = {}
    if router_prompts:
        with peft_model.disable_adapter():
            r_preds, r_toks = generate_batch(peft_model, tokenizer, router_prompts, max_new_tokens=24, batch_size=batch_size)
        total_tokens += r_toks
        for idx, rp in zip(routed_indices, r_preds):
            router_raw_map[idx] = rp

    # Decide which rows are handled by deterministic tool vs LoRA fallback
    final_pred_map: dict[int, str] = {}
    tool_called_map: dict[int, str | None] = {}
    tool_status_map: dict[int, str] = {}
    lora_indices: list[int] = []

    for i, row in enumerate(rows):
        rp = router_raw_map.get(i)
        chosen_tool = None
        if rp is not None:
            parsed = parse_json_output(rp)
            if parsed:
                t_val = str(parsed.get("tool") or parsed.get("answer") or "").strip().lower()
                if t_val in VALID_TOOLS:
                    chosen_tool = t_val

        if chosen_tool is not None:
            tool_called_map[i] = chosen_tool
            try:
                tool_res = execute_tool(chosen_tool, row.get("inputs") or {})
                final_pred_map[i] = json.dumps(
                    {"action": tool_res["action"], "answer": tool_res["answer"]},
                    ensure_ascii=False,
                )
                tool_status_map[i] = "tool_ok"
            except InputError as exc:
                final_pred_map[i] = json.dumps({"action": "ASK_FOR_DATA"}, ensure_ascii=False)
                tool_status_map[i] = f"input_error:{str(exc)[:60]}"
        else:
            tool_called_map[i] = None
            tool_status_map[i] = "lora_direct" if rp is None else "router_none->lora"
            lora_indices.append(i)

    # Step 2: Run active LoRA adapter on remaining rows
    if lora_indices:
        lora_prompts = []
        for idx in lora_indices:
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": make_user_prompt(rows[idx])},
            ]
            lora_prompts.append(apply_chat(tokenizer, msgs, add_generation_prompt=True))
        l_preds, l_toks = generate_batch(peft_model, tokenizer, lora_prompts, max_new_tokens=64, batch_size=batch_size)
        total_tokens += l_toks
        for idx, lp in zip(lora_indices, l_preds):
            final_pred_map[idx] = lp

    elapsed = time.time() - t0

    # Score all predictions identically to baseline/LoRA
    results = []
    by_cat = defaultdict(lambda: [0, 0])
    by_lang = defaultdict(lambda: [0, 0])
    tool_stats = defaultdict(int)
    for i, row in enumerate(rows):
        pred = final_pred_map[i]
        res = score_prediction(row, pred)
        res["id"] = row.get("id")
        res["category"] = row.get("category")
        res["language"] = row.get("language")
        res["expected"] = row.get("expected")
        res["router_raw"] = router_raw_map.get(i)
        res["tool_called"] = tool_called_map[i]
        res["tool_status"] = tool_status_map[i]
        results.append(res)
        by_cat[res["category"]][1] += 1
        by_cat[res["category"]][0] += int(res["task_ok"])
        by_lang[res["language"]][1] += 1
        by_lang[res["language"]][0] += int(res["task_ok"])
        tool_stats[tool_called_map[i] or "NONE"] += 1

    n = len(results)
    summary = {
        "n": n,
        "json_valid_pct": round(100 * sum(r["json_ok"] for r in results) / n, 1),
        "action_acc_pct": round(100 * sum(r["action_ok"] for r in results) / n, 1),
        "task_acc_pct": round(100 * sum(r["task_ok"] for r in results) / n, 1),
        "correct": sum(r["task_ok"] for r in results),
        "elapsed_sec": round(elapsed, 2),
        "tokens_per_sec": round(total_tokens / max(elapsed, 1e-6), 1),
        "by_category": {k: f"{v[0]}/{v[1]} ({round(100*v[0]/v[1], 1)}%)" for k, v in sorted(by_cat.items())},
        "by_language": {k: f"{v[0]}/{v[1]} ({round(100*v[0]/v[1], 1)}%)" for k, v in sorted(by_lang.items())},
        "tool_dispatch_counts": dict(sorted(tool_stats.items())),
    }
    return summary, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--method", required=True, help="e.g. ce_lora_tools or dft_lora_tools")
    ap.add_argument("--model-label", required=True, help="Human-readable label for SQLite")
    ap.add_argument("--run-prefix", required=True, help="e.g. qwen35_4b_ce_lora_tools")
    ap.add_argument("--db-path", default=str(OUT_DIR / "experiments.sqlite"))
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, device_map="cuda:0")
    peft_model = PeftModel.from_pretrained(base_model, args.adapter_dir)

    bench_rows = [json.loads(l) for l in (OUT_DIR / "benchmark.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_rows = [r for r in bench_rows if r.get("split") == "test"]
    ood_rows = [json.loads(l) for l in (OUT_DIR / "home_holdout_20261001.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    ledger = ExperimentLedger(args.db_path)
    out_all = {}
    try:
        for split_name, rows in [("test_90", test_rows), ("ood_150", ood_rows)]:
            print(f"\n=== TOOL ROUTER EVAL: {args.model_label} on {split_name} (n={len(rows)}) ===", flush=True)
            summary, details = evaluate_with_tool_router(peft_model, tokenizer, rows, batch_size=args.batch_size)
            print(f"RESULT {split_name}:", json.dumps(summary, ensure_ascii=False), flush=True)

            run_id = f"{args.run_prefix}_{split_name}"
            ledger.log_run(
                run_id=run_id,
                model_name=args.model_label,
                method=args.method,
                split=split_name,
                summary=summary,
                hyperparams={"adapter_dir": Path(args.adapter_dir).name, "router": "base_qwen35_4b_zero_shot", "tools": sorted(VALID_TOOLS)},
                notes=f"2-step model-driven tool router + {Path(args.adapter_dir).name}",
            )
            ledger.log_samples(run_id, details)
            out_all[split_name] = {"summary": summary, "errors": [d for d in details if not d["task_ok"]][:15]}
    finally:
        ledger.close()

    out_json = OUT_DIR / f"eval_{args.run_prefix}.json"
    out_json.write_text(json.dumps(out_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_json} and logged to {args.db_path}", flush=True)


if __name__ == "__main__":
    main()
