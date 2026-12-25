#!/usr/bin/env python3
"""
Apples-to-apples evaluation of local LM Studio GGUF models (e.g. Qwen3.5-4B / Qwen3.5-9B)
on the exact same held-out test split (n=90) and scorer as train_and_eval_lora.py.
"""
import argparse
import json
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from train_and_eval_lora import (
    DATA_PATH,
    OUT_DIR,
    SYSTEM_PROMPT,
    make_user_prompt,
    score_prediction,
)


def call_chat(base_url: str, model: str, user_prompt: str, max_tokens: int = 96) -> tuple[str, int]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"].get("content") or ""
    # Strip any <think>...</think> block if model still emitted one
    if "</think>" in content:
        content = content.split("</think>", 1)[1].strip()
    toks = int(data.get("usage", {}).get("completion_tokens", 0))
    return content.strip(), toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Loaded LM Studio model identifier")
    ap.add_argument("--label", required=True, help="Output label (e.g. qwen35_4b)")
    ap.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    args = ap.parse_args()

    rows = [json.loads(l) for l in DATA_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    test_rows = [r for r in rows if r.get("split") == "test"]

    results = []
    t0 = time.time()
    total_toks = 0
    for idx, r in enumerate(test_rows, 1):
        try:
            pred, toks = call_chat(args.base_url, args.model, make_user_prompt(r))
            total_toks += toks
        except Exception as e:
            pred = f"ERROR: {e}"
        res = score_prediction(r, pred)
        res["id"] = r.get("id")
        res["category"] = r.get("category")
        res["language"] = r.get("language")
        results.append(res)
        if idx % 15 == 0 or idx == len(test_rows):
            acc = round(100 * sum(x["task_ok"] for x in results) / len(results), 1)
            print(f"[{args.label}] {idx}/{len(test_rows)} | running task_acc={acc}%", flush=True)

    elapsed = round(time.time() - t0, 2)
    n = len(results)
    by_cat = defaultdict(lambda: [0, 0])
    by_lang = defaultdict(lambda: [0, 0])
    for r in results:
        by_cat[r["category"]][1] += 1
        by_cat[r["category"]][0] += int(r["task_ok"])
        by_lang[r["language"]][1] += 1
        by_lang[r["language"]][0] += int(r["task_ok"])

    summary = {
        "label": args.label,
        "model": args.model,
        "n": n,
        "json_valid_pct": round(100 * sum(r["json_ok"] for r in results) / n, 1),
        "action_acc_pct": round(100 * sum(r["action_ok"] for r in results) / n, 1),
        "task_acc_pct": round(100 * sum(r["task_ok"] for r in results) / n, 1),
        "correct": sum(r["task_ok"] for r in results),
        "elapsed_sec": elapsed,
        "tokens_per_sec": round(total_toks / max(elapsed, 1e-6), 1),
        "by_category": {k: f"{v[0]}/{v[1]} ({round(100*v[0]/v[1], 1)}%)" for k, v in sorted(by_cat.items())},
        "by_language": {k: f"{v[0]}/{v[1]} ({round(100*v[0]/v[1], 1)}%)" for k, v in sorted(by_lang.items())},
    }
    out_file = OUT_DIR / f"eval_{args.label}.json"
    out_file.write_text(json.dumps({"summary": summary, "details": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SUMMARY:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
