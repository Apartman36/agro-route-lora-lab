#!/usr/bin/env python3
"""
Variant 2B: RLVR / Dr. GRPO (arXiv:2503.20783) Post-Training on Qwen/Qwen3.5-4B BF16 LoRA.

Warm-starts from the SFT CE-LoRA checkpoint (`adapter_qwen35_4b`) and applies
Dr. GRPO (unbiased advantage A_i = r_i - mean(r), constant length normalization
1/MAX_NEW_TOKENS, PPO-style ratio clipping, no std-division bias) with a strictly
deterministic verifiable reward (JSON schema + action + exact/tolerance task verifier).

Logs RL step metrics, raw evals (test_90 & ood_150), and 2-step Tool Router evals
into `experiments.sqlite`.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from exp_logger import ExperimentLedger
from tool_router_eval import evaluate_with_tool_router
from train_and_eval_lora import (
    DATA_PATH,
    OUT_DIR,
    SYSTEM_PROMPT,
    make_user_prompt,
    parse_json_output,
    score_prediction,
)
from train_qwen35_4b_lora import apply_chat, evaluate_split

MODEL_PATH = os.environ.get("LORA_MODEL_PATH", "Qwen/Qwen3.5-4B")
INIT_ADAPTER_DIR = OUT_DIR / "adapter_qwen35_4b"
RL_ADAPTER_DIR = OUT_DIR / "adapter_qwen35_4b_drgrpo"
HOLDOUT_PATH = OUT_DIR / "home_holdout_20261001.jsonl"
DB_PATH = OUT_DIR / "experiments.sqlite"

GROUP_SIZE = 4
MAX_NEW_TOKENS = 64
CLIP_EPS = 0.2
KL_BETA = 0.02
RL_LR = 2e-5
RL_EPOCHS = 2


def verifiable_reward(row: dict, raw_pred: str) -> float:
    """Strictly deterministic RLVR reward in [0.0, 1.0]."""
    res = score_prediction(row, raw_pred)
    r = 0.0
    if res["json_ok"]:
        r += 0.15
    if res["action_ok"]:
        r += 0.15
    if res["task_ok"]:
        return 1.0

    # Mild continuous shaping ONLY for numeric proximity when JSON & action are valid
    exp = row.get("expected") or {}
    if res["json_ok"] and res["action_ok"] and row.get("scoring") == "numeric_tolerance" and exp.get("numeric") is not None:
        parsed = parse_json_output(raw_pred)
        if parsed:
            m = re.search(r"-?\d+(?:[.,]\d+)?", str(parsed.get("answer", "")))
            if m:
                try:
                    pv = float(m.group(0).replace(",", "."))
                    ev = float(exp["numeric"])
                    rel_err = abs(pv - ev) / max(abs(ev), 1.0)
                    r += 0.25 * math.exp(-rel_err)
                except Exception:
                    pass
    return round(min(r, 0.99), 4)


def seq_completion_logprobs(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """Return per-token log-probabilities for completion tokens [B, T_comp]."""
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = out.logits[:, prompt_len - 1 : -1, :].float()
    targets = input_ids[:, prompt_len:]
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return tok_lp


def main():
    torch.manual_seed(42)
    random.seed(42)

    rows = [json.loads(l) for l in DATA_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_rows = [r for r in rows if r.get("split") == "train"]
    test_rows = [r for r in rows if r.get("split") == "test"]
    ood_rows = [json.loads(l) for l in HOLDOUT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Focused RLVR curriculum: all compound_reasoning (24) + all numeric (24) + balanced replay (12) = 60 prompts/epoch
    hard_rows = [r for r in train_rows if r.get("category") in ("compound_reasoning", "numeric")]
    other_rows = [r for r in train_rows if r.get("category") not in ("compound_reasoning", "numeric")]
    rng = random.Random(42)
    replay_rows = rng.sample(other_rows, min(16, len(other_rows)))
    rl_prompts_rows = hard_rows + replay_rows

    print(
        f"[Qwen3.5-4B Dr. GRPO RLVR] rl_prompts={len(rl_prompts_rows)} (hard={len(hard_rows)}, replay={len(replay_rows)}), "
        f"G={GROUP_SIZE}, epochs={RL_EPOCHS}, lr={RL_LR}",
        flush=True,
    )
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, device_map="cuda:0")
    model = PeftModel.from_pretrained(base_model, str(INIT_ADAPTER_DIR), is_trainable=True)
    model.enable_input_require_grads()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=RL_LR, weight_decay=0.01)

    torch.cuda.reset_peak_memory_stats()
    t_rl = time.time()
    rl_history = []
    total_rollouts = 0
    total_updates = 0

    for ep in range(1, RL_EPOCHS + 1):
        ep_t0 = time.time()
        rng.shuffle(rl_prompts_rows)
        ep_rewards = []
        ep_losses = []
        ep_updates = 0
        ep_skipped = 0

        for idx, row in enumerate(rl_prompts_rows, 1):
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": make_user_prompt(row)},
            ]
            prompt_str = apply_chat(tokenizer, msgs, add_generation_prompt=True)
            enc = tokenizer(prompt_str, return_tensors="pt", truncation=True, max_length=640).to(model.device)
            prompt_len = enc["input_ids"].shape[1]

            # 1. Sample G rollouts with current policy (no grad, cache enabled)
            model.eval()
            model.gradient_checkpointing_disable()
            model.config.use_cache = True
            with torch.no_grad():
                gen_out = model.generate(
                    **enc,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=True,
                    temperature=0.85,
                    top_p=0.95,
                    num_return_sequences=GROUP_SIZE,
                    pad_token_id=tokenizer.pad_token_id,
                )
            comp_ids = gen_out[:, prompt_len:]
            decoded = tokenizer.batch_decode(comp_ids, skip_special_tokens=True)
            rewards = []
            for pred in decoded:
                if "</think>" in pred:
                    pred = pred.split("</think>", 1)[1].strip()
                rewards.append(verifiable_reward(row, pred))

            total_rollouts += GROUP_SIZE
            mean_r = sum(rewards) / GROUP_SIZE
            ep_rewards.append(mean_r)

            # Dr. GRPO unbiased advantages: A_i = r_i - mean(r) (no std division!)
            advs = [r - mean_r for r in rewards]
            if max(abs(a) for a in advs) < 1e-5:
                ep_skipped += 1
                continue

            # Compute old policy logprobs & reference (base) logprobs under no_grad
            attn_full = (gen_out != tokenizer.pad_token_id).long()
            comp_mask = (comp_ids != tokenizer.pad_token_id).float()
            with torch.no_grad():
                old_lp = seq_completion_logprobs(model, gen_out, attn_full, prompt_len)

            # 2. Policy gradient step (microbatch=1 for low VRAM)
            model.train()
            model.config.use_cache = False
            model.gradient_checkpointing_enable()
            opt.zero_grad()
            group_loss_val = 0.0
            for g in range(GROUP_SIZE):
                if abs(advs[g]) < 1e-6:
                    continue
                seq_ids = gen_out[g : g + 1]
                seq_attn = attn_full[g : g + 1]
                seq_mask = comp_mask[g : g + 1]
                new_lp = seq_completion_logprobs(model, seq_ids, seq_attn, prompt_len)
                ratio = torch.exp((new_lp - old_lp[g : g + 1]).clamp(-5.0, 5.0))
                adv_t = torch.tensor(advs[g], device=model.device, dtype=torch.float32)
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv_t
                # Dr. GRPO constant-length normalization by MAX_NEW_TOKENS
                pg_loss = -(torch.minimum(surr1, surr2) * seq_mask).sum() / float(MAX_NEW_TOKENS * GROUP_SIZE)
                kl_approx = ((torch.exp(old_lp[g : g + 1] - new_lp) - (old_lp[g : g + 1] - new_lp) - 1.0) * seq_mask).sum() / float(MAX_NEW_TOKENS * GROUP_SIZE)
                loss = pg_loss + KL_BETA * kl_approx
                loss.backward()
                group_loss_val += float(loss.item())

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            ep_losses.append(group_loss_val)
            ep_updates += 1
            total_updates += 1

        ep_sec = round(time.time() - ep_t0, 1)
        avg_r = round(sum(ep_rewards) / max(len(ep_rewards), 1), 4)
        avg_l = round(sum(ep_losses) / max(len(ep_losses), 1), 5)
        cur_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        rl_history.append(
            {
                "epoch": ep,
                "train_loss": avg_l,
                "dev_loss": avg_r,  # store mean_reward in dev_loss slot for SQLite curve
                "mean_reward": avg_r,
                "updates": ep_updates,
                "skipped_zero_adv": ep_skipped,
                "lr": RL_LR,
                "elapsed_sec": ep_sec,
                "peak_vram_mb": cur_vram,
            }
        )
        print(
            f"RL Epoch {ep}/{RL_EPOCHS} | mean_reward={avg_r} | loss={avg_l} | "
            f"updates={ep_updates}/{len(rl_prompts_rows)} (skipped={ep_skipped}) | {ep_sec}s | VRAM={cur_vram}MB",
            flush=True,
        )

    train_sec = round(time.time() - t_rl, 1)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    RL_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(RL_ADAPTER_DIR))
    adapter_mb = round(sum(f.stat().st_size for f in RL_ADAPTER_DIR.rglob("*") if f.is_file()) / (1024 * 1024), 2)
    print(f"Dr. GRPO done in {train_sec}s | rollouts={total_rollouts} | updates={total_updates} | Peak VRAM={peak_vram_mb} MB", flush=True)

    model.gradient_checkpointing_disable()
    model.config.use_cache = True

    print("\n=== 1. Dr. GRPO (RAW) EVAL on test_90 ===", flush=True)
    rl_test_sum, rl_test_det = evaluate_split(model, tokenizer, test_rows, batch_size=8)
    print("DRGRPO_TEST_RAW:", json.dumps(rl_test_sum, ensure_ascii=False), flush=True)

    print("\n=== 2. Dr. GRPO (RAW) EVAL on ood_150 ===", flush=True)
    rl_ood_sum, rl_ood_det = evaluate_split(model, tokenizer, ood_rows, batch_size=8)
    print("DRGRPO_OOD_RAW:", json.dumps(rl_ood_sum, ensure_ascii=False), flush=True)

    print("\n=== 3. Dr. GRPO + TOOL ROUTER EVAL on test_90 ===", flush=True)
    rl_tools_test_sum, rl_tools_test_det = evaluate_with_tool_router(model, tokenizer, test_rows, batch_size=8)
    print("DRGRPO_TEST_TOOLS:", json.dumps(rl_tools_test_sum, ensure_ascii=False), flush=True)

    print("\n=== 4. Dr. GRPO + TOOL ROUTER EVAL on ood_150 ===", flush=True)
    rl_tools_ood_sum, rl_tools_ood_det = evaluate_with_tool_router(model, tokenizer, ood_rows, batch_size=8)
    print("DRGRPO_OOD_TOOLS:", json.dumps(rl_tools_ood_sum, ensure_ascii=False), flush=True)

    for det_list, src_rows in [(rl_test_det, test_rows), (rl_ood_det, ood_rows)]:
        for d, r in zip(det_list, src_rows):
            d["expected"] = r.get("expected")

    hparams = {
        "init_adapter": "adapter_qwen35_4b",
        "algorithm": "dr_grpo_arxiv_2503_20783",
        "group_size": GROUP_SIZE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "rl_epochs": RL_EPOCHS,
        "rl_prompts": len(rl_prompts_rows),
        "total_rollouts": total_rollouts,
        "total_updates": total_updates,
        "lr": RL_LR,
        "clip_eps": CLIP_EPS,
        "kl_beta": KL_BETA,
    }
    ledger = ExperimentLedger(DB_PATH)
    try:
        ledger.log_run(
            run_id="qwen35_4b_drgrpo_test90",
            model_name="Qwen/Qwen3.5-4B + CE-LoRA -> Dr.GRPO",
            method="drgrpo",
            split="test_90",
            summary=rl_test_sum,
            hyperparams=hparams,
            train_sec=train_sec,
            peak_vram_mb=peak_vram_mb,
            adapter_mb=adapter_mb,
            notes="RLVR Dr. GRPO warm-started from CE-LoRA, deterministic Python verifier reward",
        )
        ledger.log_epochs("qwen35_4b_drgrpo_test90", rl_history)
        ledger.log_samples("qwen35_4b_drgrpo_test90", rl_test_det)

        ledger.log_run(
            run_id="qwen35_4b_drgrpo_ood150",
            model_name="Qwen/Qwen3.5-4B + CE-LoRA -> Dr.GRPO",
            method="drgrpo",
            split="ood_150",
            summary=rl_ood_sum,
            hyperparams=hparams,
            train_sec=train_sec,
            peak_vram_mb=peak_vram_mb,
            adapter_mb=adapter_mb,
            notes="RLVR Dr. GRPO evaluated zero-shot on external OOD holdout (n=150)",
        )
        ledger.log_samples("qwen35_4b_drgrpo_ood150", rl_ood_det)

        ledger.log_run(
            run_id="qwen35_4b_drgrpo_tools_test90",
            model_name="Qwen/Qwen3.5-4B + Dr.GRPO + Tools",
            method="drgrpo_tools",
            split="test_90",
            summary=rl_tools_test_sum,
            hyperparams={**hparams, "router": "base_qwen35_4b_zero_shot"},
            notes="2-step model-driven tool router + Dr. GRPO on test_90",
        )
        ledger.log_samples("qwen35_4b_drgrpo_tools_test90", rl_tools_test_det)

        ledger.log_run(
            run_id="qwen35_4b_drgrpo_tools_ood150",
            model_name="Qwen/Qwen3.5-4B + Dr.GRPO + Tools",
            method="drgrpo_tools",
            split="ood_150",
            summary=rl_tools_ood_sum,
            hyperparams={**hparams, "router": "base_qwen35_4b_zero_shot"},
            notes="2-step model-driven tool router + Dr. GRPO on OOD holdout (n=150)",
        )
        ledger.log_samples("qwen35_4b_drgrpo_tools_ood150", rl_tools_ood_det)
    finally:
        ledger.close()

    report = {
        "algorithm": "dr_grpo_arxiv_2503_20783",
        "hyperparams": hparams,
        "train_sec": train_sec,
        "peak_vram_mb": peak_vram_mb,
        "adapter_mb": adapter_mb,
        "history": rl_history,
        "drgrpo_test_raw": rl_test_sum,
        "drgrpo_ood_raw": rl_ood_sum,
        "drgrpo_test_tools": rl_tools_test_sum,
        "drgrpo_ood_tools": rl_tools_ood_sum,
    }
    (OUT_DIR / "eval_report_qwen35_4b_drgrpo.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Dr. GRPO PIPELINE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
