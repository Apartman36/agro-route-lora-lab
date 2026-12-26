#!/usr/bin/env python3
"""
Variant 2A: Clamped DFT-SFT (`clamp(p_t, min=0.25) * CE_t`) Hypothesis Test
on Qwen/Qwen3.5-4B BF16 LoRA.

Tests the exact root-cause hypothesis from our CE vs DFT ablation:
  - Pure DFT (`p_t * CE_t`) starved gradients on rare schema decision tokens
    (`ASK_FOR_DATA`, tool IDs where initial p_t ~ 0.01-0.05), collapsing
    `missing_data` to 0% while improving `extractive_qa` to 97.5% on OOD.
  - Floor-clamping `w_t = clamp(p_t, min=0.25).detach()` caps the down-weighting
    at 4x (instead of 100x) so rare decision tokens still learn while keeping
    DFT's noise-dampening regularization.

All other hyperparameters match CE-LoRA and DFT-LoRA identically.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from exp_logger import ExperimentLedger
from tool_router_eval import evaluate_with_tool_router
from train_and_eval_lora import DATA_PATH, OUT_DIR
from train_qwen35_4b_lora import build_sft_examples, compute_eval_loss, evaluate_split

MODEL_PATH = os.environ.get("LORA_MODEL_PATH", "Qwen/Qwen3.5-4B")
ADAPTER_DIR = OUT_DIR / "adapter_qwen35_4b_dft_clamped"
HOLDOUT_PATH = OUT_DIR / "home_holdout_20261001.jsonl"
DB_PATH = OUT_DIR / "experiments.sqlite"
MIN_WEIGHT = 0.25


def compute_clamped_dft_loss(logits: torch.Tensor, labels: torch.Tensor, min_w: float = MIN_WEIGHT) -> tuple[torch.Tensor, float, float]:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    vocab_size = shift_logits.size(-1)
    ce_flat = F.cross_entropy(
        shift_logits.float().view(-1, vocab_size),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    )
    valid_mask = shift_labels.view(-1) != -100
    ce_valid = ce_flat[valid_mask]
    if ce_valid.numel() == 0:
        return logits.sum() * 0.0, 0.0, 0.0
    p_t = torch.exp(-ce_valid).detach()
    w_t = torch.clamp(p_t, min=min_w)
    loss = (w_t * ce_valid).mean()
    return loss, float(ce_valid.mean().item()), float(p_t.mean().item())


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    random.seed(42)

    rows = [json.loads(l) for l in DATA_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_rows = [r for r in rows if r.get("split") == "train"]
    dev_rows = [r for r in rows if r.get("split") == "dev"]
    test_rows = [r for r in rows if r.get("split") == "test"]
    ood_rows = [json.loads(l) for l in HOLDOUT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    print(f"[Qwen3.5-4B Clamped-DFT (min_w={MIN_WEIGHT})] train={len(train_rows)}, dev={len(dev_rows)}, test={len(test_rows)}, ood={len(ood_rows)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, device_map="cuda:0")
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
    init_dev_loss = compute_eval_loss(model, dev_ex, tokenizer.pad_token_id)
    print(f"Epoch 0 | dev_ce_loss={init_dev_loss}", flush=True)
    history = [{"epoch": 0, "train_loss": None, "dev_loss": init_dev_loss, "lr": lr, "elapsed_sec": 0.0, "peak_vram_mb": 0.0}]

    rng = random.Random(42)
    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        order = list(range(len(train_ex)))
        rng.shuffle(order)
        opt.zero_grad()
        ep_cdft, ep_ce, ep_pt = [], [], []
        for step_idx, start in enumerate(range(0, len(order), batch_size), 1):
            batch = [train_ex[j] for j in order[start : start + batch_size]]
            ml = max(len(x[0]) for x in batch)
            pad_id = tokenizer.pad_token_id
            input_ids = torch.tensor([x[0] + [pad_id] * (ml - len(x[0])) for x in batch], device=model.device)
            attn = (input_ids != pad_id).long()
            labels = torch.tensor([x[1] + [-100] * (ml - len(x[1])) for x in batch], device=model.device)

            out = model(input_ids=input_ids, attention_mask=attn)
            loss_t, ce_v, pt_v = compute_clamped_dft_loss(out.logits, labels, MIN_WEIGHT)
            (loss_t / grad_accum).backward()
            ep_cdft.append(float(loss_t.item()))
            ep_ce.append(ce_v)
            ep_pt.append(pt_v)

            if step_idx % grad_accum == 0 or start + batch_size >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()

        train_cdft = round(sum(ep_cdft) / max(len(ep_cdft), 1), 4)
        train_ce = round(sum(ep_ce) / max(len(ep_ce), 1), 4)
        mean_pt = round(sum(ep_pt) / max(len(ep_pt), 1), 4)
        dev_loss = compute_eval_loss(model, dev_ex, tokenizer.pad_token_id)
        ep_sec = round(time.time() - ep_t0, 1)
        cur_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        cur_lr = round(float(sched.get_last_lr()[0]), 7)
        history.append({"epoch": ep, "train_loss": train_cdft, "train_ce_loss": train_ce, "mean_p_t": mean_pt, "dev_loss": dev_loss, "lr": cur_lr, "elapsed_sec": ep_sec, "peak_vram_mb": cur_vram})
        print(f"Epoch {ep}/{epochs} | train_cdft={train_cdft} | train_ce={train_ce} | mean_p_t={mean_pt} | dev_ce={dev_loss} | {ep_sec}s", flush=True)

    train_sec = round(time.time() - t_train, 1)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_DIR))
    adapter_mb = round(sum(f.stat().st_size for f in ADAPTER_DIR.rglob("*") if f.is_file()) / (1024 * 1024), 2)
    print(f"Clamped-DFT done in {train_sec}s | Peak VRAM: {peak_vram_mb} MB | Adapter: {adapter_mb} MB", flush=True)

    model.gradient_checkpointing_disable()
    model.config.use_cache = True

    c_test_sum, c_test_det = evaluate_split(model, tokenizer, test_rows, batch_size=8)
    print("CDFT_TEST_RAW:", json.dumps(c_test_sum, ensure_ascii=False), flush=True)
    c_ood_sum, c_ood_det = evaluate_split(model, tokenizer, ood_rows, batch_size=8)
    print("CDFT_OOD_RAW:", json.dumps(c_ood_sum, ensure_ascii=False), flush=True)
    ct_test_sum, ct_test_det = evaluate_with_tool_router(model, tokenizer, test_rows, batch_size=8)
    print("CDFT_TEST_TOOLS:", json.dumps(ct_test_sum, ensure_ascii=False), flush=True)
    ct_ood_sum, ct_ood_det = evaluate_with_tool_router(model, tokenizer, ood_rows, batch_size=8)
    print("CDFT_OOD_TOOLS:", json.dumps(ct_ood_sum, ensure_ascii=False), flush=True)

    for det_list, src_rows in [(c_test_det, test_rows), (c_ood_det, ood_rows)]:
        for d, r in zip(det_list, src_rows):
            d["expected"] = r.get("expected")

    hparams = {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear", "dtype": "bfloat16", "epochs": epochs, "lr": lr, "loss_type": "clamped_dft", "min_weight": MIN_WEIGHT}
    ledger = ExperimentLedger(DB_PATH)
    try:
        ledger.log_run(run_id="qwen35_4b_cdft_lora_test90", model_name="Qwen/Qwen3.5-4B + Clamped-DFT", method="clamped_dft_lora", split="test_90", summary=c_test_sum, hyperparams=hparams, train_sec=train_sec, peak_vram_mb=peak_vram_mb, adapter_mb=adapter_mb, trainable_params=trainable, total_params=total, notes="Clamped DFT (min_w=0.25) hypothesis test on test_90")
        ledger.log_epochs("qwen35_4b_cdft_lora_test90", history)
        ledger.log_samples("qwen35_4b_cdft_lora_test90", c_test_det)

        ledger.log_run(run_id="qwen35_4b_cdft_lora_ood150", model_name="Qwen/Qwen3.5-4B + Clamped-DFT", method="clamped_dft_lora", split="ood_150", summary=c_ood_sum, hyperparams=hparams, train_sec=train_sec, peak_vram_mb=peak_vram_mb, adapter_mb=adapter_mb, trainable_params=trainable, total_params=total, notes="Clamped DFT (min_w=0.25) zero-shot on OOD holdout (n=150)")
        ledger.log_samples("qwen35_4b_cdft_lora_ood150", c_ood_det)

        ledger.log_run(run_id="qwen35_4b_cdft_lora_tools_test90", model_name="Qwen/Qwen3.5-4B + Clamped-DFT + Tools", method="clamped_dft_lora_tools", split="test_90", summary=ct_test_sum, hyperparams={**hparams, "router": "base_qwen35_4b_zero_shot"}, notes="2-step tool router + Clamped DFT on test_90")
        ledger.log_samples("qwen35_4b_cdft_lora_tools_test90", ct_test_det)

        ledger.log_run(run_id="qwen35_4b_cdft_lora_tools_ood150", model_name="Qwen/Qwen3.5-4B + Clamped-DFT + Tools", method="clamped_dft_lora_tools", split="ood_150", summary=ct_ood_sum, hyperparams={**hparams, "router": "base_qwen35_4b_zero_shot"}, notes="2-step tool router + Clamped DFT on OOD holdout (n=150)")
        ledger.log_samples("qwen35_4b_cdft_lora_tools_ood150", ct_ood_det)
    finally:
        ledger.close()

    report = {"loss_type": "clamped_dft", "min_weight": MIN_WEIGHT, "train_sec": train_sec, "peak_vram_mb": peak_vram_mb, "adapter_mb": adapter_mb, "history": history, "cdft_test_raw": c_test_sum, "cdft_ood_raw": c_ood_sum, "cdft_test_tools": ct_test_sum, "cdft_ood_tools": ct_ood_sum}
    (OUT_DIR / "eval_report_qwen35_4b_cdft.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== CLAMPED-DFT PIPELINE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
