#!/usr/bin/env python3
"""
Controlled Ablation: DFT-SFT (Dynamic Fine-Tuning, arXiv:2508.05629) vs CE-SFT
for Qwen/Qwen3.5-4B BF16 LoRA on Agro Route Lab (EN/RU).

All hyperparameters match CE-LoRA identically (r=16, alpha=32, all-linear text-only,
3 epochs, lr=2e-4 cosine, completion-only, seed=42); ONLY the training loss changes:
    L_DFT = mean_{t in completion}( stop_grad(p_theta(y_t | y_<t, x)) * CE(y_t) )

Logs full training history, raw evaluations (test_90 & ood_150), and 2-step
Tool Router evaluations (test_90 & ood_150) into `experiments.sqlite`.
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
from train_and_eval_lora import DATA_PATH, OUT_DIR, mcnemar_exact_p
from train_qwen35_4b_lora import build_sft_examples, compute_eval_loss, evaluate_split

MODEL_PATH = os.environ.get("LORA_MODEL_PATH", "Qwen/Qwen3.5-4B")
ADAPTER_DIR = OUT_DIR / "adapter_qwen35_4b_dft"
HOLDOUT_PATH = OUT_DIR / "home_holdout_20261001.jsonl"
DB_PATH = OUT_DIR / "experiments.sqlite"


def compute_dft_loss(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """
    Dynamic Fine-Tuning (arXiv:2508.05629) completion-only loss:
      ce_t = -log p_t
      w_t  = p_t.detach() = exp(-ce_t).detach()
      loss = mean(w_t * ce_t) over valid completion tokens (labels != -100).
    Returns (dft_loss_tensor, raw_ce_float, mean_pt_float).
    """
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
        zero = logits.sum() * 0.0
        return zero, 0.0, 0.0
    p_t = torch.exp(-ce_valid).detach()
    dft_loss = (p_t * ce_valid).mean()
    return dft_loss, float(ce_valid.mean().item()), float(p_t.mean().item())


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    random.seed(42)

    rows = [json.loads(l) for l in DATA_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_rows = [r for r in rows if r.get("split") == "train"]
    dev_rows = [r for r in rows if r.get("split") == "dev"]
    test_rows = [r for r in rows if r.get("split") == "test"]
    ood_rows = [json.loads(l) for l in HOLDOUT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    print(
        f"[Qwen3.5-4B DFT-LoRA] train={len(train_rows)}, dev={len(dev_rows)}, "
        f"test={len(test_rows)}, ood={len(ood_rows)}",
        flush=True,
    )
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )

    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
        exclude_modules=["visual", "vision_tower", "merger"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()

    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    vision_trainable = [n for n in trainable_names if any(k in n.lower() for k in ("visual", "vision", "merger"))]
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%) | "
        f"vision_trainable={len(vision_trainable)}",
        flush=True,
    )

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
    history = [
        {
            "epoch": 0,
            "train_loss": None,
            "dev_loss": init_dev_loss,
            "lr": lr,
            "elapsed_sec": 0.0,
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
        }
    ]

    rng = random.Random(42)
    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        order = list(range(len(train_ex)))
        rng.shuffle(order)
        opt.zero_grad()
        ep_dft_losses, ep_ce_losses, ep_pts = [], [], []
        for step_idx, start in enumerate(range(0, len(order), batch_size), 1):
            batch = [train_ex[j] for j in order[start : start + batch_size]]
            ml = max(len(x[0]) for x in batch)
            pad_id = tokenizer.pad_token_id
            input_ids = torch.tensor([x[0] + [pad_id] * (ml - len(x[0])) for x in batch], device=model.device)
            attn = (input_ids != pad_id).long()
            labels = torch.tensor([x[1] + [-100] * (ml - len(x[1])) for x in batch], device=model.device)

            out = model(input_ids=input_ids, attention_mask=attn)
            dft_loss, ce_val, pt_val = compute_dft_loss(out.logits, labels)
            (dft_loss / grad_accum).backward()
            ep_dft_losses.append(float(dft_loss.item()))
            ep_ce_losses.append(ce_val)
            ep_pts.append(pt_val)

            if step_idx % grad_accum == 0 or start + batch_size >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()

        train_dft = round(sum(ep_dft_losses) / max(len(ep_dft_losses), 1), 4)
        train_ce = round(sum(ep_ce_losses) / max(len(ep_ce_losses), 1), 4)
        mean_pt = round(sum(ep_pts) / max(len(ep_pts), 1), 4)
        dev_loss = compute_eval_loss(model, dev_ex, tokenizer.pad_token_id)
        ep_sec = round(time.time() - ep_t0, 1)
        cur_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        cur_lr = round(float(sched.get_last_lr()[0]), 7)
        history.append(
            {
                "epoch": ep,
                "train_loss": train_dft,
                "train_ce_loss": train_ce,
                "mean_p_t": mean_pt,
                "dev_loss": dev_loss,
                "lr": cur_lr,
                "elapsed_sec": ep_sec,
                "peak_vram_mb": cur_vram,
            }
        )
        print(
            f"Epoch {ep}/{epochs} | train_dft={train_dft} | train_ce={train_ce} | "
            f"mean_p_t={mean_pt} | dev_ce={dev_loss} | lr={cur_lr} | {ep_sec}s",
            flush=True,
        )

    train_sec = round(time.time() - t_train, 1)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_DIR))
    adapter_mb = round(sum(f.stat().st_size for f in ADAPTER_DIR.rglob("*") if f.is_file()) / (1024 * 1024), 2)
    print(f"DFT training done in {train_sec}s | Peak VRAM: {peak_vram_mb} MB | Adapter: {adapter_mb} MB", flush=True)

    model.gradient_checkpointing_disable()
    model.config.use_cache = True

    # === 1. Raw DFT-LoRA Evaluations ===
    print("\n=== 1. DFT-LoRA (RAW) EVAL on test_90 ===", flush=True)
    dft_test_sum, dft_test_det = evaluate_split(model, tokenizer, test_rows, batch_size=8)
    print("DFT_TEST_RAW:", json.dumps(dft_test_sum, ensure_ascii=False), flush=True)

    print("\n=== 2. DFT-LoRA (RAW) EVAL on ood_150 ===", flush=True)
    dft_ood_sum, dft_ood_det = evaluate_split(model, tokenizer, ood_rows, batch_size=8)
    print("DFT_OOD_RAW:", json.dumps(dft_ood_sum, ensure_ascii=False), flush=True)

    # === 2. DFT-LoRA + 2-Step Tool Router Evaluations ===
    print("\n=== 3. DFT-LoRA + TOOL ROUTER EVAL on test_90 ===", flush=True)
    dft_tools_test_sum, dft_tools_test_det = evaluate_with_tool_router(model, tokenizer, test_rows, batch_size=8)
    print("DFT_TEST_TOOLS:", json.dumps(dft_tools_test_sum, ensure_ascii=False), flush=True)

    print("\n=== 4. DFT-LoRA + TOOL ROUTER EVAL on ood_150 ===", flush=True)
    dft_tools_ood_sum, dft_tools_ood_det = evaluate_with_tool_router(model, tokenizer, ood_rows, batch_size=8)
    print("DFT_OOD_TOOLS:", json.dumps(dft_tools_ood_sum, ensure_ascii=False), flush=True)

    # Attach expected for SQLite sample logging
    for det_list, src_rows in [(dft_test_det, test_rows), (dft_ood_det, ood_rows)]:
        for d, r in zip(det_list, src_rows):
            d["expected"] = r.get("expected")

    # Log everything to SQLite
    hparams = {
        "r": 16,
        "alpha": 32,
        "dropout": 0.05,
        "target_modules": "all-linear",
        "exclude_modules": ["visual", "vision_tower", "merger"],
        "vision_trainable_tensors": len(vision_trainable),
        "dtype": "bfloat16",
        "epochs": epochs,
        "lr": lr,
        "loss_type": "dft_arxiv_2508_05629",
    }
    ledger = ExperimentLedger(DB_PATH)
    try:
        ledger.log_run(
            run_id="qwen35_4b_dft_lora_test90",
            model_name="Qwen/Qwen3.5-4B + DFT-LoRA",
            method="dft_lora",
            split="test_90",
            summary=dft_test_sum,
            hyperparams=hparams,
            train_sec=train_sec,
            peak_vram_mb=peak_vram_mb,
            adapter_mb=adapter_mb,
            trainable_params=trainable,
            total_params=total,
            notes="Completion-only DFT-SFT (arXiv:2508.05629) BF16 LoRA, text-only all-linear",
        )
        ledger.log_epochs("qwen35_4b_dft_lora_test90", history)
        ledger.log_samples("qwen35_4b_dft_lora_test90", dft_test_det)

        ledger.log_run(
            run_id="qwen35_4b_dft_lora_ood150",
            model_name="Qwen/Qwen3.5-4B + DFT-LoRA",
            method="dft_lora",
            split="ood_150",
            summary=dft_ood_sum,
            hyperparams=hparams,
            train_sec=train_sec,
            peak_vram_mb=peak_vram_mb,
            adapter_mb=adapter_mb,
            trainable_params=trainable,
            total_params=total,
            notes="DFT-SFT BF16 LoRA evaluated zero-shot on external OOD holdout (n=150)",
        )
        ledger.log_samples("qwen35_4b_dft_lora_ood150", dft_ood_det)

        ledger.log_run(
            run_id="qwen35_4b_dft_lora_tools_test90",
            model_name="Qwen/Qwen3.5-4B + DFT-LoRA + Tools",
            method="dft_lora_tools",
            split="test_90",
            summary=dft_tools_test_sum,
            hyperparams={**hparams, "router": "base_qwen35_4b_zero_shot"},
            notes="2-step model-driven tool router + DFT-LoRA on test_90",
        )
        ledger.log_samples("qwen35_4b_dft_lora_tools_test90", dft_tools_test_det)

        ledger.log_run(
            run_id="qwen35_4b_dft_lora_tools_ood150",
            model_name="Qwen/Qwen3.5-4B + DFT-LoRA + Tools",
            method="dft_lora_tools",
            split="ood_150",
            summary=dft_tools_ood_sum,
            hyperparams={**hparams, "router": "base_qwen35_4b_zero_shot"},
            notes="2-step model-driven tool router + DFT-LoRA on OOD holdout (n=150)",
        )
        ledger.log_samples("qwen35_4b_dft_lora_tools_ood150", dft_tools_ood_det)
    finally:
        ledger.close()

    report = {
        "model": MODEL_PATH,
        "loss_type": "dft_arxiv_2508_05629",
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100 * trainable / total, 2),
        "vision_trainable_tensors": len(vision_trainable),
        "train_sec": train_sec,
        "peak_vram_mb": peak_vram_mb,
        "adapter_mb": adapter_mb,
        "history": history,
        "dft_test_raw": dft_test_sum,
        "dft_ood_raw": dft_ood_sum,
        "dft_test_tools": dft_tools_test_sum,
        "dft_ood_tools": dft_tools_ood_sum,
    }
    (OUT_DIR / "eval_report_qwen35_4b_dft.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== DFT-LoRA PIPELINE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
