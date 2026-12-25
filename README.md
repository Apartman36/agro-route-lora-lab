# Agro Route LoRA Lab

Reproducible bilingual (EN/RU) evaluation & **BF16 LoRA fine-tuning** benchmark on the **Agro Route Lab** dataset (`train=180`, `dev=90`, strictly held-out `test=90`, 6 structured reasoning/extraction categories) running on a single **NVIDIA GeForce RTX 5060 Ti 16 GB VRAM**.

## Main Result (Held-Out Test, `n=90`, Greedy Decoding, No Thinking Tokens)

| Model | Precision / Method | VRAM | Speed | Valid JSON | Action Acc | Strict Task Acc | EN (n=70) | RU (n=20) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3.5-9B (Baseline)** | `Q8_0` (`llama.cpp` CUDA) | 11.4 GiB | 36.8 tok/s | 98.9% | 91.1% | **45.6%** (41/90) | 55.7% | 10.0% |
| **Qwen3.5-4B (Baseline)** | `bfloat16` (PyTorch CUDA) | ~8.5 GiB | 46.3 tok/s | 91.1% | 78.9% | **48.9%** (44/90) | 54.3% | 30.0% |
| **Qwen3.5-4B (Baseline)** | `Q8_0` (`llama.cpp` CUDA) | 5.4 GiB | 58.9 tok/s | 96.7% | 83.3% | **53.3%** (48/90) | 58.6% | 35.0% |
| **Qwen3.5-4B + BF16 LoRA** | `r=16, α=32, all-linear` (3 ep) | **10.5 GiB peak** | **50.1 tok/s** | **100.0%** | **100.0%** | **84.4%** (76/90) | **85.7%** | **80.0%** |

- **Paired uplift (same `bfloat16` runtime):** **`48.9% -> 84.4%` (`+35.5 pp`)**, exact **McNemar test:** `lora_only=35`, `base_only=3`, **`p < 1e-6`**.
- **Vs 2.25× larger `Qwen3.5-9B` baseline:** fine-tuned `4B` outperforms `9B` by **`+38.8 pp`** (`84.4%` vs `45.6%`) while running faster and using less memory.
- **Training cost:** **368.4 s (~6.1 min)** on `RTX 5060 Ti 16 GB`, trainable params `32,464,896 / 4,238,216,192` (**0.77%**), saved adapter **123.91 MB**.
- **Monotonic dev loss (no overfitting):** `0.4420 -> 0.1447 -> 0.1412 -> 0.1393`.

## Breakdown by Category (`Qwen3.5-4B` bf16: Baseline -> BF16 LoRA)

| Category (`n`) | Baseline | After BF16 LoRA | Delta |
|---|---:|---:|---:|
| `extractive_qa` (30) | 24/30 (80.0%) | **30/30 (100.0%)** | +20.0 pp |
| `missing_data` (12) | 5/12 (41.7%) | **12/12 (100.0%)** | +58.3 pp |
| `rule_interpretation` (12) | 8/12 (66.7%) | **12/12 (100.0%)** | +33.3 pp |
| `tool_selection` (12) | 0/12 (0.0%) | **12/12 (100.0%)** | **+100.0 pp** |
| `compound_reasoning` (12) | 5/12 (41.7%) | **8/12 (66.7%)** | +25.0 pp |
| `numeric` (12) | 2/12 (16.7%) | 2/12 (16.7%) | 0.0 pp |

### Honest Engineering Takeaway (Limitations & Trade-offs)
- **Why BF16 LoRA instead of 4-bit QLoRA?** `Qwen3.5` uses hybrid Gated-DeltaNet/attention layers where 4-bit quantization can degrade training stability (as noted by Unsloth); `4B` fits comfortably in 16 GB VRAM in full `bfloat16` with `gradient_checkpointing` (`10.5 GiB` peak).
- **Why 4 categories hit `100.0%` on `test` (`n=90`):** `train` (`n=180`) and `test` (`n=90`) are stratified splits from the same benchmark distribution (`benchmark.jsonl`), so high scores on `tool_selection`, `missing_data`, `rule_interpretation`, and `extractive_qa` reflect strong in-distribution schema/format adaptation rather than universal reasoning. True out-of-distribution generalization requires evaluation on an independent external holdout (`n=150`) — planned as the next iteration.
- **Why `numeric` stayed at `16.7%`:** Completion-only SFT without chain-of-thought or a calculator tool cannot fix multi-step arithmetic inside a 4B model — **and that is exactly why `tool_selection` hitting `100.0%` (`0/12 -> 12/12`) matters**: in production, the fine-tuned 4B reliably routes numeric tasks to deterministic Python tools instead of hallucinating math.

## Repository Layout
- `train_qwen35_4b_lora.py` — completion-only SFT BF16 LoRA trainer (`r=16, alpha=32, all-linear`, cosine LR `2e-4`, gradient checkpointing) + paired McNemar evaluation.
- `eval_lmstudio_baseline.py` & `run_llama_eval.py` — apples-to-apples local CUDA `llama.cpp` GGUF baseline evaluators.
- `results/` — full JSON metrics (`eval_report_qwen35_4b.json`, `eval_qwen35_4b.json`, `eval_qwen35_9b.json`) and markdown report.
