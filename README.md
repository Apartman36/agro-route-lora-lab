# agro-route-lora-lab

[![CI](https://github.com/Apartman36/agro-route-lora-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Apartman36/agro-route-lora-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Reproducible **BF16 LoRA fine-tuning (CE-SFT vs DFT-SFT controlled ablation)** + **2-step non-oracular deterministic tool-calling router** for bilingual (EN/RU) structured agricultural reasoning on a single consumer GPU (**NVIDIA GeForce RTX 5060 Ti 16 GB VRAM**).

![Benchmark Comparison](assets/benchmark_comparison.svg)

## Headline Results

All evaluations use greedy decoding (`do_sample=False`, `enable_thinking=False`) and strict schema/tolerance scoring across two splits:
- **Held-out `test_90`**: `n=90` (70 EN, 20 RU), 6 reasoning/extraction categories.
- **External OOD `holdout_150`**: `n=150` (75 EN, 75 RU), unseen synthetic templates and phrasing.

| Model / Method | Held-out `test_90` | External OOD `holdout_150` | JSON Valid | EN / RU (OOD) | Notes |
|---|---:|---:|---:|---:|---|
| `Qwen3.5-9B` (`Q8_0`, zero-shot) | 45.6% (41/90) | — | 98.9% | — | `llama.cpp` CUDA (`36.8 tok/s`), RU 10.0% |
| `Qwen3.5-4B` (`Q8_0`, zero-shot) | 53.3% (48/90) | — | 96.7% | — | `llama.cpp` CUDA (`58.9 tok/s`), RU 35.0% |
| `Qwen3.5-4B` (`bf16`, zero-shot) | 48.9% (44/90) | 50.7% (76/150) | 90.0% | 57.3% / 44.0% | PyTorch baseline |
| `Qwen3.5-4B` + **DFT-LoRA** (raw) | 57.8% (52/90) | 47.3% (71/150) | 100.0% | 49.3% / 45.3% | Controlled ablation (`arXiv:2508.05629`) |
| `Qwen3.5-4B` + **CE-LoRA** (raw) | **84.4%** (76/90) | **72.0%** (108/150) | 100.0% | 73.3% / 70.7% | +35.5 pp test (`p<1e-6`), +21.3 pp OOD (`p=3e-6`) |
| `Qwen3.5-4B` + **DFT-LoRA + Tools** | 88.9% (80/90) | 80.0% (120/150) | 100.0% | 81.3% / 78.7% | Tool router rescues numeric & compound |
| `Qwen3.5-4B` + **CE-LoRA + Tools** | **100.0%** (90/90) | **99.3%** (149/150) | **100.0%** | **100.0% / 98.7%** | 2-step non-oracular router + FAO-56 tools |

### Key Empirical Findings

1. **Small fine-tuned 4B beats 9B zero-shot by +38.8 pp (and +54.4 pp with tools):**
   - `Qwen3.5-4B + CE-LoRA` (`123.9 MB` adapter, `6.1 min` training, `10.8 GB` peak VRAM) jumps from `48.9% -> 84.4%` on `test_90` (McNemar `lora_only=35, base_only=3, p < 1e-6`) and `50.7% -> 72.0%` on external OOD `holdout_150` (McNemar `lora_only=40, base_only=8, p = 3e-6`).
   - Verified `0 / 496` vision-branch LoRA tensors (`32,464,896 / 4,238,216,192 = 0.77%` trainable parameters, strictly language Gated DeltaNet + attention + MLP layers).

2. **Controlled Ablation — Why DFT (`arXiv:2508.05629`) Underperforms CE on Short Structured JSON:**
   - Holding every hyperparameter identical (`r=16, alpha=32, all-linear, bf16, 3 ep, lr=2e-4, seed=42`), replacing standard CE with Dynamic Fine-Tuning (`stop_grad(p_t) * CE_t`) caused `dev_ce` to diverge (`0.442 -> 0.8638` vs CE's `0.442 -> 0.1393`) and collapsed `missing_data` accuracy to `0/20 (0%)` on OOD (`0/12` on `test_90`).
   - **Root cause:** In compact JSON outputs (`{"action": "ASK_FOR_DATA"}`), ~90% of tokens are high-probability syntax (`mean_p_t = 0.949`), whereas the 1–2 rare decision tokens (`ASK_FOR_DATA`, tool IDs) start with low probability (`p_t ~ 0.01–0.05`). Weighting by `stop_grad(p_t)` starves gradients on these rare decision tokens by `20x–100x` while reinforcing the majority `ANSWER` mode — even though DFT slightly improved `extractive_qa` (`39/40` vs `38/40`).

3. **2-Step Non-Oracular Tool Router Closes the Numeric Bottleneck (72.0% -> 99.3% OOD):**
   - Raw `CE-LoRA` achieved `90.0%` (`108/120`) on non-numeric OOD tasks but `0/30 (0.0%)` on floating-point FAO-56 arithmetic (`gdd`, `vpd`, `et0`, `rain_deficit`).
   - Using the **same loaded `Qwen3.5-4B` weights** with `peft_model.disable_adapter()` (zero extra VRAM), Step 1 inspects only the user question, context, and `inputs` (never benchmark categories) to emit `{"tool": "<name|NONE>"}`.
   - Step 2 executes deterministic unit-validated Python calculators (`agro_tools.py`), failing closed to `{"action": "ASK_FOR_DATA"}` on missing fields or unsupported units (`°F`, `inch`), and falls back to the active LoRA adapter on `NONE`.

![OOD Category Breakdown](assets/category_breakdown.svg)

## External OOD Holdout (`n=150`) by Category

| Category (n) | Base `bf16` | `DFT-LoRA` | `CE-LoRA` | `CE-LoRA + Tools` |
|---|---:|---:|---:|---:|
| `extractive_qa` (40) | 95.0% (38/40) | **97.5%** (39/40) | 95.0% (38/40) | **97.5%** (39/40) |
| `missing_data` (20) | 80.0% (16/20) | 0.0% (0/20) | **100.0%** (20/20) | **100.0%** (20/20) |
| `rule_interpretation` (20) | 65.0% (13/20) | 50.0% (10/20) | **100.0%** (20/20) | **100.0%** (20/20) |
| `tool_selection` (20) | 0.0% (0/20) | 60.0% (12/20) | **100.0%** (20/20) | **100.0%** (20/20) |
| `compound_reasoning` (20) | 45.0% (9/20) | 50.0% (10/20) | 50.0% (10/20) | **100.0%** (20/20) |
| `numeric` (30) | 0.0% (0/30) | 0.0% (0/30) | 0.0% (0/30) | **100.0%** (30/30) |
| **Total (150)** | **50.7%** | **47.3%** | **72.0%** | **99.3%** |

## Repository Structure

```text
agro-route-lora-lab/
├── agro_tools.py                # Deterministic FAO-56 & compound calculators with strict unit validation
├── exp_logger.py                # SQLite experiment ledger (runs, epoch_metrics, sample_predictions)
├── tool_router_eval.py          # 2-step non-oracular tool router evaluation
├── train_qwen35_4b_lora.py      # Qwen3.5-4B BF16 CE-LoRA training & test_90 eval
├── train_qwen35_4b_dft.py       # Controlled DFT-SFT (arXiv:2508.05629) ablation + full eval
├── eval_ood_holdout.py          # Paired external OOD holdout (n=150) evaluation
├── train_and_eval_lora.py       # Shared prompt builder, strict JSON scorer, exact McNemar test
├── eval_lmstudio_baseline.py    # OpenAI-compatible baseline evaluator
├── run_llama_eval.py            # Local llama.cpp CUDA server runner
├── configs/qwen35_4b_bf16.yaml  # Reproducible training & evaluation configuration
├── data/sample.jsonl            # Minimal schema-valid sample covering all 6 categories
├── tests/test_scorer_and_router.py  # Offline CPU unit tests (pytest)
├── results/                     # Sanitized JSON reports for all benchmark runs
├── assets/                      # Vector SVG charts generated directly from experiments.sqlite
└── .github/workflows/           # CI (ruff + pytest), CodeQL, OpenSSF Scorecard
```

## Quick Start (Offline CPU Tests & GPU Reproduction)

```bash
# 1. Run offline CPU unit tests (no GPU or model weights required)
pip install -e ".[dev]"
pytest -v

# 2. Train BF16 CE-LoRA or DFT-LoRA on a 16 GB consumer GPU
export LORA_MODEL_PATH="Qwen/Qwen3.5-4B"
python train_qwen35_4b_lora.py
python train_qwen35_4b_dft.py

# 3. Evaluate 2-step Tool Router on any trained adapter (logs to experiments.sqlite)
python tool_router_eval.py \
  --adapter-dir adapter_qwen35_4b \
  --method ce_lora_tools \
  --model-label "Qwen/Qwen3.5-4B + CE-LoRA + Tools" \
  --run-prefix qwen35_4b_ce_lora_tools
```

## Limitations & Scope
- `train=180 / dev=90 / test=90` is a focused domain-adaptation benchmark; external `holdout_150` tests unseen phrasing and parameter ranges, not open-domain general knowledge.
- The 2-step router currently dispatches to 5 domain-explicit calculators; arbitrary multi-step math outside these schemas would require a sandboxed Program-of-Thought executor.
- `causal_conv1d` and `flash-linear-attention` were not installed on Windows CUDA (`PyTorch 2.14+cu130`), so Qwen3.5 Gated DeltaNet ran via the reference PyTorch fallback (~46–54 tok/s).

## License
MIT — see [LICENSE](LICENSE).
