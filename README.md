# agro-route-lora-lab

[![CI](https://github.com/Apartman36/agro-route-lora-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Apartman36/agro-route-lora-lab/actions/workflows/ci.yml)
[![OpenSSF Scorecard](https://github.com/Apartman36/agro-route-lora-lab/actions/workflows/scorecard.yml/badge.svg)](https://github.com/Apartman36/agro-route-lora-lab/actions/workflows/scorecard.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Reproducible **post-training study (CE-SFT vs DFT-SFT vs Clamped-DFT vs Dr. GRPO RLVR)** + **2-step non-oracular deterministic tool-calling router** for bilingual (EN/RU) structured agricultural reasoning on a single consumer GPU (**NVIDIA GeForce RTX 5060 Ti 16 GB VRAM**).

Every experiment (20 runs, 1,860 per-sample traces, 4 training curves) is logged in a structured SQLite experiment ledger (`exp_logger.py`).

- **HuggingFace LoRA Adapter (123.9 MB BF16):** [Apartman/qwen35-4b-agro-route-lora](https://huggingface.co/Apartman/qwen35-4b-agro-route-lora)
- **Technical Write-up (DEV.to):** [Why Pure DFT Collapsed on Structured JSON (and How a 1-Line Clamp + Tool Router Hit 99.3% OOD on Qwen3.5-4B)](https://dev.to/apartman36/why-pure-dft-collapsed-on-structured-json-and-how-a-1-line-clamp-tool-router-hit-993-ood-on-3e76)

![Benchmark Comparison](assets/benchmark_comparison.svg)

## Headline Results (20 Runs)

All evaluations use greedy decoding (`do_sample=False`, `enable_thinking=False`) and strict schema/tolerance scoring across two splits:
- **Held-out `test_90`**: `n=90` (70 EN, 20 RU), 6 reasoning/extraction categories.
- **External OOD `holdout_150`**: `n=150` (75 EN, 75 RU), unseen synthetic templates and phrasing.

| Model / Method | Held-out `test_90` | External OOD `holdout_150` | JSON Valid | EN / RU (OOD) | Notes |
|---|---:|---:|---:|---:|---|
| `Qwen3.5-9B` (`Q8_0`, zero-shot) | 45.6% (41/90) | — | 98.9% | — | `llama.cpp` CUDA (`36.8 tok/s`), RU 10.0% |
| `Qwen3.5-4B` (`Q8_0`, zero-shot) | 53.3% (48/90) | — | 96.7% | — | `llama.cpp` CUDA (`58.9 tok/s`), RU 35.0% |
| `Qwen3.5-4B` (`bf16`, zero-shot) | 48.9% (44/90) | 50.7% (76/150) | 90.0% | 57.3% / 44.0% | PyTorch baseline |
| `Qwen3.5-4B` + **DFT-LoRA** (raw) | 57.8% (52/90) | 47.3% (71/150) | 100.0% | 49.3% / 45.3% | Pure `p_t * CE_t` (`arXiv:2508.05629`) |
| `Qwen3.5-4B` + **CE-LoRA** (raw) | **84.4%** (76/90) | 72.0% (108/150) | 100.0% | 73.3% / 70.7% | +35.5 pp test (`p<1e-6`), +21.3 pp OOD (`p=3e-6`) |
| `Qwen3.5-4B` + **Clamped-DFT** (raw) | 82.2% (74/90) | **72.7%** (109/150) | 100.0% | 73.3% / **72.0%** | `clamp(p_t, min=0.25) * CE_t`; **40/40 OOD QA** |
| `Qwen3.5-4B` + **Dr. GRPO** (RLVR raw) | **84.4%** (76/90) | **72.7%** (109/150) | 100.0% | **74.7%** / 70.7% | `arXiv:2503.20783`, 512 rollouts, `9.35 GB` VRAM |
| `Qwen3.5-4B` + **DFT-LoRA + Tools** | 88.9% (80/90) | 80.0% (120/150) | 100.0% | 81.3% / 78.7% | Tool router rescues numeric & compound |
| `Qwen3.5-4B` + **Clamped-DFT + Tools** | 98.9% (89/90) | 98.0% (147/150) | 100.0% | 98.7% / 97.3% | 40/40 OOD `extractive_qa`, 30/30 `numeric` |
| `Qwen3.5-4B` + **Dr. GRPO + Tools** | **100.0%** (90/90) | 98.7% (148/150) | 100.0% | **100.0%** / 97.3% | Perfect held-out + EN OOD |
| `Qwen3.5-4B` + **CE-LoRA + Tools** | **100.0%** (90/90) | **99.3%** (149/150) | **100.0%** | **100.0% / 98.7%** | Best overall end-to-end accuracy |

### Key Empirical Findings

1. **Controlled Ablation — Why Pure DFT (`arXiv:2508.05629`) Collapses on Structured JSON, and How Clamping Fixes It:**
   - Holding every hyperparameter identical (`r=16, alpha=32, all-linear text-only, 0/496 vision tensors, bf16, 3 ep, lr=2e-4, seed=42`), replacing standard CE with pure Dynamic Fine-Tuning (`stop_grad(p_t) * CE_t`) caused `dev_ce` to diverge (`0.442 -> 0.8638`) and collapsed `missing_data` to `0/20 (0%)` on OOD while slightly improving `extractive_qa` (`39/40` vs `38/40`).
   - **Root cause:** In compact JSON targets (`{"action": "ASK_FOR_DATA"}`), ~90% of tokens are high-probability syntax (`mean_p_t = 0.949`), whereas the 1–2 rare decision tokens (`ASK_FOR_DATA`, tool IDs) start with `p_t ~ 0.01–0.05`. Multiplying by `p_t` starves their gradient by `20x–100x`.
   - **Validated one-line fix (`Clamped-DFT`, `clamp(p_t, min=0.25) * CE_t`):** Capping down-weighting at `4x` completely cured divergence (`dev_ce: 0.442 -> 0.1449`), restored `missing_data` from `0/20 -> 20/20 (100%)`, lifted raw OOD accuracy from `47.3% -> 72.7%` (+25.4 pp over pure DFT, +0.7 pp over CE, best raw RU OOD `72.0%`), and became the **only model to hit `40/40 (100.0%)` on OOD `extractive_qa`**.

2. **RLVR / Dr. GRPO (`arXiv:2503.20783`) on Consumer 16 GB GPU:**
   - Warm-starting from `CE-LoRA`, 2 RL epochs of Dr. GRPO (`G=4`, 512 verifiable rollouts, unbiased `r_i - mean(r)` advantage, constant length normalization, deterministic Python verifier reward) ran in `381s` using only **`9,351 MB` peak VRAM**.
   - Improved raw OOD from `72.0% -> 72.7%` (best raw EN OOD `74.7%`), unlocked the first non-zero raw OOD `numeric` (`1/30`), and preserved `100%` on `missing_data`, `rule_interpretation`, and `tool_selection`.

3. **2-Step Non-Oracular Tool Router Closes the Numeric Bottleneck (`72.0% -> 99.3%` OOD):**
   - Raw 4B models get `0–3%` on floating-point FAO-56 arithmetic (`gdd`, `vpd`, `et0`, `rain_deficit`).
   - Using the **same loaded `Qwen3.5-4B` weights** with `peft_model.disable_adapter()` (zero extra VRAM), Step 1 inspects only question, context, and `inputs` (never benchmark categories) to emit `{"tool": "<name|NONE>"}`.
   - Step 2 runs unit-validated Python calculators (`agro_tools.py`), failing closed to `{"action": "ASK_FOR_DATA"}` on missing fields or invalid units (`°F`, `inch`), and falls back to the active LoRA adapter on `NONE`.

![OOD Category Breakdown](assets/category_breakdown.svg)

## External OOD Holdout (`n=150`) by Category

| Category (n) | Base `bf16` | `DFT` | `Clamped-DFT` | `CE` | `Dr. GRPO` | `CE + Tools` |
|---|---:|---:|---:|---:|---:|---:|
| `extractive_qa` (40) | 95.0% | 97.5% | **100.0%** (40/40) | 95.0% | 95.0% | 97.5% |
| `missing_data` (20) | 80.0% | 0.0% | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| `rule_interpretation` (20) | 65.0% | 50.0% | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| `tool_selection` (20) | 0.0% | 60.0% | 90.0% | **100.0%** | **100.0%** | **100.0%** |
| `compound_reasoning` (20) | 45.0% | 50.0% | 50.0% | 50.0% | 50.0% | **100.0%** |
| `numeric` (30) | 0.0% | 0.0% | 3.3% | 0.0% | 3.3% | **100.0%** |
| **Total (150)** | **50.7%** | **47.3%** | **72.7%** | **72.0%** | **72.7%** | **99.3%** |

## Repository Structure

```text
agro-route-lora-lab/
├── agro_tools.py                  # Deterministic FAO-56 & compound calculators with strict unit validation
├── exp_logger.py                  # SQLite experiment ledger (runs, epoch_metrics, sample_predictions)
├── tool_router_eval.py            # 2-step non-oracular tool router evaluation
├── train_qwen35_4b_lora.py        # Qwen3.5-4B BF16 CE-LoRA training & test_90 eval
├── train_qwen35_4b_dft.py         # Controlled DFT-SFT (arXiv:2508.05629) ablation
├── train_qwen35_4b_dft_clamped.py # Clamped-DFT (min_w=0.25) hypothesis test
├── train_qwen35_4b_drgrpo.py      # RLVR Dr. GRPO (arXiv:2503.20783) post-training
├── eval_ood_holdout.py            # Paired external OOD holdout (n=150) evaluation
├── upload_to_hf.py                # One-command HuggingFace Hub adapter + Model Card uploader
├── MODEL_CARD.md                  # Ready-to-publish HuggingFace Model Card
├── configs/qwen35_4b_bf16.yaml    # Reproducible training & evaluation configuration
├── data/sample.jsonl              # Minimal schema-valid sample covering all 6 categories
├── tests/test_scorer_and_router.py # Offline CPU unit tests (pytest)
├── results/                       # Sanitized JSON reports for all runs
├── assets/                        # Vector SVG charts generated directly from experiments.sqlite
└── .github/workflows/             # SHA-pinned CI (ruff + pytest), CodeQL, OpenSSF Scorecard
```

## Quick Start

```bash
# 1. Offline CPU tests (no GPU or model weights required)
pip install -e ".[dev]"
pytest -v

# 2. Reproduce SFT ablations & RLVR on a 16 GB consumer GPU
export LORA_MODEL_PATH="Qwen/Qwen3.5-4B"
python train_qwen35_4b_lora.py         # CE-LoRA
python train_qwen35_4b_dft.py          # Pure DFT-LoRA
python train_qwen35_4b_dft_clamped.py  # Clamped-DFT (min_w=0.25)
python train_qwen35_4b_drgrpo.py       # RLVR Dr. GRPO (warm-started from CE-LoRA)
```

## License
MIT — see [LICENSE](LICENSE).
