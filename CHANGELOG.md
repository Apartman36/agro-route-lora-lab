# Changelog

All notable changes to this project are documented in this file.

## [0.3.0] - 2026-12-26
### Added
- **RLVR / Dr. GRPO Post-Training (`train_qwen35_4b_drgrpo.py`)**: Implemented Dr. GRPO (`arXiv:2503.20783`, unbiased advantage `r_i - mean(r)`, constant length normalization, PPO ratio clipping, deterministic Python verifier reward) warm-started from `CE-LoRA` (512 rollouts, `9.35 GB` peak VRAM). Raw OOD rose `72.0% -> 72.7%` (EN `74.7%`, first non-zero raw OOD numeric `1/30`, zero regression on `missing_data`/`rule_interpretation`/`tool_selection`); with Tool Router reached **100.0% `test_90` / 98.7% `ood_150`**.
- **Clamped-DFT Hypothesis Validation (`train_qwen35_4b_dft_clamped.py`)**: Tested our mechanistic hypothesis from `v0.2.0` by floor-clamping DFT token weights at `clamp(p_t, min=0.25) * CE_t`. Completely cured DFT's divergence (`dev_ce` `0.8638 -> 0.1449`) and rare-token collapse (`missing_data` `0% -> 100%`), lifted raw OOD from `47.3% -> 72.7%` (+25.4 pp over pure DFT, +0.7 pp over CE, RU `72.0%`), and became the **only model to achieve 40/40 (100.0%) on OOD `extractive_qa`**.
- **20-Run SQLite Ledger & Updated SVG Charts**: `experiments.sqlite` now tracks 20 benchmark runs, 1,860 per-sample prediction/tool traces, and 4 training curves.

## [0.2.0] - 2026-12-26
### Added
- **2-Step Non-Oracular Tool Router (`tool_router_eval.py`, `agro_tools.py`)**: Base `Qwen3.5-4B` (adapter disabled, zero extra VRAM) routes structured-input queries to 5 deterministic FAO-56 / agrometeorological calculators (`gdd`, `vpd`, `et0`, `rain_deficit`, `heat_rain_alert`) with strict unit and physical-bound validation (fail-closed to `ASK_FOR_DATA`), falling back to the active LoRA adapter for all other queries.
- **Controlled DFT-SFT Ablation (`train_qwen35_4b_dft.py`)**: Implemented Dynamic Fine-Tuning (`arXiv:2508.05629`, `stop_grad(p_t) * CE_t`) under identical hyperparameters (`r=16, alpha=32, all-linear text-only, 3 ep, lr=2e-4, seed=42`) to measure CE vs DFT on short structured JSON outputs.
- **SQLite Experiment Ledger (`exp_logger.py`)**: Logs every run, epoch loss curve, and per-sample prediction/tool trace (`runs`, `epoch_metrics`, `sample_predictions`).
- **External OOD Holdout Evaluation (`eval_ood_holdout.py`, `n=150`, 75 EN / 75 RU)**: Verified generalization beyond the in-distribution `test_90` split.
- **Repository Hardening**: MIT `LICENSE`, `pyproject.toml`, `configs/qwen35_4b_bf16.yaml`, `data/sample.jsonl`, offline CPU `pytest` suite (`tests/test_scorer_and_router.py`), GitHub Actions CI (`ci.yml`, `codeql.yml`, `scorecard.yml`), and vector SVG benchmark charts (`assets/`).

### Key Results
- `Qwen3.5-4B + CE-LoRA + 2-Step Tool Router`: **100.0% (90/90)** on held-out `test_90` and **99.3% (149/150)** on external OOD `holdout_150` (`numeric` 0% -> 100%, `compound_reasoning` 50% -> 100%, `EN` 100.0%, `RU` 98.7%).
- **Controlled Ablation Finding**: On compact structured JSON targets, `DFT-LoRA` collapsed on rare action tokens (`missing_data` 0/20, `dev_ce` 0.442 -> 0.864, OOD 47.3%) while slightly improving `extractive_qa` (39/40 vs 38/40), confirming that `stop_grad(p_t)` starves gradients on low-probability schema decision tokens.

## [0.1.0] - 2026-12-24
### Added
- Initial `Qwen3.5-4B` vs `Qwen3.5-9B` (`Q8_0` via `llama.cpp`) baselines and `Qwen3.5-4B` BF16 `CE-LoRA` training/evaluation scripts (`test_90`: 48.9% -> 84.4%, McNemar `p < 1e-6`).
