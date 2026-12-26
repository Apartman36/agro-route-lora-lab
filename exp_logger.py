#!/usr/bin/env python3
"""
SQLite Experiment Ledger for Agro Route LoRA Lab.
Records every training/evaluation run, epoch loss curve, and per-sample prediction/tool trace.
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    model_name TEXT NOT NULL,
    method TEXT NOT NULL,
    split TEXT NOT NULL,
    n_samples INTEGER NOT NULL,
    hyperparams_json TEXT,
    train_sec REAL,
    eval_sec REAL,
    tokens_per_sec REAL,
    peak_vram_mb REAL,
    adapter_mb REAL,
    trainable_params INTEGER,
    total_params INTEGER,
    json_valid_pct REAL,
    action_acc_pct REAL,
    task_acc_pct REAL,
    correct INTEGER,
    en_acc_pct REAL,
    ru_acc_pct REAL,
    by_category_json TEXT,
    by_language_json TEXT,
    mcnemar_vs_base_json TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS epoch_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    epoch INTEGER NOT NULL,
    train_loss REAL,
    dev_loss REAL,
    lr REAL,
    elapsed_sec REAL,
    peak_vram_mb REAL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS sample_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    sample_id TEXT NOT NULL,
    category TEXT,
    language TEXT,
    expected_json TEXT,
    pred_raw TEXT,
    router_raw TEXT,
    tool_called TEXT,
    tool_status TEXT,
    json_ok INTEGER,
    action_ok INTEGER,
    task_ok INTEGER,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE INDEX IF NOT EXISTS idx_samples_run ON sample_predictions(run_id);
CREATE INDEX IF NOT EXISTS idx_samples_cat ON sample_predictions(run_id, category);
CREATE INDEX IF NOT EXISTS idx_epochs_run ON epoch_metrics(run_id);
"""


def parse_pct(val: str | float | None) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    m = re.search(r"(\d+(?:\.\d+)?)%", str(val))
    return float(m.group(1)) if m else None


class ExperimentLedger:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def log_run(
        self,
        *,
        run_id: str,
        model_name: str,
        method: str,
        split: str,
        summary: dict[str, Any],
        hyperparams: dict[str, Any] | None = None,
        train_sec: float | None = None,
        peak_vram_mb: float | None = None,
        adapter_mb: float | None = None,
        trainable_params: int | None = None,
        total_params: int | None = None,
        mcnemar: dict[str, Any] | None = None,
        notes: str = "",
        created_at: str | None = None,
    ) -> None:
        ts = created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        by_lang = summary.get("by_language") or {}
        en_pct = parse_pct(by_lang.get("en"))
        ru_pct = parse_pct(by_lang.get("ru"))

        self.conn.execute(
            """
            INSERT OR REPLACE INTO runs (
                run_id, created_at, model_name, method, split, n_samples,
                hyperparams_json, train_sec, eval_sec, tokens_per_sec,
                peak_vram_mb, adapter_mb, trainable_params, total_params,
                json_valid_pct, action_acc_pct, task_acc_pct, correct,
                en_acc_pct, ru_acc_pct, by_category_json, by_language_json,
                mcnemar_vs_base_json, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                ts,
                model_name,
                method,
                split,
                int(summary.get("n", 0)),
                json.dumps(hyperparams or {}, ensure_ascii=False),
                train_sec,
                summary.get("elapsed_sec"),
                summary.get("tokens_per_sec"),
                peak_vram_mb,
                adapter_mb,
                trainable_params,
                total_params,
                summary.get("json_valid_pct"),
                summary.get("action_acc_pct"),
                summary.get("task_acc_pct"),
                summary.get("correct"),
                en_pct,
                ru_pct,
                json.dumps(summary.get("by_category") or {}, ensure_ascii=False),
                json.dumps(by_lang, ensure_ascii=False),
                json.dumps(mcnemar, ensure_ascii=False) if mcnemar is not None else None,
                notes,
            ),
        )
        self.conn.commit()

    def log_epochs(self, run_id: str, history: list[dict[str, Any]]) -> None:
        self.conn.execute("DELETE FROM epoch_metrics WHERE run_id = ?", (run_id,))
        for h in history:
            self.conn.execute(
                """
                INSERT INTO epoch_metrics (run_id, epoch, train_loss, dev_loss, lr, elapsed_sec, peak_vram_mb)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    int(h.get("epoch", 0)),
                    h.get("train_loss"),
                    h.get("dev_loss"),
                    h.get("lr"),
                    h.get("elapsed_sec"),
                    h.get("peak_vram_mb"),
                ),
            )
        self.conn.commit()

    def log_samples(self, run_id: str, details: list[dict[str, Any]]) -> None:
        self.conn.execute("DELETE FROM sample_predictions WHERE run_id = ?", (run_id,))
        self.conn.executemany(
            """
            INSERT INTO sample_predictions (
                run_id, sample_id, category, language, expected_json,
                pred_raw, router_raw, tool_called, tool_status,
                json_ok, action_ok, task_ok
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_id,
                    str(d.get("id", "")),
                    d.get("category"),
                    d.get("language"),
                    json.dumps(d.get("expected"), ensure_ascii=False) if d.get("expected") is not None else None,
                    str(d.get("raw", ""))[:400],
                    str(d.get("router_raw", ""))[:200] if d.get("router_raw") is not None else None,
                    d.get("tool_called"),
                    d.get("tool_status"),
                    int(bool(d.get("json_ok"))),
                    int(bool(d.get("action_ok"))),
                    int(bool(d.get("task_ok"))),
                )
                for d in details
            ],
        )
        self.conn.commit()

    def summary_rows(self) -> list[dict[str, Any]]:
        cur = self.conn.execute(
            """
            SELECT run_id, model_name, method, split, n_samples,
                   json_valid_pct, action_acc_pct, task_acc_pct, correct,
                   en_acc_pct, ru_acc_pct, train_sec, eval_sec, peak_vram_mb,
                   by_category_json, mcnemar_vs_base_json, notes
            FROM runs
            ORDER BY split, task_acc_pct DESC
            """
        )
        return [dict(r) for r in cur.fetchall()]


def backfill_existing(out_dir: Path, db_path: Path) -> None:
    ledger = ExperimentLedger(db_path)
    try:
        # 1. llama.cpp Q8_0 baselines (9B & 4B)
        for fn, run_id, model_name in [
            ("eval_qwen35_9b.json", "qwen35_9b_q8_test90", "Qwen/Qwen3.5-9B (Q8_0)"),
            ("eval_qwen35_4b.json", "qwen35_4b_q8_test90", "Qwen/Qwen3.5-4B (Q8_0)"),
        ]:
            p = out_dir / fn
            if p.exists():
                d = json.loads(p.read_text(encoding="utf-8"))
                summary = d.get("summary", d)
                ledger.log_run(
                    run_id=run_id,
                    model_name=model_name,
                    method="base_q8",
                    split="test_90",
                    summary=summary,
                    hyperparams={"quant": "Q8_0", "backend": "llama.cpp", "reasoning_budget": 0},
                    notes="Zero-shot GGUF Q8_0 baseline via llama.cpp CUDA",
                )
                if "details" in d and isinstance(d["details"], list):
                    ledger.log_samples(run_id, d["details"])

        # 2. BF16 base + CE-LoRA on test_90
        rep_p = out_dir / "eval_report_qwen35_4b.json"
        if rep_p.exists():
            rep = json.loads(rep_p.read_text(encoding="utf-8"))
            ledger.log_run(
                run_id="qwen35_4b_bf16_base_test90",
                model_name="Qwen/Qwen3.5-4B (bf16)",
                method="base_bf16",
                split="test_90",
                summary=rep["baseline_test"],
                hyperparams={"dtype": "bfloat16", "do_sample": False},
                notes="Zero-shot bf16 PyTorch baseline on test_90",
            )
            ledger.log_run(
                run_id="qwen35_4b_ce_lora_test90",
                model_name="Qwen/Qwen3.5-4B + CE-LoRA",
                method="ce_lora",
                split="test_90",
                summary=rep["lora_test"],
                hyperparams={**rep.get("lora_config", {}), "loss_type": "ce", "vision_layers": 0},
                train_sec=rep.get("train_sec"),
                peak_vram_mb=rep.get("peak_vram_mb"),
                adapter_mb=rep.get("adapter_mb"),
                trainable_params=rep.get("trainable_params"),
                total_params=rep.get("total_params"),
                mcnemar=rep.get("mcnemar"),
                notes="Completion-only CE-SFT BF16 LoRA (r=16, alpha=32, all-linear text-only, 3 ep)",
            )
            epochs = [{"epoch": 0, "train_loss": None, "dev_loss": rep.get("init_dev_loss")}] + rep.get("history", [])
            ledger.log_epochs("qwen35_4b_ce_lora_test90", epochs)

        # 3. BF16 base + CE-LoRA on OOD holdout (n=150)
        ood_p = out_dir / "eval_ood_holdout_150.json"
        if ood_p.exists():
            ood = json.loads(ood_p.read_text(encoding="utf-8"))
            ledger.log_run(
                run_id="qwen35_4b_bf16_base_ood150",
                model_name="Qwen/Qwen3.5-4B (bf16)",
                method="base_bf16",
                split="ood_150",
                summary=ood["baseline"],
                hyperparams={"dtype": "bfloat16", "do_sample": False},
                notes="Zero-shot bf16 PyTorch baseline on external OOD holdout (n=150)",
            )
            ledger.log_run(
                run_id="qwen35_4b_ce_lora_ood150",
                model_name="Qwen/Qwen3.5-4B + CE-LoRA",
                method="ce_lora",
                split="ood_150",
                summary=ood["lora"],
                hyperparams={"r": 16, "alpha": 32, "loss_type": "ce", "epochs": 3, "vision_layers": 0},
                mcnemar=ood.get("mcnemar"),
                notes="CE-SFT BF16 LoRA evaluated zero-shot on external OOD holdout (n=150)",
            )
    finally:
        ledger.close()


if __name__ == "__main__":
    out_dir = Path(".")
    db_path = out_dir / "experiments.sqlite"
    backfill_existing(out_dir, db_path)
    led = ExperimentLedger(db_path)
    for row in led.summary_rows():
        print(
            f"{row['split']:8s} | {row['run_id']:30s} | acc={row['task_acc_pct']:5.1f}% "
            f"({row['correct']:3d}/{row['n_samples']:3d}) | JSON={row['json_valid_pct']:5.1f}% | "
            f"EN={row['en_acc_pct']} RU={row['ru_acc_pct']}"
        )
    led.close()
