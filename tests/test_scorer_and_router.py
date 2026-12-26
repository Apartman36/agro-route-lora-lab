"""Offline CPU unit tests for deterministic agricultural tools, SQLite ledger, and JSON parsing."""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import pytest

from agro_tools import InputError, execute_tool
from exp_logger import ExperimentLedger, parse_pct


def test_gdd_exact():
    res = execute_tool(
        "gdd",
        {"tmin": [8, 12, 13], "tmax": [18, 23, 28], "base": 10, "temperature_unit": "C"},
    )
    assert res["action"] == "ANSWER"
    assert math.isclose(res["numeric"], 21.0, rel_tol=1e-6)


def test_vpd_exact():
    res = execute_tool("vpd", {"temperature": 25, "rh": 82, "temperature_unit": "C"})
    assert res["action"] == "ANSWER"
    assert math.isclose(res["numeric"], 0.5702, rel_tol=1e-3)


def test_et0_exact():
    res = execute_tool(
        "et0",
        {
            "temperature": 12,
            "rn": 5,
            "g": 0,
            "u2": 3,
            "es": 2.4,
            "ea": 1.3,
            "delta": 0.15,
            "gamma": 0.066,
            "temperature_unit": "C",
        },
    )
    assert res["action"] == "ANSWER"
    assert math.isclose(res["numeric"], 3.507657, rel_tol=1e-4)


def test_rain_deficit_floors_at_zero():
    res = execute_tool(
        "rain_deficit",
        {"target": 26.1, "rain": [0.5, 8.1, 2.7, 8.9, 7.4], "precipitation_unit": "mm"},
    )
    assert res["action"] == "ANSWER"
    assert res["numeric"] == 0.0


def test_heat_rain_alert_ok_and_alert():
    ok_res = execute_tool(
        "heat_rain_alert",
        {
            "daily_min": [3.5, 22.5, 5.5, 16.5],
            "daily_max": [11.5, 30.0, 11.0, 25.5],
            "base_c": 0,
            "heat_threshold": 61.75,
            "daily_rain": [2.3, 3.7, 1.5, 4.8],
            "rain_target_mm": 12.3,
            "temperature_unit": "C",
            "precipitation_unit": "mm",
        },
    )
    assert ok_res["answer"] == "OK"

    alert_res = execute_tool(
        "heat_rain_alert",
        {
            "daily_min": [15, 16, 18],
            "daily_max": [25, 28, 30],
            "base_c": 10,
            "heat_threshold": 20,
            "daily_rain": [1.0, 2.0, 0.5],
            "rain_target_mm": 15.0,
            "temperature_unit": "C",
            "precipitation_unit": "mm",
        },
    )
    assert alert_res["answer"] == "ALERT"


def test_invalid_unit_fails_closed():
    with pytest.raises(InputError):
        execute_tool("gdd", {"tmin": [8], "tmax": [18], "base": 10, "temperature_unit": "F"})

    with pytest.raises(InputError):
        execute_tool("rain_deficit", {"target": 20, "rain": [5], "precipitation_unit": "inch"})


def test_missing_required_field_fails_closed():
    with pytest.raises(InputError):
        execute_tool("vpd", {"temperature": 20, "temperature_unit": "C"})


def test_sqlite_experiment_ledger_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "test.sqlite"
        led = ExperimentLedger(db_path)
        led.log_run(
            run_id="smoke_run_1",
            model_name="Qwen3.5-4B",
            method="dft_lora_tools",
            split="test_90",
            summary={
                "n": 2,
                "json_valid_pct": 100.0,
                "action_acc_pct": 100.0,
                "task_acc_pct": 100.0,
                "correct": 2,
                "by_category": {"numeric": "1/1 (100.0%)"},
                "by_language": {"en": "1/1 (100.0%)", "ru": "1/1 (100.0%)"},
            },
        )
        led.log_epochs("smoke_run_1", [{"epoch": 1, "train_loss": 0.25, "dev_loss": 0.14}])
        led.log_samples(
            "smoke_run_1",
            [
                {
                    "id": "s1",
                    "category": "numeric",
                    "language": "en",
                    "raw": '{"action":"ANSWER","answer":"21"}',
                    "tool_called": "gdd",
                    "tool_status": "tool_ok",
                    "json_ok": True,
                    "action_ok": True,
                    "task_ok": True,
                }
            ],
        )
        rows = led.summary_rows()
        assert len(rows) == 1
        assert rows[0]["task_acc_pct"] == 100.0
        assert rows[0]["en_acc_pct"] == 100.0
        assert parse_pct("70/75 (93.3%)") == 93.3
        led.close()


def test_sample_jsonl_schema():
    sample_path = Path(__file__).resolve().parent.parent / "data" / "sample.jsonl"
    assert sample_path.exists()
    rows = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 6
    categories = {r["category"] for r in rows}
    assert {"numeric", "missing_data", "compound_reasoning", "tool_selection"}.issubset(categories)
