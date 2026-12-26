#!/usr/bin/env python3
"""
Deterministic, unit-explicit agricultural calculators (FAO-56 eqs. 6, 11, 13)
plus compound heat+rain threshold evaluator.

Strictly non-oracular: takes only tool_name + typed inputs dict, validates units
and physical bounds, and fails closed (InputError -> ASK_FOR_DATA) on missing
or invalid inputs.
"""
from __future__ import annotations

import math
from typing import Any

REQUIRED: dict[str, tuple[str, ...]] = {
    "gdd": ("tmin", "tmax", "base", "temperature_unit"),
    "vpd": ("temperature", "rh", "temperature_unit"),
    "et0": ("temperature", "rn", "g", "u2", "es", "ea", "delta", "gamma", "temperature_unit"),
    "rain_deficit": ("target", "rain", "precipitation_unit"),
    "heat_rain_alert": (
        "daily_min",
        "daily_max",
        "base_c",
        "heat_threshold",
        "daily_rain",
        "rain_target_mm",
    ),
}

UNITS: dict[str, str] = {
    "gdd": "degC day",
    "vpd": "kPa",
    "et0": "mm/day",
    "rain_deficit": "mm",
    "heat_rain_alert": "",
}


class InputError(ValueError):
    """Raised when required fields are missing, units are unsupported, or values are out of range."""


def finite(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise InputError("Expected finite number")
    return float(value)


def vector(value: Any) -> list[float]:
    values = value if isinstance(value, list) else [value]
    if not values:
        raise InputError("Empty numeric series")
    return [finite(v) for v in values]


def validate(tool: str, data: dict[str, Any]) -> None:
    if tool not in REQUIRED:
        raise InputError(f"Unknown tool: {tool}")
    if not isinstance(data, dict):
        raise InputError("Inputs must be a dict")
    missing = [k for k in REQUIRED[tool] if k not in data or data[k] is None]
    if missing:
        raise InputError("Missing required inputs: " + ", ".join(missing))
    if "temperature_unit" in data and data["temperature_unit"] != "C":
        raise InputError("Temperature unit must be explicitly 'C'; refusing to convert or guess")
    if "precipitation_unit" in data and data["precipitation_unit"] != "mm":
        raise InputError("Precipitation unit must be explicitly 'mm'; refusing to convert or guess")


def execute_tool(tool: str, data: dict[str, Any]) -> dict[str, Any]:
    """Execute a deterministic agricultural tool or raise InputError."""
    validate(tool, data)

    if tool == "gdd":
        lo, hi, base = vector(data["tmin"]), vector(data["tmax"]), finite(data["base"])
        if len(lo) != len(hi) or any(a > b for a, b in zip(lo, hi)):
            raise InputError("Inconsistent tmin/tmax arrays")
        if any(not -60 <= t <= 60 for t in lo + hi) or not -20 <= base <= 40:
            raise InputError("Temperature out of physical domain [-60, 60] C")
        value = sum(max(0.0, (a + b) / 2.0 - base) for a, b in zip(lo, hi))
        return {"action": "ANSWER", "answer": f"{value:.6g}", "numeric": value, "unit": UNITS[tool], "tool": tool}

    if tool == "vpd":
        t, rh = finite(data["temperature"]), finite(data["rh"])
        if not -40 <= t <= 60 or not 0 <= rh <= 100:
            raise InputError("Requires -40<=T<=60 C and 0<=RH<=100 %")
        value = 0.6108 * math.exp(17.27 * t / (t + 237.3)) * (1.0 - rh / 100.0)
        return {"action": "ANSWER", "answer": f"{value:.6g}", "numeric": value, "unit": UNITS[tool], "tool": tool}

    if tool == "et0":
        t, rn, g, u2, es, ea, delta, gamma = (finite(data[k]) for k in REQUIRED[tool][:-1])
        if not -40 <= t <= 60 or not (0 <= u2 <= 30 and 0 <= ea <= es <= 15 and 0 < delta < 2 and 0 < gamma < 1):
            raise InputError("Invalid FAO-56 Penman-Monteith inputs")
        value = (
            0.408 * delta * (rn - g) + gamma * (900.0 / (t + 273.0)) * u2 * (es - ea)
        ) / (delta + gamma * (1.0 + 0.34 * u2))
        return {"action": "ANSWER", "answer": f"{value:.6g}", "numeric": value, "unit": UNITS[tool], "tool": tool}

    if tool == "rain_deficit":
        target, rain = finite(data["target"]), vector(data["rain"])
        if target < 0 or any(v < 0 for v in rain):
            raise InputError("Negative precipitation or target")
        value = max(0.0, target - sum(rain))
        return {"action": "ANSWER", "answer": f"{value:.6g}", "numeric": value, "unit": UNITS[tool], "tool": tool}

    if tool == "heat_rain_alert":
        lo = vector(data["daily_min"])
        hi = vector(data["daily_max"])
        base_c = finite(data["base_c"])
        heat_thr = finite(data["heat_threshold"])
        rain = vector(data["daily_rain"])
        rain_tgt = finite(data["rain_target_mm"])
        if len(lo) != len(hi) or any(a > b for a, b in zip(lo, hi)):
            raise InputError("Inconsistent daily_min/daily_max arrays")
        if any(v < 0 for v in rain) or rain_tgt < 0:
            raise InputError("Negative precipitation")
        gdd_sum = sum(max(0.0, (a + b) / 2.0 - base_c) for a, b in zip(lo, hi))
        rain_sum = sum(rain)
        label = "ALERT" if (gdd_sum > heat_thr and rain_sum < rain_tgt) else "OK"
        return {
            "action": "ANSWER",
            "answer": label,
            "gdd_sum": round(gdd_sum, 4),
            "rain_sum": round(rain_sum, 4),
            "tool": tool,
        }

    raise InputError(f"Unsupported tool: {tool}")
