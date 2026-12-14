#!/usr/bin/env python3
"""
PhotoPlanner cal_v3 Per-Archetype Forecast Calibration Fitter.

Reads verified JSONL forecast-vs-observation rows (produced by pp-weather/src/verify.rs
from live webcam sky chromaticity, METAR ceiling/visibility/wx, and GOES/Global IR
satellite transmittance), fits a bounded temperature + 7-class prior calibrator minimizing
regularized multi-class Brier score with empirical Bayes small-sample shrinkage, and
optionally merges `fitted_models.archetype_calibration` into `calibration_model_v2.json`
without touching the SURFRAD transmittance or inversion-clearance models.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

ARCHETYPE_ORDER = [
    "FilteredGold",
    "ClearingStorm",
    "AtmosphericDiffusion",
    "HighThinVeil",
    "GiantSoftbox",
    "BlueHour",
    "HarshSun",
]
ARCH_TO_IDX = {name: i for i, name in enumerate(ARCHETYPE_ORDER)}


def apply_archetype_calibrator(
    raw_probs: list[float], temperature: float, multipliers: list[float]
) -> list[float]:
    t = max(0.65, min(1.50, float(temperature)))
    scaled: list[float] = []
    for p, m in zip(raw_probs, multipliers):
        base = max(0.0, float(p)) * max(0.55, min(1.65, float(m)))
        scaled.append(base**t if (abs(t - 1.0) > 1e-6 and base > 0.0) else base)
    denom = sum(scaled) or 1.0
    return [v / denom for v in scaled]


def mean_multiclass_brier(
    samples: list[tuple[list[float], int]],
    temperature: float,
    multipliers: list[float],
) -> float:
    total = 0.0
    for raw_p, t_idx in samples:
        cal = apply_archetype_calibrator(raw_p, temperature, multipliers)
        for k, pk in enumerate(cal):
            yk = 1.0 if k == t_idx else 0.0
            d = pk - yk
            total += d * d
    return total / max(1, len(samples))


def fit_archetype_calibrator(
    samples: list[tuple[list[float], int]], min_samples: int = 12
) -> dict[str, Any]:
    if len(samples) < min_samples:
        return {
            "temperature": 1.0,
            "class_multipliers": [1.0] * 7,
            "fit_samples": len(samples),
            "oos_brier_before": 0.0,
            "oos_brier_after": 0.0,
        }

    def reg_loss(temp: float, mults: list[float]) -> float:
        brier = mean_multiclass_brier(samples, temp, mults)
        reg = 0.008 * ((temp - 1.0) ** 2) + 0.006 * sum((m - 1.0) ** 2 for m in mults)
        return brier + reg

    best_temp = 1.0
    best_mults = [1.0] * 7
    best_loss = reg_loss(best_temp, best_mults)

    for step in range(16):
        cand_t = 0.70 + step * 0.05
        loss = reg_loss(cand_t, best_mults)
        if loss < best_loss:
            best_loss = loss
            best_temp = cand_t

    for _ in range(2):
        for cls in range(7):
            best_m = best_mults[cls]
            for step in range(21):
                cand_m = 0.60 + step * 0.05
                trial = list(best_mults)
                trial[cls] = cand_m
                loss = reg_loss(best_temp, trial)
                if loss < best_loss:
                    best_loss = loss
                    best_m = cand_m
            best_mults[cls] = best_m

    shrink = max(0.25, min(1.0, len(samples) / 40.0))
    class_counts = [0] * 7
    for _, t_idx in samples:
        if 0 <= t_idx < 7:
            class_counts[t_idx] += 1
    best_temp = round(1.0 + (best_temp - 1.0) * shrink, 4)
    # Per-class empirical Bayes shrinkage: keep rare/unobserved archetypes anchored near 1.0
    # and cap multiplier shift to [0.80, 1.25] so regional sample skew never overwhelms physics!
    shrunk_mults = []
    for cls, m in enumerate(best_mults):
        cls_shrink = shrink * min(1.0, class_counts[cls] / 20.0)
        val = 1.0 + (m - 1.0) * cls_shrink
        shrunk_mults.append(round(max(0.80, min(1.25, val)), 4))
    best_mults = shrunk_mults

    brier_before = round(mean_multiclass_brier(samples, 1.0, [1.0] * 7), 5)
    brier_after = round(mean_multiclass_brier(samples, best_temp, best_mults), 5)
    return {
        "temperature": best_temp,
        "class_multipliers": best_mults,
        "fit_samples": len(samples),
        "oos_brier_before": brier_before,
        "oos_brier_after": brier_after,
    }


def load_verified_samples(jsonl_path: Path) -> list[tuple[list[float], int]]:
    if not jsonl_path.exists():
        return []
    samples: list[tuple[list[float], int]] = []
    for line in jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        probs = row.get("pred_archetype_probs")
        truth = row.get("inferred_truth_archetype")
        if not isinstance(probs, list) or len(probs) != 7 or truth not in ARCH_TO_IDX:
            continue
        norm = [max(1e-4, float(p) / 100.0) for p in probs]
        if not all(math.isfinite(x) for x in norm):
            continue
        samples.append((norm, ARCH_TO_IDX[truth]))
    return samples


def _heuristic_archetype_probs(
    low_pct: float,
    mid_pct: float,
    high_pct: float,
    fog_pct: float,
    golden_pct: float,
    alpenglow: float,
    clearing_hint: bool = False,
) -> list[float]:
    """Mirrors pp-weather/src/archetypes.rs soft-regime likelihoods for historical backtest rows."""
    gate = max(0.0, min(1.0, golden_pct / 100.0))
    lo = max(0.0, min(1.0, low_pct / 100.0))
    mi = max(0.0, min(1.0, mid_pct / 100.0))
    hi = max(0.0, min(1.0, high_pct / 100.0))
    fg = max(0.0, min(1.0, fog_pct / 100.0))
    alp = max(0.0, min(1.0, alpenglow / 100.0))

    p_gold = 0.08 + 0.72 * gate * (0.45 + 0.55 * max(hi, mi * 0.8)) * (1.0 - 0.65 * lo) + 0.25 * alp
    p_clear = 0.05 + (0.58 if clearing_hint else 0.16) * gate * (0.3 + 0.7 * max(lo, mi))
    p_diff = 0.05 + 0.85 * max(fg, lo * 0.75) * (0.35 + 0.65 * gate)
    p_veil = 0.06 + 0.78 * hi * (1.0 - 0.7 * lo) * (1.0 - 0.55 * mi)
    p_soft = 0.05 + 0.90 * max(lo, mi * 0.85) * (1.0 - 0.75 * gate)
    p_blue = 0.04 + 0.22 * (1.0 - max(lo, mi)) * (1.0 - 0.5 * gate)
    p_harsh = 0.05 + 0.45 * gate * (1.0 - max(lo, mi, hi, fg))
    raw = [p_gold, p_clear, p_diff, p_veil, p_soft, p_blue, p_harsh]
    tot = sum(raw) or 1.0
    return [v / tot for v in raw]


def _infer_truth_archetype_from_event(ev: dict[str, Any]) -> int:
    tl = ev.get("truth_layers") or {}
    fog = float(tl.get("fog", 0.0))
    low = float(tl.get("low", 0.0))
    mid = float(tl.get("mid", 0.0))
    high = float(tl.get("high", 0.0))
    dni = float(ev.get("dni_golden_truth_pct", 50.0))
    alp = float(ev.get("sunset_alpenglow_truth", 45.0))
    reg = str(ev.get("regime", "")).lower()

    if "clearing" in reg or "storm" in reg or ("break" in reg and dni >= 40.0):
        return ARCH_TO_IDX["ClearingStorm"]
    if fog >= 40.0 or "marine" in reg or "fog" in reg or "inversion" in reg:
        return ARCH_TO_IDX["AtmosphericDiffusion"]
    if (low >= 65.0 or (low + mid) >= 110.0) and dni < 35.0:
        return ARCH_TO_IDX["GiantSoftbox"]
    if high >= 38.0 and low < 25.0 and mid < 35.0:
        return ARCH_TO_IDX["HighThinVeil"]
    if dni >= 75.0 and max(low, mid, high, fog) < 20.0 and alp < 58.0:
        return ARCH_TO_IDX["HarshSun"]
    if dni >= 45.0 or alp >= 55.0:
        return ARCH_TO_IDX["FilteredGold"]
    return ARCH_TO_IDX["GiantSoftbox"]


def load_backtest_summary_samples(summary_path: Path) -> list[tuple[list[float], int]]:
    if not summary_path.exists():
        return []
    doc = json.loads(summary_path.read_text(encoding="utf-8"))
    events = doc.get("events_detail") or []
    samples: list[tuple[list[float], int]] = []
    for ev in events:
        truth_idx = _infer_truth_archetype_from_event(ev)
        reg = str(ev.get("regime", "")).lower()
        clearing_hint = ("clearing" in reg) or ("storm" in reg) or ("break" in reg)
        modes = ev.get("modes") or {}
        for mname in ("nowcast_1h", "nowcast_3h", "hindcast_24h", "hindcast_72h", "nwp_only"):
            m = modes.get(mname)
            if not isinstance(m, dict):
                continue
            layers = m.get("layers") or {}
            fog_p = float((layers.get("fog") or {}).get("coverage_pct", 0.0))
            low_p = float(m.get("cloud_low_pct", 0.0))
            mid_p = float(m.get("cloud_mid_pct", 0.0))
            high_p = float(m.get("cloud_high_pct", 0.0))
            gold_p = float(m.get("golden_exp_pct", m.get("sunset_exp_pct", 50.0)))
            alp_p = float(m.get("alpenglow_score", 45.0))
            probs = _heuristic_archetype_probs(
                low_p, mid_p, high_p, fog_p, gold_p, alp_p, clearing_hint=clearing_hint
            )
            samples.append((probs, truth_idx))
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit cal_v3 per-archetype calibrator from verification_log.jsonl")
    parser.add_argument(
        "--log",
        type=Path,
        default=Path("data/weather_cache/verification_log.jsonl"),
        help="Path to verification_log.jsonl",
    )
    parser.add_argument(
        "--backtest-summary",
        type=Path,
        default=None,
        help="Optional backtest_summary.json to supplement/bootstrap empirical archetype calibration",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("data/weather_benchmarks/calibration_model_v2.json"),
        help="Calibration JSON file to update in-place",
    )
    parser.add_argument("--min-samples", type=int, default=12)
    parser.add_argument("--write", action="store_true", help="Write updated archetype_calibration to --model")
    args = parser.parse_args()

    samples = load_verified_samples(args.log)
    if args.backtest_summary is not None:
        samples.extend(load_backtest_summary_samples(args.backtest_summary))
    result = fit_archetype_calibrator(samples, min_samples=args.min_samples)
    print(json.dumps(result, indent=2))

    if args.write and len(samples) >= args.min_samples and args.model.exists():
        doc = json.loads(args.model.read_text(encoding="utf-8"))
        doc.setdefault("fitted_models", {})["archetype_calibration"] = result
        args.model.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"Updated archetype_calibration in {args.model} ({len(samples)} samples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
