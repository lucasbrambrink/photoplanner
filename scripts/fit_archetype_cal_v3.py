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
    best_temp = round(1.0 + (best_temp - 1.0) * shrink, 4)
    best_mults = [round(1.0 + (m - 1.0) * shrink, 4) for m in best_mults]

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


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit cal_v3 per-archetype calibrator from verification_log.jsonl")
    parser.add_argument(
        "--log",
        type=Path,
        default=Path("data/weather_cache/verification_log.jsonl"),
        help="Path to verification_log.jsonl",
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
