#!/usr/bin/env python3
"""
Nationwide Empirical Calibration v2 Trainer (`scripts/fit_calibration_v2.py`).

Evaluates the overhauled Rust corridor radiative-transfer solver across ALL 7 NOAA SURFRAD
1-minute ground pyrheliometer stations (Rockies, Mojave Desert, Northern Plains, Midwest,
Corn Belt, Deep South, Appalachian East) across all 4 seasons (Sunrise & Sunset, 2024 + 2025)
PLUS California coastal/alpine CA24 events (NWS RAOB inversion-clearance ground truth).

Uses 100% rate-limit-free NOAA AWS S3 (`noaa-hrrr-bdp-pds` + `noaa-goes18/19` + `gml.noaa.gov`
SURFRAD + NWS RAOB) in `--hrrr-direct` mode (`nowcast_1h`, `nowcast_3h`, `hindcast_24h`), while
automatically incorporating any cached 4-mode (`hindcast_72h`) events during OOS CV fitting.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from planner.weather import nwp_corridor
from planner.weather.benchmark_suite import (
    ALL_SURFRAD_STATION_CODES,
    DEFAULT_EVAL_MODES,
    _SEASONAL_DATES_2024,
    _SEASONAL_DATES_2025,
    _preregister_hrrr_cycle_boxes,
    _prune_cache_dir_to_budget,
    build_ca24_events,
    build_surfrad_events,
    evaluate_benchmark_event,
)
from planner.weather.calibration import (
    evaluate_calibration_out_of_sample,
    save_calibration_bundle,
)

V2_OUT_PATH = ROOT_DIR / "data" / "weather_benchmarks" / "calibration_model_v2.json"
BENCHMARK_CACHE_DIR = ROOT_DIR / "data" / "weather_cache" / "benchmark_suite_v1"
HRRR_CACHE_DIR = ROOT_DIR / "data" / "weather_cache" / "hrrr_s3"
HRRR_DIRECT_MODES: tuple[str, ...] = ("nowcast_1h", "nowcast_3h", "hindcast_24h")


def build_nationwide_v2_events() -> list[dict[str, Any]]:
    """
    Balanced nationwide independent ground-truth set:
      - All 7 NOAA SURFRAD stations x 4 seasons x Sunrise & Sunset in 2025 (56 Tier-1A events)
      - All 7 NOAA SURFRAD stations x Winter + Summer 2024 for Cross-Year CV (28 Tier-1A events)
      - 16 California coastal marine + Sierra alpine CA24 events (NWS RAOB inversion truth)
    Total = 100 unique independent events spanning all 7 US climate zones, 2024+2025, 4 seasons.
    """
    per_station: list[list[dict[str, Any]]] = []
    dates_2024_ws = {
        "winter": _SEASONAL_DATES_2024["winter"][:1],
        "summer": _SEASONAL_DATES_2024["summer"][:1],
    }
    for st in ALL_SURFRAD_STATION_CODES:
        lst = build_surfrad_events(
            stations=(st,),
            dates_per_season=1,
            seasonal_dates=_SEASONAL_DATES_2025,
        )
        lst.extend(
            build_surfrad_events(
                stations=(st,),
                dates_per_season=1,
                seasonal_dates=dates_2024_ws,
            )
        )
        per_station.append(lst)

    events: list[dict[str, Any]] = []
    max_len = max(len(lst) for lst in per_station)
    for i in range(max_len):
        for lst in per_station:
            if i < len(lst):
                events.append(lst[i])

    ca24 = build_ca24_events()
    coastal_ca = [e for e in ca24 if e.get("region") == "coastal"][:10]
    sierra_ca = [e for e in ca24 if e.get("region") == "sierra"][:6]
    events.extend(coastal_ca)
    events.extend(sierra_ca)

    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for ev in events:
        if ev["id"] not in seen:
            seen.add(ev["id"])
            uniq.append(ev)
    # Prioritize all 84 Tier-1A SURFRAD events first, grouped by (date, phase) so HRRR boxes share across all 7 stations!
    uniq.sort(
        key=lambda e: (
            0 if e.get("surfrad_station") else 1,
            str(e.get("date") or ""),
            str(e.get("phase") or ""),
            str(e.get("id") or ""),
        )
    )
    return uniq


def _has_any_cached_result(ev_id: str, cache_tag: str) -> bool:
    for modes in (DEFAULT_EVAL_MODES, HRRR_DIRECT_MODES):
        p = BENCHMARK_CACHE_DIR / f"{cache_tag}_{ev_id}_{'_'.join(modes)}.json"
        if p.exists():
            return True
    return False


def _bypass_open_meteo_for_hrrr_direct() -> None:
    """Marks Open-Meteo archive/previous-runs hosts in cooldown so NOAA HRRR S3 runs directly with zero 429 stalls."""
    far_future = time.monotonic() + 36000.0
    with nwp_corridor._COOLDOWN_LOCK:
        for host in (
            "archive-api.open-meteo.com",
            "previous-runs-api.open-meteo.com",
            "api.open-meteo.com",
        ):
            nwp_corridor._HOST_429_COOLDOWN_UNTIL[host] = far_future


def _eval_once_with_retry(ev: dict[str, Any], eval_modes: tuple[str, ...], cache_tag: str) -> dict[str, Any]:
    try:
        return evaluate_benchmark_event(ev, modes=eval_modes, refresh=False, cache_tag=cache_tag)
    except Exception:
        time.sleep(2.0)
        return evaluate_benchmark_event(ev, modes=eval_modes, refresh=False, cache_tag=cache_tag)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit PhotoPlanner calibration_model_v2.json")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cache-tag", default="v2_overhaul")
    parser.add_argument("--max-uncached", type=int, default=None)
    parser.add_argument("--hrrr-direct", action="store_true", default=True)
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--out", default=str(V2_OUT_PATH))
    args = parser.parse_args()

    t0 = time.monotonic()
    events = build_nationwide_v2_events()
    eval_modes = HRRR_DIRECT_MODES if args.hrrr_direct else DEFAULT_EVAL_MODES

    cached_events = [ev for ev in events if _has_any_cached_result(ev["id"], args.cache_tag)]
    uncached_events = [ev for ev in events if not _has_any_cached_result(ev["id"], args.cache_tag)]

    print(
        f"[CAL-V2] Target={len(events)} | Cached={len(cached_events)} | Remaining={len(uncached_events)} "
        f"(hrrr_direct={args.hrrr_direct})",
        flush=True,
    )

    if not args.fit_only and uncached_events:
        if args.hrrr_direct:
            _bypass_open_meteo_for_hrrr_direct()
        batch = uncached_events[: args.max_uncached] if args.max_uncached else uncached_events
        # Pre-register ALL uncached events' HRRR boxes so any downloaded cycle caches sibling stations too
        shared_cycles = _preregister_hrrr_cycle_boxes(uncached_events, eval_modes)
        print(
            f"[CAL-V2] Running NOAA HRRR+GOES S3 batch of {len(batch)} events "
            f"({shared_cycles} shared HRRR cycles) with {args.workers} workers...",
            flush=True,
        )
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {
                pool.submit(_eval_once_with_retry, ev, eval_modes, args.cache_tag): ev
                for ev in batch
            }
            for fut in concurrent.futures.as_completed(futs):
                ev = futs[fut]
                done += 1
                try:
                    res = fut.result()
                    t_pct = (res.get("surfrad_ref") or {}).get("golden_hour_rel_transmittance_pct")
                    p1h = (res.get("modes") or {}).get("nowcast_1h", {}).get("golden_exp_pct")
                    t_s = f"{t_pct:5.1f}%" if t_pct is not None else "  None"
                    p_s = f"{p1h:5.1f}%" if p1h is not None else "  None"
                    raob_ok = bool((res.get("raob_ref") or {}).get("available"))
                    print(
                        f"  [{done:3d}/{len(batch)}] {ev['id']:<40} truth={t_s} pred1h={p_s} raob={raob_ok}",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"  [{done:3d}/{len(batch)}] {ev['id']:<40} ERROR: {exc}", flush=True)

        _prune_cache_dir_to_budget(HRRR_CACHE_DIR, 4 * 1024 * 1024 * 1024, ("*.npz", "*.json"))

        still_left = [ev for ev in events if not _has_any_cached_result(ev["id"], args.cache_tag)]
        if args.max_uncached and still_left:
            print(
                f"[CAL-V2] Batch finished in {time.monotonic() - t0:.1f}s. "
                f"Cached={len(events) - len(still_left)}/{len(events)}, Remaining={len(still_left)}.",
                flush=True,
            )
            return

    # Load ALL cached v2_overhaul results (preferring 4-mode cache over 3-mode when both exist)
    by_id: dict[str, dict[str, Any]] = {}
    for p in sorted(BENCHMARK_CACHE_DIR.glob(f"{args.cache_tag}_*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            eid = str(d.get("id") or "")
            if not eid:
                continue
            prev = by_id.get(eid)
            if prev is None or len(d.get("modes") or {}) > len(prev.get("modes") or {}):
                by_id[eid] = d
        except Exception:
            continue

    results = [by_id[k] for k in sorted(by_id.keys())]
    print(f"\n[CAL-V2] Fitting strict OOS calibration on {len(results)} cached nationwide events...", flush=True)
    cal = evaluate_calibration_out_of_sample(
        results,
        eval_modes=DEFAULT_EVAL_MODES,
        target_coverage=0.80,
        exclude_flat_nsrdb_terrain_shadows=True,
    )
    cal["schema_version"] = "cal_v2_rust_overhaul_surfrad7"
    cal["transmittance_target"] = (
        "Tier 1A NOAA SURFRAD 1-min ground pyrheliometers across all 7 US climate zones "
        "(tbl, dra, fpk, sxf, bon, gwn, psu; 2024-2025, 4 seasons, sunrise+sunset) "
        "fitted on overhauled Rust two-stream corridor solver (NOAA HRRR+GOES S3)"
    )
    cal["elapsed_seconds"] = round(time.monotonic() - t0, 1)

    out_path = Path(args.out)
    save_calibration_bundle(cal, out_path)
    print(f"\n[CAL-V2] Saved -> {out_path} ({cal['elapsed_seconds']}s)", flush=True)

    for label, key in (
        ("Leave-Site-Out (7 US climates)", "transmittance_leave_site_out_cv"),
        ("Chronological (4 folds)       ", "transmittance_chronological_cv"),
        ("Cross-Year (2024 <-> 2025)    ", "transmittance_cross_year_cv"),
    ):
        tr = cal.get(key) or {}
        rm = tr.get("raw_uncalibrated") or {}
        cm = tr.get("out_of_sample_calibrated") or {}
        if rm and cm:
            print(
                f"  {label} N={tr.get('n_samples', 0):4d}: "
                f"MAE {rm['mae_pct']:.2f}->{cm['mae_pct']:.2f} pp | "
                f"RMSE {rm['rmse_pct']:.2f}->{cm['rmse_pct']:.2f} pp | "
                f"Bias {rm['bias_pct']:+.2f}->{cm['bias_pct']:+.2f} pp | "
                f"CRPS {rm['crps_pct']:.2f}->{cm['crps_pct']:.2f} pp | "
                f"PI80 {rm['pi80_coverage_pct']:.1f}%->{cm['pi80_coverage_pct']:.1f}% "
                f"(W={cm['pi80_mean_width_pct']:.1f} pp)",
                flush=True,
            )

    inv_cv = cal.get("inversion_leave_site_out_cv") or {}
    if inv_cv.get("n_samples", 0) > 0:
        print(f"  Inversion RAOB LSO CV         N={inv_cv['n_samples']:4d}: {inv_cv.get('out_of_sample_calibrated')}", flush=True)

    fm = cal.get("fitted_models") or {}
    print("\n[CAL-V2] Fitted transmittance parameters:", json.dumps(fm.get("transmittance"), indent=2), flush=True)
    print("[CAL-V2] Fitted inversion_clearance parameters:", json.dumps(fm.get("inversion_clearance"), indent=2), flush=True)


if __name__ == "__main__":
    main()
