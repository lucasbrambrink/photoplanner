#!/usr/bin/env python3
"""
Pre-bakes compact, commit-friendly per-trail 360° canopy horizon packs
(`data/park_packs/{park_id}_canopy.json`) for flagship parks.

Data Waterfall per slab:
  1. Tier 1 (where dense USGS 3DEP Airborne LiDAR EPT nodes cover the trail):
     Direct 2 m laser DSM - DTM canopy height + true laser canopy penetration density
     (e.g., 2023 CA_CaliforniaGaps_3_B23 for SF Coast, 2022 WY_GrandTetonNP_1_D22 for Grand Teton).
  2. Tier 2 (seamless ~2 m high-res coverage everywhere):
     Batched Meta/WRI 1 m Global CHMv1 BigTIFF latitude slabs via AWS Open Data HTTP Range reads.
  3. Bare-earth elevation from USGS 3DEP (`server.fetch_or_load_full_3dep_raster`) so steep
     canyon/bluff drop-offs keep downhill trees accurately below camera eye level.

Usage:
    python3 scripts/bake_park_canopy.py --parks yosemite sf_coast
    python3 scripts/bake_park_canopy.py --parks all --use-ept
"""

from __future__ import annotations

import argparse
import io
import json
import math
import struct
import sys
import time
import urllib.request
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import server as legacy_server
from planner.canopy import (
    FLAGSHIP_EPT_PROJECTS,
    M_PER_DEG_LAT,
    PARK_PACKS_DIR,
    USGS_EPT_BASE,
    _http_range_get,
    _load_meta_cog_header,
    classify_canopy_sightline,
    compute_canopy_horizon_ring,
    encode_ring_b64,
    latlon_to_mercator,
    latlon_to_quadkey,
    meters_per_deg_lon,
)
from planner.trail_packs import FLAGSHIP_PARKS, load_park_trails

try:
    import laspy  # optional offline Tier 1 EPT LiDAR decoder

    HAS_LASPY = True
except ImportError:
    HAS_LASPY = False


def sample_polyline_vertices(coords: list[list[float]], step_m: float = 115.0) -> list[tuple[int, float, float]]:
    """
    Samples a trail polyline `[lat, lon]` every `step_m` meters while always keeping
    start, end, and midpoint vertices. Returns `[(orig_idx, lat, lon), ...]`.
    """
    n = len(coords)
    if n == 0:
        return []
    if n == 1:
        return [(0, float(coords[0][0]), float(coords[0][1]))]

    out: list[tuple[int, float, float]] = [(0, float(coords[0][0]), float(coords[0][1]))]
    acc_m = 0.0
    prev_la, prev_lo = float(coords[0][0]), float(coords[0][1])
    for i in range(1, n - 1):
        la, lo = float(coords[i][0]), float(coords[i][1])
        d = math.hypot((la - prev_la) * M_PER_DEG_LAT, (lo - prev_lo) * meters_per_deg_lon(la))
        acc_m += d
        prev_la, prev_lo = la, lo
        if acc_m >= step_m:
            out.append((i, la, lo))
            acc_m = 0.0

    last_la, last_lo = float(coords[-1][0]), float(coords[-1][1])
    if out[-1][0] != n - 1:
        out.append((n - 1, last_la, last_lo))
    return out


def fetch_meta_slab(
    quadkey: str,
    min_mx: float,
    max_mx: float,
    min_my: float,
    max_my: float,
    *,
    step_px: int = 3,
    timeout: float = 18.0,
) -> dict[str, Any]:
    """Fetches a batched rectangular CHM slab from a Meta/WRI 1 m BigTIFF quadkey."""
    info = _load_meta_cog_header(quadkey, timeout=timeout)
    sx, sy = info["scale_x"], info["scale_y"]
    x0, y0 = info["origin_x"], info["origin_y"]
    w, h = info["width"], info["height"]

    c0 = max(0, int(math.floor((min_mx - x0) / sx)))
    c1 = min(w - 1, int(math.ceil((max_mx - x0) / sx)))
    r0 = max(0, int(math.floor((y0 - max_my) / sy)))
    r1 = min(h - 1, int(math.ceil((y0 - min_my) / sy)))
    if c1 <= c0 or r1 <= r0:
        raise ValueError(f"Empty slab for quadkey {quadkey}")

    nrows = r1 - r0 + 1
    endian = info["endian"]
    url = info["url"]

    cnt_bytes = _http_range_get(
        url,
        info["strip_cnt_loc"] + r0 * 8,
        info["strip_cnt_loc"] + (r1 + 1) * 8 - 1,
        timeout=timeout,
    )
    off_bytes = _http_range_get(
        url,
        info["strip_off_loc"] + r0 * 8,
        info["strip_off_loc"] + (r1 + 1) * 8 - 1,
        timeout=timeout,
    )
    cnts = struct.unpack(f"{endian}{nrows}Q", cnt_bytes)
    offs = struct.unpack(f"{endian}{nrows}Q", off_bytes)

    b_start = min(offs)
    b_end = max(o + c for o, c in zip(offs, cnts)) - 1
    blob = _http_range_get(url, b_start, b_end, timeout=max(timeout, 25.0))

    out_rows: list[np.ndarray] = []
    for i in range(0, nrows, step_px):
        o = offs[i] - b_start
        c = cnts[i]
        raw = zlib.decompress(blob[o : o + c]) if info["compression"] == 8 else blob[o : o + c]
        arr = np.frombuffer(raw, dtype=np.uint8)
        if info["predictor"] == 2:
            arr = np.cumsum(arr, dtype=np.uint8)
        out_rows.append(arr[c0 : c1 + 1 : step_px])

    chm = np.stack(out_rows, axis=0)
    chm = np.where(chm >= 240, 0, chm).astype(np.uint8)

    actual_min_mx = x0 + c0 * sx
    actual_max_mx = x0 + (c0 + (chm.shape[1] - 1) * step_px) * sx
    actual_max_my = y0 - r0 * sy
    actual_min_my = y0 - (r0 + (chm.shape[0] - 1) * step_px) * sy
    return {
        "chm": chm,
        "density": None,
        "min_mx": float(actual_min_mx),
        "max_mx": float(actual_max_mx),
        "min_my": float(actual_min_my),
        "max_my": float(actual_max_my),
        "step_m_merc": float(sx * step_px),
        "source": "meta_wri_chm_1m",
        "resolution_m": round(sx * step_px * 0.78, 2),
        "bytes_read": len(blob),
    }


def _overlay_ept_lidar_on_slab(
    slab: dict[str, Any],
    ept_projects: list[str],
    sample_pts_merc: list[tuple[float, float]],
    ept_meta_cache: dict[str, Any],
) -> int:
    """
    Optional Tier 1 upgrade: overlays direct USGS 3DEP Airborne LiDAR EPT DSM-DTM heights
    and laser return density onto `slab` wherever EPT LAZ nodes cover the trail samples.
    Returns count of EPT LAZ nodes fused.
    """
    if not HAS_LASPY or not ept_projects or not sample_pts_merc:
        return 0

    chm = slab["chm"]
    h, w = chm.shape
    min_mx, max_mx = slab["min_mx"], slab["max_mx"]
    min_my, max_my = slab["min_my"], slab["max_my"]
    if max_mx <= min_mx or max_my <= min_my:
        return 0

    density_grid = slab.get("density")
    if density_grid is None:
        # Initialize fallback density from CHM binary presence (0 or 75%)
        density_grid = np.where(chm >= 3, 75, 0).astype(np.uint8)

    nodes_fused = 0
    for proj in ept_projects:
        if proj not in ept_meta_cache:
            base = f"{USGS_EPT_BASE}/{proj}"
            try:
                ept = json.loads(urllib.request.urlopen(f"{base}/ept.json", timeout=8).read())
                hier = json.loads(urllib.request.urlopen(f"{base}/ept-hierarchy/0-0-0-0.json", timeout=8).read())
                ept_meta_cache[proj] = {"base": base, "bounds": ept["bounds"], "hier": hier, "expanded": set()}
            except Exception:
                ept_meta_cache[proj] = None
        meta = ept_meta_cache.get(proj)
        if not meta:
            continue

        b = meta["bounds"]
        root_w = float(b[3] - b[0])
        hier = meta["hier"]
        base = meta["base"]

        # Choose an octree depth whose cube width is ~800–1600 m (fast, 1–3 LAZ files per slab)
        target_d = max(5, min(9, int(round(math.log2(max(1.0, root_w / 1200.0))))))
        cw = root_w / (1 << target_d)

        # Find unique (ix, iy) cells intersecting our slab's trail samples
        target_cells: set[tuple[int, int]] = set()
        for mx, my in sample_pts_merc:
            if b[0] <= mx <= b[3] and b[1] <= my <= b[4]:
                target_cells.add((int((mx - b[0]) / cw), int((my - b[1]) / cw)))

        if not target_cells:
            continue

        # Expand -1 sub-hierarchies down to target_d along paths covering our target cells
        laz_keys: list[str] = []
        for ix, iy in list(target_cells)[:18]:
            # Check ancestry from d=0..target_d
            for d in range(0, target_d + 1):
                shift = target_d - d
                px, py = ix >> shift, iy >> shift
                prefix = f"{d}-{px}-{py}-"
                for k, v in list(hier.items()):
                    if k.startswith(prefix) and v == -1 and k not in meta["expanded"]:
                        meta["expanded"].add(k)
                        try:
                            sub = json.loads(urllib.request.urlopen(f"{base}/ept-hierarchy/{k}.json", timeout=8).read())
                            hier.update(sub)
                        except Exception:
                            pass
            prefix_leaf = f"{target_d}-{ix}-{iy}-"
            matches = [(k, v) for k, v in hier.items() if k.startswith(prefix_leaf) and v >= 200]
            if matches:
                best_k = max(matches, key=lambda kv: kv[1])[0]
                if best_k not in laz_keys:
                    laz_keys.append(best_k)

        for k in laz_keys[:12]:
            try:
                laz_bytes = urllib.request.urlopen(f"{base}/ept-data/{k}.laz", timeout=12).read()
                las = laspy.read(io.BytesIO(laz_bytes))
                lx = np.asarray(las.x, dtype=np.float64)
                ly = np.asarray(las.y, dtype=np.float64)
                lz = np.asarray(las.z, dtype=np.float32)
                lcls = np.asarray(las.classification, dtype=np.uint8)
            except Exception:
                continue

            in_slab = (lx >= min_mx) & (lx <= max_mx) & (ly >= min_my) & (ly <= max_my)
            if in_slab.sum() < 150:
                continue

            lx, ly, lz, lcls = lx[in_slab], ly[in_slab], lz[in_slab], lcls[in_slab]
            ci = np.clip(np.rint((lx - min_mx) / (max_mx - min_mx) * (w - 1)).astype(np.int32), 0, w - 1)
            ri = np.clip(np.rint((max_my - ly) / (max_my - min_my) * (h - 1)).astype(np.int32), 0, h - 1)

            # Compute coarse 12 m ground reference (class==2 ground returns) + fine pixel top (95th pct / max)
            # Group into ~12 m macro-cells to get robust ground elevation even under dense redwood crowns
            scale_g = max(1, int(round(12.0 / max(1.0, slab["step_m_merc"]))))
            gh, gw = (h + scale_g - 1) // scale_g, (w + scale_g - 1) // scale_g
            g_min = np.full((gh, gw), np.inf, dtype=np.float32)
            g_mask = lcls == 2
            if g_mask.sum() >= 20:
                np.minimum.at(g_min, (ri[g_mask] // scale_g, ci[g_mask] // scale_g), lz[g_mask])
            else:
                np.minimum.at(g_min, (ri // scale_g, ci // scale_g), lz)

            cell_g = g_min[ri // scale_g, ci // scale_g]
            valid_g = np.isfinite(cell_g)
            if valid_g.sum() < 100:
                continue

            rel_h = np.clip(lz[valid_g] - cell_g[valid_g], 0.0, 95.0)
            ri_v, ci_v = ri[valid_g], ci[valid_g]

            # Per-pixel max height & vegetation return fraction
            px_max = np.full((h, w), -1.0, dtype=np.float32)
            np.maximum.at(px_max, (ri_v, ci_v), rel_h)

            px_tot = np.zeros((h, w), dtype=np.int32)
            px_veg = np.zeros((h, w), dtype=np.int32)
            np.add.at(px_tot, (ri_v, ci_v), 1)
            np.add.at(px_veg, (ri_v, ci_v), (rel_h >= 2.5).astype(np.int32))

            hit = px_tot >= 2
            if hit.sum() > 50:
                chm[hit] = np.clip(np.rint(px_max[hit]), 0, 95).astype(np.uint8)
                density_grid[hit] = np.clip(
                    np.rint(100.0 * px_veg[hit] / np.maximum(1, px_tot[hit])), 0, 100
                ).astype(np.uint8)
                nodes_fused += 1

    if nodes_fused > 0:
        slab["density"] = density_grid
        slab["source"] = "usgs_3dep_lidar_2m"
    return nodes_fused


def bake_park(park_id: str, *, step_m: float = 115.0, use_ept: bool = True) -> dict[str, Any]:
    t_start = time.time()
    pmeta = FLAGSHIP_PARKS[park_id]
    trails = load_park_trails(park_id)
    if not trails:
        raise RuntimeError(f"No trails found for park '{park_id}'")

    print(f"\n=== Baking canopy pack for {park_id} ({len(trails)} trails) ===")

    # 1. Fetch 3DEP bare-earth DEM covering the park's core & wider trails
    c_lat, c_lon = float(pmeta["center_lat"]), float(pmeta["center_lon"])
    dem_raster = legacy_server.fetch_or_load_full_3dep_raster(c_lat, c_lon, 46000.0)
    min_dem_lat = dem_raster[3] - dem_raster[1] * dem_raster[5]
    print(f"  DEM loaded: {dem_raster[0]}x{dem_raster[1]} covering lat [{min_dem_lat:.3f}..{dem_raster[3]:.3f}]")

    # 2. Sample all trails and bucket samples by (quadkey, lat_slab_index)
    # Each slab is ~0.025° (~2.8 km) tall so Meta CHM HTTP range reads stay compact & fast
    slab_deg = 0.028
    trail_sample_plan: list[tuple[dict[str, Any], list[tuple[int, float, float]]]] = []
    slab_buckets: dict[tuple[str, int], list[tuple[int, int, float, float, float, float]]] = defaultdict(list)

    total_samples = 0
    for t_idx, trail in enumerate(trails):
        samples = sample_polyline_vertices(trail.get("coords") or [], step_m=step_m)
        trail_sample_plan.append((trail, samples))
        for s_idx, (orig_i, la, lo) in enumerate(samples):
            qk = latlon_to_quadkey(la, lo, zoom=9)
            b_lat = int(math.floor(la / slab_deg))
            mx, my = latlon_to_mercator(la, lo)
            slab_buckets[(qk, b_lat)].append((t_idx, s_idx, la, lo, mx, my))
            total_samples += 1

    print(f"  Sampled {total_samples} trail vertices across {len(slab_buckets)} latitude slabs")

    # 3. Process each slab: fetch Meta CHM slab + optional Tier 1 3DEP EPT LiDAR overlay
    results: dict[tuple[int, int], dict[str, Any]] = {}
    ept_projects = FLAGSHIP_EPT_PROJECTS.get(park_id, []) if use_ept else []
    ept_meta_cache: dict[str, Any] = {}
    total_bytes = 0
    total_ept_nodes = 0
    tier1_samples = 0

    for slab_i, ((qk, b_lat), items) in enumerate(sorted(slab_buckets.items()), start=1):
        mxs = [it[4] for it in items]
        mys = [it[5] for it in items]
        # Pad 260 m ground (~340 m Mercator) around all trail points in this slab
        pad_merc = 350.0
        try:
            slab = fetch_meta_slab(
                qk,
                min(mxs) - pad_merc,
                max(mxs) + pad_merc,
                min(mys) - pad_merc,
                max(mys) + pad_merc,
                step_px=3,
            )
            total_bytes += slab.get("bytes_read", 0)
        except Exception as e:
            print(f"  [warn] slab {slab_i}/{len(slab_buckets)} qk={qk} failed: {e}")
            continue

        ept_nodes = 0
        if ept_projects:
            ept_nodes = _overlay_ept_lidar_on_slab(
                slab, ept_projects, [(it[4], it[5]) for it in items], ept_meta_cache
            )
            total_ept_nodes += ept_nodes

        for t_idx, s_idx, la, lo, mx, my in items:
            ring = compute_canopy_horizon_ring(
                la,
                lo,
                slab,
                dem_raster,
                num_bins=36,
                eye_height_m=1.8,
                scout_buffer_m=12.0,
            )
            src_tag = slab["source"]
            if src_tag == "usgs_3dep_lidar_2m":
                tier1_samples += 1
            results[(t_idx, s_idx)] = {
                "lat": round(la, 5),
                "lon": round(lo, 5),
                "oh": round(ring["overhead_canopy_m"], 1),
                "dn": int(round(ring["density_pct"])),
                "rc": encode_ring_b64(ring["ring_center_deg"]),
                "rb": encode_ring_b64(ring["ring_best_12m_deg"]),
                "src": src_tag,
            }

        if slab_i % 6 == 0 or slab_i == len(slab_buckets):
            print(
                f"  slab {slab_i}/{len(slab_buckets)} | {len(results)}/{total_samples} pts | "
                f"{total_bytes / (1024*1024):.1f} MB streamed | {total_ept_nodes} 3DEP LAZ nodes fused"
            )

    # 4. Assemble compact JSON pack
    pack_trails: list[dict[str, Any]] = []
    for t_idx, (trail, samples) in enumerate(trail_sample_plan):
        out_samples = []
        for s_idx, (orig_i, la, lo) in enumerate(samples):
            rec = results.get((t_idx, s_idx))
            if rec is None:
                continue
            out_samples.append({"i": orig_i, **rec})
        if out_samples:
            pack_trails.append({"id": str(trail["id"]), "name": str(trail["name"]), "samples": out_samples})

    primary_source = (
        "usgs_3dep_lidar_2m+meta_wri_chm_1m"
        if tier1_samples > 0
        else "meta_wri_chm_1m"
    )
    payload = {
        "park_id": park_id,
        "version": 1,
        "num_bins": 36,
        "az_step_deg": 10.0,
        "ring_enc_min_deg": -25.0,
        "ring_enc_step_deg": 0.5,
        "scout_buffer_m": 12.0,
        "source": primary_source,
        "tier1_lidar_samples": tier1_samples,
        "total_samples": len(results),
        "trails": pack_trails,
    }

    out_path = PARK_PACKS_DIR / f"{park_id}_canopy.json"
    out_text = json.dumps(payload, separators=(",", ":"))
    out_path.write_text(out_text, encoding="utf-8")
    elapsed = time.time() - t_start
    print(
        f"  Wrote {out_path.name}: {len(out_text) / 1024:.1f} KB "
        f"({len(pack_trails)} trails, {len(results)} samples, {elapsed:.1f}s)"
    )
    return payload


def run_ground_truth_validation(parks: list[str]) -> None:
    """Validates baked & live canopy classifications against iconic real-world open vs. forested spots."""
    from planner.canopy import evaluate_canopy_horizon

    checks = []
    if "yosemite" in parks:
        checks.extend(
            [
                ("Glacier Point -> Half Dome (Open Granite)", 37.7305, -119.5736, 37.7459, -119.5332, 2693.0, "yosemite"),
                ("Sentinel Dome -> Half Dome (Open Dome)", 37.7231, -119.5844, 37.7459, -119.5332, 2693.0, "yosemite"),
                ("Taft Point -> El Capitan (Open Rim)", 37.7128, -119.6046, 37.7341, -119.6377, 2307.0, "yosemite"),
                ("Mist Trail Lower Forest -> Half Dome", 37.7308, -119.5522, 37.7459, -119.5332, 2693.0, "yosemite"),
                ("Yosemite Valley Pines (Swinging Br) -> Half Dome", 37.7358, -119.5993, 37.7459, -119.5332, 2693.0, "yosemite"),
            ]
        )
    if "sf_coast" in parks:
        checks.extend(
            [
                ("Montara Mtn Ridge -> Pacific Sunset (Open)", 37.5608, -122.4675, 37.5608, -122.5675, 0.0, "sf_coast"),
                ("Pedro Point Coastal Bluff -> Ocean (Open)", 37.5944, -122.5175, 37.5944, -122.6175, 0.0, "sf_coast"),
                ("Pedro Point Eucalyptus Grove -> Ocean", 37.5905, -122.5125, 37.5905, -122.6125, 0.0, "sf_coast"),
                ("Purisima Creek Redwoods -> Coast (Forested)", 37.4365, -122.3450, 37.4365, -122.4450, 0.0, "sf_coast"),
            ]
        )

    if not checks:
        return
    print("\n=== Ground-Truth Canopy Sanity Check ===")
    dem_cache: dict[str, Any] = {}
    for label, la, lo, tla, tlo, tel, pid in checks:
        if pid not in dem_cache:
            pm = FLAGSHIP_PARKS[pid]
            dem_cache[pid] = legacy_server.fetch_or_load_full_3dep_raster(pm["center_lat"], pm["center_lon"], 36000.0)
        res = evaluate_canopy_horizon(
            la, lo, dem_cache[pid],
            target_lat=tla, target_lon=tlo, target_elev_m=tel,
            park_id=pid, num_bins=72,
        )
        print(
            f"  {label:50s} | {res['status'].upper():8s} | "
            f"oh={res['overhead_canopy_m']:4.1f}m | fg={res['foreground_max_canopy_m']:4.1f}m | "
            f"clr={res['canopy_clearance_deg']:+5.1f}° (12m:{res['best_12m_clearance_deg']:+5.1f}°) | {res['detail']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Bake compact 360° trail canopy packs for flagship parks.")
    parser.add_argument(
        "--parks",
        nargs="+",
        default=["yosemite", "sf_coast"],
        help="Park IDs to bake (or 'all' for all flagship parks)",
    )
    parser.add_argument("--step-m", type=float, default=115.0, help="Sample spacing along trails in meters")
    parser.add_argument("--no-ept", action="store_true", help="Skip Tier 1 USGS 3DEP EPT LiDAR overlay")
    parser.add_argument("--skip-validate", action="store_true", help="Skip ground-truth validation print")
    args = parser.parse_args()

    parks = list(FLAGSHIP_PARKS.keys()) if "all" in args.parks else args.parks
    for pid in parks:
        if pid not in FLAGSHIP_PARKS:
            raise SystemExit(f"Unknown park_id: {pid}. Available: {list(FLAGSHIP_PARKS.keys())}")
        bake_park(pid, step_m=args.step_m, use_ept=(not args.no_ept))

    if not args.skip_validate:
        run_ground_truth_validation(parks)


if __name__ == "__main__":
    main()
