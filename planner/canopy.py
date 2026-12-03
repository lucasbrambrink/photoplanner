"""
Canopy Height & Foliage-Occlusion Sightline Engine for PhotoPlanner.

Implements a 3-tier Canopy Provider Waterfall (mirroring our 3DEP -> SRTM elevation stack):
  1. Tier 1 (Flagship US parks, pre-baked): Compact 36-bin per-trail canopy horizon profiles
     derived from public-domain USGS 3DEP Airborne LiDAR EPT (DSM - DTM + canopy density)
     blended with Meta/WRI 1 m Global CHMv1 where EPT tiles have gaps.
  2. Tier 2 (Global / arbitrary US coords, custom pins, GPX uploads, Viewfinder 72-bin rings):
     On-demand Meta/WRI 1 m Global CHMv1 Cloud-Optimized BigTIFF streaming via AWS Open Data
     HTTP byte-range requests (CC-BY 4.0, pure Python + numpy + zlib, zero GDAL dependency).
  3. Tier 3 (Resilient public-domain CONUS fallback):
     USFS NLCD Tree Canopy Cover 30 m ArcGIS ImageServer (mapped to conservative heights).

Occlusion Geometry:
  - Evaluates a directional 0–200 m near-field canopy raycast (±4° azimuth fan) combining
    bare-earth 3DEP elevation + canopy height so steep downhill drop-offs stay accurately OPEN.
  - Evaluates a balanced ~12 m (40 ft) lateral scout buffer around each point to absorb OSM
    trail GPS drift (5–15 m) and detect small unmarked trailside clearings/outcrops.
  - Classifies sightlines into 3 honest states: "open", "partial", "occluded".
"""

from __future__ import annotations

import base64
import io
import json
import math
import struct
import threading
import urllib.request
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

M_PER_DEG_LAT = 111_132.92
EARTH_RADIUS_MERC = 6_378_137.0

ROOT_DIR = Path(__file__).resolve().parent.parent
PARK_PACKS_DIR = ROOT_DIR / "data" / "park_packs"
CANOPY_CACHE_DIR = ROOT_DIR / "data" / "canopy_cache"

META_CHM_V1_BASE = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm"
USFS_NLCD_TCC_EXPORT = (
    "https://imagery.geoplatform.gov/iipp/rest/services/Vegetation/"
    "USFS_EDW_NLCD_TCC_CONUS/ImageServer/exportImage"
)
USGS_EPT_BASE = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public"

# Curated USGS 3DEP Airborne LiDAR EPT projects covering flagship parks (100% US public domain)
FLAGSHIP_EPT_PROJECTS: dict[str, list[str]] = {
    "yosemite": ["CA_SierraNevada_11_B22"],
    "sf_coast": ["CA_CaliforniaGaps_3_B23", "USGS_LPC_CA_WestCoastElNinoUTM10_2016_LAS_2017"],
    "grand_teton": ["WY_GrandTetonNP_1_D22", "USGS_LPC_WY_GrandTetonElkRefuge_2014_LAS_2016"],
    "zion": ["USGS_LPC_UT_Southern_QL1_2018_LAS_2019", "USGS_LPC_UT_WashingtonCo_2016_LAS_2017"],
    "olympic": ["WA_ElwhaRiver_2014", "WA_ElwhaRiver_2012"],
}

# Quantization for compact pre-baked canopy horizon rings:
# Elevation angles in [-25.0°, +80.0°] encoded in 0.5° steps as uint8 [0..210], 255 = nodata
RING_ENC_MIN_DEG = -25.0
RING_ENC_STEP_DEG = 0.5
RING_ENC_NODATA = 255

# Thread-safe in-memory caches
_LOCK = threading.Lock()
_META_HEADER_CACHE: dict[str, dict[str, Any]] = {}
_META_PATCH_MEM_CACHE: dict[str, dict[str, Any]] = {}
_PARK_CANOPY_PACK_CACHE: dict[str, dict[str, Any] | None] = {}
_HORIZON_MEM_CACHE: dict[str, dict[str, Any]] = {}


def meters_per_deg_lon(lat: float) -> float:
    return 111_412.84 * max(0.15, math.cos(math.radians(lat)))


def latlon_to_mercator(lat: float, lon: float) -> tuple[float, float]:
    lat_c = max(-85.0, min(85.0, float(lat)))
    lat_r = math.radians(lat_c)
    mx = EARTH_RADIUS_MERC * math.radians(float(lon))
    my = EARTH_RADIUS_MERC * math.log(math.tan(math.pi / 4.0 + lat_r / 2.0))
    return mx, my


def mercator_to_latlon(mx: float, my: float) -> tuple[float, float]:
    lon = math.degrees(mx / EARTH_RADIUS_MERC)
    lat = math.degrees(2.0 * math.atan(math.exp(my / EARTH_RADIUS_MERC)) - math.pi / 2.0)
    return lat, lon


def latlon_to_quadkey(lat: float, lon: float, zoom: int = 9) -> str:
    lat_c = max(-85.0511, min(85.0511, float(lat)))
    lat_r = math.radians(lat_c)
    n = 1 << zoom
    tx = int(max(0, min(n - 1, math.floor((float(lon) + 180.0) / 360.0 * n))))
    ty = int(
        max(
            0,
            min(
                n - 1,
                math.floor((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n),
            ),
        )
    )
    digits: list[str] = []
    for i in range(zoom, 0, -1):
        d = 0
        mask = 1 << (i - 1)
        if tx & mask:
            d += 1
        if ty & mask:
            d += 2
        digits.append(str(d))
    return "".join(digits)


def encode_ring_b64(angles_deg: list[float] | np.ndarray) -> str:
    arr = np.asarray(angles_deg, dtype=np.float32)
    q = np.rint((arr - RING_ENC_MIN_DEG) / RING_ENC_STEP_DEG)
    q = np.clip(q, 0, 250).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode("ascii")


def decode_ring_b64(b64_str: str) -> np.ndarray:
    raw = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8)
    return RING_ENC_MIN_DEG + raw.astype(np.float32) * RING_ENC_STEP_DEG


def _http_range_get(url: str, start: int, end: int, timeout: float = 10.0) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={int(start)}-{int(end)}",
            "User-Agent": "PhotoPlanner/1.0 CanopyEngine",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _load_meta_cog_header(quadkey: str, timeout: float = 8.0) -> dict[str, Any]:
    with _LOCK:
        cached = _META_HEADER_CACHE.get(quadkey)
        if cached is not None:
            return cached

    url = f"{META_CHM_V1_BASE}/{quadkey}.tif"
    hdr = _http_range_get(url, 0, 1023, timeout=timeout)
    if len(hdr) < 16 or hdr[:2] not in (b"II", b"MM"):
        raise ValueError(f"Invalid Meta CHM TIFF header for quadkey {quadkey}")

    endian = "<" if hdr[:2] == b"II" else ">"
    magic = struct.unpack(endian + "H", hdr[2:4])[0]
    if magic != 43:
        raise ValueError(f"Expected BigTIFF (43), got {magic} for quadkey {quadkey}")

    _, _, ifd_off = struct.unpack(endian + "HHQ", hdr[4:16])
    n_tags = struct.unpack(endian + "Q", hdr[ifd_off : ifd_off + 8])[0]
    tags: dict[int, tuple[int, int, int]] = {}
    for i in range(n_tags):
        off = ifd_off + 8 + i * 20
        tag, typ, cnt, val = struct.unpack(endian + "HHQQ", hdr[off : off + 20])
        tags[tag] = (typ, cnt, val)

    width = int(tags[256][2])
    height = int(tags[257][2])
    compression = int(tags.get(259, (0, 0, 1))[2])
    predictor = int(tags.get(317, (0, 0, 1))[2])
    strip_off_loc = int(tags[273][2])
    strip_cnt_loc = int(tags[279][2])
    scale_loc = int(tags[33550][2])
    tie_loc = int(tags[33922][2])

    lo = min(scale_loc, tie_loc)
    hi = max(scale_loc + 24, tie_loc + 48) - 1
    meta_bytes = _http_range_get(url, lo, hi, timeout=timeout)
    sx, sy, _ = struct.unpack(endian + "3d", meta_bytes[scale_loc - lo : scale_loc - lo + 24])
    tie = struct.unpack(endian + "6d", meta_bytes[tie_loc - lo : tie_loc - lo + 48])

    info = {
        "quadkey": quadkey,
        "url": url,
        "endian": endian,
        "width": width,
        "height": height,
        "compression": compression,
        "predictor": predictor,
        "strip_off_loc": strip_off_loc,
        "strip_cnt_loc": strip_cnt_loc,
        "scale_x": float(sx),
        "scale_y": float(sy),
        "origin_x": float(tie[3]),
        "origin_y": float(tie[4]),
    }
    with _LOCK:
        _META_HEADER_CACHE[quadkey] = info
    return info


def fetch_meta_chm_patch(
    lat: float,
    lon: float,
    half_m: float = 240.0,
    step_px: int = 2,
    timeout: float = 12.0,
    use_disk_cache: bool = True,
) -> dict[str, Any]:
    """
    Fetches a local ~2 m canopy height patch (uint8 meters, EPSG:3857) centered on (lat, lon)
    from Meta/WRI 1 m Global CHMv1 AWS Open Data using HTTP byte-range reads.
    Caches compact compressed patches on disk under `data/canopy_cache/`.
    """
    # Snap cache key to ~120 m grid so nearby trail samples share the same cached patch
    snap_lat = round(float(lat) / 0.0012) * 0.0012
    snap_lon = round(float(lon) / 0.0014) * 0.0014
    cache_key = f"meta_v1_{snap_lat:.4f}_{snap_lon:.4f}_{int(half_m)}_{step_px}"

    with _LOCK:
        mem_hit = _META_PATCH_MEM_CACHE.get(cache_key)
        if mem_hit is not None:
            return mem_hit

    disk_path = CANOPY_CACHE_DIR / f"{cache_key}.npz"
    if use_disk_cache and disk_path.exists() and disk_path.stat().st_size > 128:
        try:
            with np.load(disk_path) as zf:
                patch = {
                    "chm": zf["chm"],
                    "min_mx": float(zf["meta"][0]),
                    "max_mx": float(zf["meta"][1]),
                    "min_my": float(zf["meta"][2]),
                    "max_my": float(zf["meta"][3]),
                    "step_m_merc": float(zf["meta"][4]),
                    "source": "meta_wri_chm_1m",
                    "resolution_m": round(float(zf["meta"][5]), 2),
                }
            with _LOCK:
                if len(_META_PATCH_MEM_CACHE) > 256:
                    _META_PATCH_MEM_CACHE.clear()
                _META_PATCH_MEM_CACHE[cache_key] = patch
            return patch
        except Exception:
            pass

    qk = latlon_to_quadkey(snap_lat, snap_lon, zoom=9)
    info = _load_meta_cog_header(qk, timeout=timeout)
    mx, my = latlon_to_mercator(snap_lat, snap_lon)
    cos_lat = max(0.2, math.cos(math.radians(snap_lat)))
    # Pad extra 140 m so snapped cache covers exact (lat, lon) + full half_m raycast
    merc_half = (half_m + 140.0) / cos_lat

    sx, sy = info["scale_x"], info["scale_y"]
    x0, y0 = info["origin_x"], info["origin_y"]
    w, h = info["width"], info["height"]

    c0 = max(0, int(math.floor((mx - merc_half - x0) / sx)))
    c1 = min(w - 1, int(math.ceil((mx + merc_half - x0) / sx)))
    r0 = max(0, int(math.floor((y0 - (my + merc_half)) / sy)))
    r1 = min(h - 1, int(math.ceil((y0 - (my - merc_half)) / sy)))
    if c1 <= c0 or r1 <= r0:
        raise ValueError(f"Requested patch outside Meta CHM quadkey {qk} extent")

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
    blob = _http_range_get(url, b_start, b_end, timeout=timeout)

    out_rows: list[np.ndarray] = []
    row_indices = range(0, nrows, step_px)
    for i in row_indices:
        o = offs[i] - b_start
        c = cnts[i]
        raw = zlib.decompress(blob[o : o + c]) if info["compression"] == 8 else blob[o : o + c]
        arr = np.frombuffer(raw, dtype=np.uint8)
        if info["predictor"] == 2:
            arr = np.cumsum(arr, dtype=np.uint8)
        out_rows.append(arr[c0 : c1 + 1 : step_px])

    chm = np.stack(out_rows, axis=0)
    # Clamp impossible uint8 nodata (255) to 0
    chm = np.where(chm >= 240, 0, chm).astype(np.uint8)

    actual_min_mx = x0 + c0 * sx
    actual_max_mx = x0 + (c0 + (chm.shape[1] - 1) * step_px) * sx
    actual_max_my = y0 - r0 * sy
    actual_min_my = y0 - (r0 + (chm.shape[0] - 1) * step_px) * sy
    res_ground_m = sx * step_px * cos_lat

    patch = {
        "chm": chm,
        "min_mx": float(actual_min_mx),
        "max_mx": float(actual_max_mx),
        "min_my": float(actual_min_my),
        "max_my": float(actual_max_my),
        "step_m_merc": float(sx * step_px),
        "source": "meta_wri_chm_1m",
        "resolution_m": round(res_ground_m, 2),
    }

    if use_disk_cache:
        try:
            CANOPY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                disk_path,
                chm=chm,
                meta=np.array(
                    [
                        patch["min_mx"],
                        patch["max_mx"],
                        patch["min_my"],
                        patch["max_my"],
                        patch["step_m_merc"],
                        patch["resolution_m"],
                    ],
                    dtype=np.float64,
                ),
            )
        except Exception:
            pass

    with _LOCK:
        if len(_META_PATCH_MEM_CACHE) > 256:
            _META_PATCH_MEM_CACHE.clear()
        _META_PATCH_MEM_CACHE[cache_key] = patch
    return patch


def fetch_usfs_nlcd_tcc_patch(
    lat: float,
    lon: float,
    half_m: float = 240.0,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """
    Tier 3 resilient public-domain CONUS fallback:
    Fetches USFS NLCD 30 m Percent Tree Canopy Cover and maps it to a conservative
    effective canopy height grid (meters) so foliage occlusion still degrades gracefully
    if AWS S3 Meta COGs are unreachable or return nodata.
    """
    m_lon = meters_per_deg_lon(lat)
    dlat = (half_m + 60.0) / M_PER_DEG_LAT
    dlon = (half_m + 60.0) / m_lon
    min_lat, max_lat = lat - dlat, lat + dlat
    min_lon, max_lon = lon - dlon, lon + dlon

    url = (
        f"{USFS_NLCD_TCC_EXPORT}"
        f"?bbox={min_lon:.6f},{min_lat:.6f},{max_lon:.6f},{max_lat:.6f}"
        "&bboxSR=4326&imageSR=4326&size=32,32&format=tiff&f=image"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "PhotoPlanner/1.0 CanopyEngine"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    arr = np.array(Image.open(io.BytesIO(raw)), dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    tcc = np.where((arr >= 0) & (arr <= 100), arr, 0.0)

    # Conservative US forest height mapping from 30 m TCC %:
    # <12% -> 0m (bare/scrub), 12..85% -> 4..26m proportional
    est_h = np.where(tcc < 12.0, 0.0, np.clip((tcc - 8.0) * 0.34, 3.0, 28.0))
    chm = np.rint(est_h).astype(np.uint8)
    min_mx, min_my = latlon_to_mercator(min_lat, min_lon)
    max_mx, max_my = latlon_to_mercator(max_lat, max_lon)
    return {
        "chm": chm,
        "density": np.clip(tcc, 0, 100).astype(np.uint8),
        "min_mx": float(min_mx),
        "max_mx": float(max_mx),
        "min_my": float(min_my),
        "max_my": float(max_my),
        "step_m_merc": float((max_mx - min_mx) / max(1, chm.shape[1] - 1)),
        "source": "usfs_nlcd_tcc_30m",
        "resolution_m": 30.0,
    }


def sample_patch_mercator(
    patch: dict[str, Any],
    mx: np.ndarray | float,
    my: np.ndarray | float,
    key: str = "chm",
) -> np.ndarray:
    """Fast vectorized nearest/bilinear lookup on a Mercator CHM or density grid."""
    grid = patch.get(key)
    if grid is None:
        return np.zeros_like(np.asarray(mx, dtype=np.float32), dtype=np.float32)
    h, w = grid.shape
    mx_a = np.asarray(mx, dtype=np.float64)
    my_a = np.asarray(my, dtype=np.float64)
    u = (mx_a - patch["min_mx"]) / max(1e-6, patch["max_mx"] - patch["min_mx"]) * (w - 1)
    v = (patch["max_my"] - my_a) / max(1e-6, patch["max_my"] - patch["min_my"]) * (h - 1)
    in_bounds = (u >= -0.5) & (u <= w - 0.5) & (v >= -0.5) & (v <= h - 0.5)
    ci = np.clip(np.rint(u).astype(np.int32), 0, w - 1)
    ri = np.clip(np.rint(v).astype(np.int32), 0, h - 1)
    vals = grid[ri, ci].astype(np.float32)
    return np.where(in_bounds, vals, 0.0)


def _sample_dem_vec(
    raster: tuple[int, int, float, float, float, float, Any] | None,
    lats: np.ndarray,
    lons: np.ndarray,
    fallback_z: float = 0.0,
) -> np.ndarray:
    """
    Vectorized bilinear sampler for `server.py` 3DEP raster tuples:
    `(w, h, lon_nw, lat_nw, dx_deg, dy_deg, grid)` where `grid` is a flat 1D float32 array or 2D array.
    """
    if raster is None:
        return np.full_like(lats, fallback_z, dtype=np.float32)
    w, h, lon_nw, lat_nw, dx_deg, dy_deg, grid = raster
    if w <= 1 or h <= 1 or dx_deg <= 0.0 or dy_deg <= 0.0:
        return np.full_like(lats, fallback_z, dtype=np.float32)
    if isinstance(grid, np.ndarray):
        elev = grid if grid.ndim == 2 else grid.reshape((h, w))
    else:
        elev = np.frombuffer(grid, dtype=np.float32).reshape((h, w))
    u = np.clip((lons - lon_nw) / dx_deg, 0.0, float(w - 1))
    v = np.clip((lat_nw - lats) / dy_deg, 0.0, float(h - 1))
    x0 = np.floor(u).astype(np.int32)
    y0 = np.floor(v).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = u - x0
    fy = v - y0
    z00 = elev[y0, x0]
    z10 = elev[y0, x1]
    z01 = elev[y1, x0]
    z11 = elev[y1, x1]
    z = (z00 * (1.0 - fx) + z10 * fx) * (1.0 - fy) + (z01 * (1.0 - fx) + z11 * fx) * fy
    return np.where(np.isfinite(z) & (z > -450.0) & (z < 9000.0), z, fallback_z).astype(np.float32)


def compute_canopy_horizon_ring(
    lat: float,
    lon: float,
    patch: dict[str, Any],
    dem_raster: tuple[int, int, float, float, float, float, Any] | None = None,
    *,
    num_bins: int = 72,
    eye_height_m: float = 1.8,
    scout_buffer_m: float = 12.0,
    min_tree_height_m: float = 2.5,
) -> dict[str, Any]:
    """
    Computes a full 360° directional near-field (4–200 m) canopy horizon ring at (lat, lon):
      - `ring_center_deg[num_bins]`: effective canopy horizon elevation angle at exact point
        (median across a ±4° azimuth fan so single stray pixels don't false-block).
      - `ring_best_12m_deg[num_bins]`: minimum (most open) canopy horizon elevation angle
        across centerline + 8 lateral scout offsets within `scout_buffer_m` (default 12 m / 40 ft).
      - `fg_max_canopy_m[num_bins]`: peak foreground tree height (m) along each azimuth.
      - `overhead_canopy_m`: local canopy height within 6 m of the tripod.
      - `density_pct`: fraction of pixels within 15 m having canopy >= `min_tree_height_m`.
    """
    cos_lat = max(0.2, math.cos(math.radians(lat)))
    m_lon = meters_per_deg_lon(lat)
    mx0, my0 = latlon_to_mercator(lat, lon)
    merc_per_m = 1.0 / cos_lat

    # Candidate vantage positions: index 0 = exact centerline; 1..8 = 6m & 12m scout ring
    offsets_en: list[tuple[float, float]] = [(0.0, 0.0)]
    if scout_buffer_m > 0.5:
        r_inner = scout_buffer_m * 0.5
        for k in range(4):
            ang = math.radians(k * 90.0)
            offsets_en.append((r_inner * math.sin(ang), r_inner * math.cos(ang)))
        for k in range(4):
            ang = math.radians(k * 90.0 + 45.0)
            offsets_en.append((scout_buffer_m * math.sin(ang), scout_buffer_m * math.cos(ang)))

    # Distances from 4 m out to 195 m (dense in near-field where tree angular height changes fastest)
    dists = np.array([4.0, 7.0, 11.0, 16.0, 22.0, 30.0, 40.0, 54.0, 72.0, 96.0, 126.0, 160.0, 195.0], dtype=np.float32)
    az_step = 360.0 / float(num_bins)
    az_centers = np.arange(num_bins, dtype=np.float32) * az_step
    # ±4° fan (3 sub-rays per azimuth bin)
    fan_offsets = np.array([-4.0, 0.0, 4.0], dtype=np.float32)
    az_all_rad = np.radians((az_centers[:, None] + fan_offsets[None, :]) % 360.0)  # (B, 3)
    sin_az = np.sin(az_all_rad)[:, :, None]  # (B, 3, 1)
    cos_az = np.cos(az_all_rad)[:, :, None]  # (B, 3, 1)

    d_e_grid = sin_az * dists[None, None, :]  # (B, 3, D)
    d_n_grid = cos_az * dists[None, None, :]  # (B, 3, D)

    # Overhead canopy & density around center (within 14 m)
    oh_e = np.array([0.0, 4.0, -4.0, 0.0, 0.0, 8.0, -8.0, 8.0, -8.0, 13.0, -13.0, 0.0, 0.0], dtype=np.float32)
    oh_n = np.array([0.0, 0.0, 0.0, 4.0, -4.0, 8.0, 8.0, -8.0, -8.0, 0.0, 0.0, 13.0, -13.0], dtype=np.float32)
    oh_chm = sample_patch_mercator(patch, mx0 + oh_e * merc_per_m, my0 + oh_n * merc_per_m, "chm")
    overhead_canopy_m = float(np.percentile(oh_chm[:5], 75))
    if "density" in patch and patch["density"] is not None:
        oh_dens = sample_patch_mercator(patch, mx0 + oh_e * merc_per_m, my0 + oh_n * merc_per_m, "density")
        density_pct = float(np.clip(np.mean(oh_dens), 0.0, 100.0))
    else:
        density_pct = float(np.mean(oh_chm >= min_tree_height_m) * 100.0)

    ring_center = np.full(num_bins, -20.0, dtype=np.float32)
    ring_best = np.full(num_bins, 85.0, dtype=np.float32)
    fg_max_m = np.zeros(num_bins, dtype=np.float32)

    # Base ground elevation at center
    z0_center = float(_sample_dem_vec(dem_raster, np.array([lat]), np.array([lon]), 0.0)[0])

    for idx_off, (oe, on) in enumerate(offsets_en):
        lat_o = lat + on / M_PER_DEG_LAT
        lon_o = lon + oe / m_lon
        mx_o = mx0 + oe * merc_per_m
        my_o = my0 + on * merc_per_m

        z_cam = float(_sample_dem_vec(dem_raster, np.array([lat_o]), np.array([lon_o]), z0_center)[0]) + eye_height_m

        # Sample CHM along all (B, 3, D) rays at once
        sample_mx = mx_o + d_e_grid * merc_per_m
        sample_my = my_o + d_n_grid * merc_per_m
        chm_vals = sample_patch_mercator(patch, sample_mx, sample_my, "chm")  # (B, 3, D)
        has_tree = chm_vals >= min_tree_height_m

        # Sample bare-earth DEM along rays (accounts for steep canyon/bluff drop-off!)
        if dem_raster is not None:
            sample_lat = lat_o + d_n_grid / M_PER_DEG_LAT
            sample_lon = lon_o + d_e_grid / m_lon
            z_gnd = _sample_dem_vec(dem_raster, sample_lat, sample_lon, z_cam - eye_height_m)
        else:
            z_gnd = np.full_like(chm_vals, z_cam - eye_height_m)

        # Effective foliage-top elevation angle where trees exist; -25° where bare ground
        dz_tree = (z_gnd + chm_vals) - z_cam
        el_tree = np.where(has_tree, np.degrees(np.arctan2(dz_tree, dists[None, None, :])), -25.0)

        # Peak occlusion along distance for each sub-ray: (B, 3)
        ray_max_el = np.max(el_tree, axis=2)
        # Median of ±4° fan prevents a single noisy pixel from walling off a clear sector
        bin_el = np.median(ray_max_el, axis=1)

        if idx_off == 0:
            ring_center = bin_el.astype(np.float32)
            # Peak foreground tree height within 126 m along center fan
            fg_max_m = np.max(chm_vals[:, :, :11], axis=(1, 2)).astype(np.float32)

        ring_best = np.minimum(ring_best, bin_el.astype(np.float32))

    # Clamp to clean display range
    ring_center = np.clip(ring_center, -25.0, 80.0)
    ring_best = np.clip(ring_best, -25.0, 80.0)

    return {
        "num_bins": num_bins,
        "az_step_deg": az_step,
        "ring_center_deg": [round(float(x), 1) for x in ring_center],
        "ring_best_12m_deg": [round(float(x), 1) for x in ring_best],
        "fg_max_canopy_m": [round(float(x), 1) for x in fg_max_m],
        "overhead_canopy_m": round(overhead_canopy_m, 1),
        "density_pct": round(density_pct, 1),
        "source": patch.get("source", "meta_wri_chm_1m"),
        "resolution_m": patch.get("resolution_m", 2.0),
    }


def _interp_ring_angle(ring: list[float] | np.ndarray, az_deg: float) -> float:
    n = len(ring)
    if n == 0:
        return -25.0
    pos = ((float(az_deg) % 360.0) / 360.0) * n
    i0 = int(math.floor(pos)) % n
    i1 = (i0 + 1) % n
    f = pos - math.floor(pos)
    return float(ring[i0]) * (1.0 - f) + float(ring[i1]) * f


def classify_canopy_sightline(
    ring_center_deg: list[float] | np.ndarray,
    ring_best_12m_deg: list[float] | np.ndarray,
    overhead_canopy_m: float,
    target_az_deg: float,
    target_el_deg: float,
    *,
    density_pct: float = 60.0,
    fg_max_canopy_m: list[float] | np.ndarray | None = None,
    subject_name: str | None = None,
) -> dict[str, Any]:
    """
    Classifies a sightline toward `(target_az_deg, target_el_deg)` into 3 honest states:
      - `"open"`: foreground foliage clears the sightline cleanly.
      - `"partial"`: centerline grazed or screened, OR a clear/near-clear window exists
        within the balanced 12 m (40 ft) trailside buffer, OR sparse open-trunk canopy.
      - `"occluded"`: continuous canopy wall rises well above the subject across both the
        centerline and the 12 m lateral buffer.
    """
    el_c = _interp_ring_angle(ring_center_deg, target_az_deg)
    el_b = _interp_ring_angle(ring_best_12m_deg, target_az_deg)
    fg_h = _interp_ring_angle(fg_max_canopy_m, target_az_deg) if fg_max_canopy_m is not None else overhead_canopy_m
    fg_h = max(float(fg_h), float(overhead_canopy_m))

    clearance_c = float(target_el_deg) - el_c
    clearance_b = float(target_el_deg) - el_b
    subj_txt = f" toward {subject_name}" if subject_name else ""

    # Determine status
    if el_c <= -15.0 or (clearance_c >= 0.8 and (overhead_canopy_m < 8.0 or clearance_c >= 4.0)):
        status = "open"
        label = "Open Sightline"
        if overhead_canopy_m < 3.0 and fg_h < 4.0:
            detail = f"Bare terrain / open meadow{subj_txt}"
        else:
            detail = f"Sightline clears foreground canopy (+{max(0.0, clearance_c):.0f}° clearance){subj_txt}"
    elif (
        clearance_b >= -2.5
        or clearance_c >= -4.5
        or (density_pct < 38.0 and clearance_c >= -12.0)
    ):
        status = "partial"
        label = "Partial Tree Window"
        if clearance_b >= 0.0 and clearance_c < 0.0:
            detail = f"Likely gap within ±40 ft along trail (~{int(round(fg_h))} m nearby trees)"
        elif density_pct < 38.0:
            detail = f"Sparse forest ({int(round(density_pct))}% cover) — scout for trunk-level gap"
        else:
            detail = f"Trees border sightline (~{int(round(fg_h))} m canopy) — scout ±40 ft"
    else:
        status = "occluded"
        label = "Likely Tree-Blocked"
        above_deg = max(1.0, -clearance_c)
        detail = f"~{int(round(max(fg_h, 6.0)))} m foreground canopy rises {above_deg:.0f}° above sightline{subj_txt}"

    return {
        "status": status,
        "label": label,
        "detail": detail,
        "overhead_canopy_m": round(float(overhead_canopy_m), 1),
        "foreground_max_canopy_m": round(float(fg_h), 1),
        "density_pct": round(float(density_pct), 1),
        "canopy_elev_center_deg": round(float(el_c), 1),
        "canopy_elev_best_12m_deg": round(float(el_b), 1),
        "canopy_clearance_deg": round(float(clearance_c), 1),
        "best_12m_clearance_deg": round(float(clearance_b), 1),
        "target_az_deg": round(float(target_az_deg) % 360.0, 1),
        "target_el_deg": round(float(target_el_deg), 1),
    }


def load_park_canopy_pack(park_id: str | None) -> dict[str, Any] | None:
    """Loads pre-baked Tier 1 per-trail canopy horizon profiles for a flagship park (cached in RAM)."""
    if not park_id:
        return None
    pid = str(park_id).strip().lower()
    with _LOCK:
        if pid in _PARK_CANOPY_PACK_CACHE:
            return _PARK_CANOPY_PACK_CACHE[pid]

    path = PARK_PACKS_DIR / f"{pid}_canopy.json"
    if not path.exists():
        with _LOCK:
            _PARK_CANOPY_PACK_CACHE[pid] = None
        return None

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        # Build fast trail_id -> decoded entry lookup alongside raw compact records
        by_id: dict[str, dict[str, Any]] = {}
        for rec in raw.get("trails", []):
            tid = str(rec.get("id") or "")
            if tid:
                by_id[tid] = rec
        raw["_by_id"] = by_id
        with _LOCK:
            _PARK_CANOPY_PACK_CACHE[pid] = raw
        return raw
    except Exception:
        with _LOCK:
            _PARK_CANOPY_PACK_CACHE[pid] = None
        return None


def lookup_trail_vertex_canopy_from_pack(
    pack: dict[str, Any] | None,
    trail_id: str,
    lat: float,
    lon: float,
) -> dict[str, Any] | None:
    """Finds the nearest pre-baked canopy horizon sample along a trail in a park canopy pack."""
    if not pack:
        return None
    rec = pack.get("_by_id", {}).get(str(trail_id))
    if not rec:
        return None
    samples = rec.get("samples") or []
    if not samples:
        return None

    best_s = None
    best_d2 = 1e12
    for s in samples:
        dlat = (float(s["lat"]) - lat) * M_PER_DEG_LAT
        dlon = (float(s["lon"]) - lon) * meters_per_deg_lon(lat)
        d2 = dlat * dlat + dlon * dlon
        if d2 < best_d2:
            best_d2 = d2
            best_s = s
    if best_s is None or best_d2 > 260.0 * 260.0:
        return None

    return {
        "ring_center_deg": decode_ring_b64(best_s["rc"]),
        "ring_best_12m_deg": decode_ring_b64(best_s["rb"]),
        "overhead_canopy_m": float(best_s.get("oh", 0.0)),
        "density_pct": float(best_s.get("dn", 50.0)),
        "source": str(best_s.get("src") or pack.get("source") or "usgs_3dep_lidar_2m"),
        "dist_m": math.sqrt(best_d2),
    }


def evaluate_canopy_horizon(
    lat: float,
    lon: float,
    dem_raster: tuple[int, int, float, float, float, float, Any] | None = None,
    *,
    target_lat: float | None = None,
    target_lon: float | None = None,
    target_elev_m: float | None = None,
    target_name: str | None = None,
    target_az_deg: float | None = None,
    target_el_deg: float | None = None,
    park_id: str | None = None,
    num_bins: int = 72,
    allow_remote: bool = True,
) -> dict[str, Any]:
    """
    Full 3-Tier Canopy Waterfall evaluation for any coordinate (Viewfinder, Custom Tripod,
    GPX waypoint, or Spot Inspector).

    Returns a 72-bin 360° canopy horizon ring (for rendering the subtle translucent viewfinder
    canopy band) plus the 3-state sightline classification toward the target subject (or
    default horizon if no target is given).
    """
    key = f"h:{lat:.4f}:{lon:.4f}:{num_bins}:{park_id or ''}"
    ring_data: dict[str, Any] | None = None
    with _LOCK:
        ring_data = _HORIZON_MEM_CACHE.get(key)

    if ring_data is None:
        # Tier 2: On-demand Meta/WRI 1 m Global CHMv1 COG (cached ~480 m patch on disk)
        patch: dict[str, Any] | None = None
        if allow_remote:
            try:
                patch = fetch_meta_chm_patch(lat, lon, half_m=220.0, step_px=2, timeout=9.0)
            except Exception:
                patch = None

        # Tier 3: Resilient public-domain CONUS USFS NLCD 30 m TCC fallback
        if patch is None and allow_remote:
            try:
                patch = fetch_usfs_nlcd_tcc_patch(lat, lon, half_m=220.0, timeout=7.0)
            except Exception:
                patch = None

        if patch is not None:
            ring_data = compute_canopy_horizon_ring(
                lat,
                lon,
                patch,
                dem_raster,
                num_bins=num_bins,
                eye_height_m=1.8,
                scout_buffer_m=12.0,
            )
        else:
            # Offline / failure graceful degradation: check pre-baked park pack near this point
            pack = load_park_canopy_pack(park_id)
            nearest = None
            if pack:
                best_d2 = 1e12
                for rec in pack.get("trails", []):
                    hit = lookup_trail_vertex_canopy_from_pack(pack, rec["id"], lat, lon)
                    if hit and hit["dist_m"] ** 2 < best_d2:
                        best_d2 = hit["dist_m"] ** 2
                        nearest = hit
            if nearest is not None:
                # Upsample 36-bin ring to num_bins via linear interpolation
                rc_src = nearest["ring_center_deg"]
                rb_src = nearest["ring_best_12m_deg"]
                azs = [i * (360.0 / num_bins) for i in range(num_bins)]
                ring_data = {
                    "num_bins": num_bins,
                    "az_step_deg": 360.0 / num_bins,
                    "ring_center_deg": [round(_interp_ring_angle(rc_src, a), 1) for a in azs],
                    "ring_best_12m_deg": [round(_interp_ring_angle(rb_src, a), 1) for a in azs],
                    "fg_max_canopy_m": [round(nearest["overhead_canopy_m"], 1)] * num_bins,
                    "overhead_canopy_m": round(nearest["overhead_canopy_m"], 1),
                    "density_pct": round(nearest["density_pct"], 1),
                    "source": nearest["source"],
                    "resolution_m": 2.0,
                }
            else:
                ring_data = {
                    "num_bins": num_bins,
                    "az_step_deg": 360.0 / num_bins,
                    "ring_center_deg": [-25.0] * num_bins,
                    "ring_best_12m_deg": [-25.0] * num_bins,
                    "fg_max_canopy_m": [0.0] * num_bins,
                    "overhead_canopy_m": 0.0,
                    "density_pct": 0.0,
                    "source": "unavailable",
                    "resolution_m": 0.0,
                }

        with _LOCK:
            if len(_HORIZON_MEM_CACHE) > 256:
                _HORIZON_MEM_CACHE.clear()
            _HORIZON_MEM_CACHE[key] = ring_data

    # Resolve target bearing & elevation angle
    cam_z = float(_sample_dem_vec(dem_raster, np.array([lat]), np.array([lon]), 0.0)[0]) + 1.8
    resolved_az = target_az_deg
    resolved_el = target_el_deg

    if target_lat is not None and target_lon is not None:
        dn = (float(target_lat) - lat) * M_PER_DEG_LAT
        de = (float(target_lon) - lon) * meters_per_deg_lon(lat)
        dist_m = max(1.0, math.hypot(de, dn))
        resolved_az = (math.degrees(math.atan2(de, dn)) + 360.0) % 360.0
        if target_elev_m is not None:
            tz = float(target_elev_m)
        elif dem_raster is not None:
            tz = float(_sample_dem_vec(dem_raster, np.array([target_lat]), np.array([target_lon]), cam_z)[0])
        else:
            tz = cam_z
        # Earth curvature drop over distance
        curv_drop = (dist_m * dist_m) / (2.0 * 6_371_000.0)
        resolved_el = math.degrees(math.atan2((tz - curv_drop) - cam_z, dist_m))

    if resolved_az is None:
        resolved_az = 265.0
    if resolved_el is None:
        resolved_el = 0.0

    cls = classify_canopy_sightline(
        ring_data["ring_center_deg"],
        ring_data["ring_best_12m_deg"],
        ring_data["overhead_canopy_m"],
        resolved_az,
        resolved_el,
        density_pct=ring_data["density_pct"],
        fg_max_canopy_m=ring_data.get("fg_max_canopy_m"),
        subject_name=target_name,
    )

    return {
        "lat": round(float(lat), 6),
        "lon": round(float(lon), 6),
        **cls,
        "source": ring_data["source"],
        "resolution_m": ring_data["resolution_m"],
        "num_bins": ring_data["num_bins"],
        "az_step_deg": ring_data["az_step_deg"],
        "ring_center_deg": ring_data["ring_center_deg"],
        "ring_best_12m_deg": ring_data["ring_best_12m_deg"],
        "fg_max_canopy_m": ring_data["fg_max_canopy_m"],
    }
