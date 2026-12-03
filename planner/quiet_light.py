"""
LightFinder Quiet Light Discovery, Terrain-Blocked Horizon Engine, Weather Re-Ranking
& Instant Click-Anywhere Spot Light Inspector (`planner/quiet_light.py`).

Combines:
  1. Vectorized 360° DEM horizon ray-tracing (USGS 3DEP + curved-Earth drop)
  2. True terrain-blocked local sunrise/sunset & annual best-season windows
  3. Algorithmic Solitude / Crowd-Tier scoring (hotspot exclusion + hike effort + user check-ins)
  4. Hard DEM safety gate (slope <= 28°, 15m cliff dropoff <= 45°, mapped trail <= 30m)
  5. Live weather intertwining (fog-lid clearance & 7 Light Archetypes re-ranking)
  6. Cached 7-Day "Best Day" sunrise/sunset odds strip
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any
import urllib.request
from zoneinfo import ZoneInfo

import numpy as np

from planner.canopy import (
    classify_canopy_sightline,
    evaluate_canopy_horizon,
    load_park_canopy_pack,
    lookup_trail_vertex_canopy_from_pack,
)
from planner.field_reports import get_crowd_feedback_near
from planner.trail_packs import (
    CACHE_DIR,
    DEFAULT_RECREATION_DB,
    FLAGSHIP_PARKS,
    M_PER_DEG_LAT,
    compute_dem_slope_and_cliff,
    detect_park_for_coord,
    evaluate_reachability,
    format_access_badge,
    get_trails_in_bbox,
    meters_per_deg_lon,
)

# Effective Earth radius with standard atmospheric refraction (k ≈ 0.13)
R_EARTH_REFRACTED_M = 7_349_000.0

_PHOTO_HOTSPOTS_CACHE: list[tuple[float, float, float]] | None = None
_BEST_DAYS_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_CACHE_LOCK = threading.Lock()


def _timezone_for_lon(lon: float) -> str:
    if lon <= -114.5:
        return "America/Los_Angeles"
    if lon <= -102.0:
        return "America/Denver"
    if lon <= -87.0:
        return "America/Chicago"
    return "America/New_York"


def _utc_offset_hours(lon: float, date_str: str) -> float:
    try:
        tz = ZoneInfo(_timezone_for_lon(lon))
        y, m, d = [int(x) for x in date_str.split("-")]
        mid = dt.datetime(y, m, d, 12, 0, tzinfo=tz)
        off = mid.utcoffset()
        return (off.total_seconds() / 3600.0) if off is not None else -8.0
    except Exception:
        return -8.0


def format_minutes_hhmm(minutes: float | None) -> str:
    if minutes is None or not math.isfinite(minutes):
        return "--:--"
    m_int = int(round(minutes)) % 1440
    h = m_int // 60
    m = m_int % 60
    ampm = "AM" if h < 12 else "PM"
    h12 = h % 12
    if h12 == 0:
        h12 = 12
    return f"{h12}:{m:02d} {ampm}"


def solar_position_local(
    lat: float,
    lon: float,
    date_str: str,
    minutes_local: float,
    tz_offset_h: float | None = None,
) -> tuple[float, float]:
    """
    Returns `(azimuth_deg, apparent_elevation_deg)` using NOAA solar equations.
    `azimuth_deg` is clockwise from true North (0=N, 90=E, 180=S, 270=W).
    """
    if tz_offset_h is None:
        tz_offset_h = _utc_offset_hours(lon, date_str)
    y, m, d = [int(x) for x in date_str.split("-")]
    doy = dt.date(y, m, d).timetuple().tm_yday
    gamma = (2.0 * math.pi / 365.0) * (doy - 1 + (minutes_local / 60.0 - 12.0) / 24.0)

    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.001480 * math.sin(3.0 * gamma)
    )

    time_offset = eqtime + 4.0 * lon - 60.0 * tz_offset_h
    tst = minutes_local + time_offset
    ha_deg = tst / 4.0 - 180.0
    ha_rad = math.radians(ha_deg)
    lat_rad = math.radians(lat)

    cos_zen = max(
        -1.0,
        min(
            1.0,
            math.sin(lat_rad) * math.sin(decl)
            + math.cos(lat_rad) * math.cos(decl) * math.cos(ha_rad),
        ),
    )
    zen_rad = math.acos(cos_zen)
    el_deg = 90.0 - math.degrees(zen_rad)

    # Atmospheric refraction correction near horizon
    if el_deg > -2.0:
        refrac = 0.0167 / math.tan(math.radians(el_deg + 10.3 / (el_deg + 5.11)))
        el_app = el_deg + refrac
    else:
        el_app = el_deg

    sin_zen = max(1e-6, math.sin(zen_rad))
    cos_az = (math.sin(decl) - math.sin(lat_rad) * cos_zen) / (math.cos(lat_rad) * sin_zen)
    cos_az = max(-1.0, min(1.0, cos_az))
    az_deg = math.degrees(math.acos(cos_az))
    if ha_deg > 0.0:
        az_deg = (360.0 - az_deg) % 360.0
    return az_deg, el_app


def _sample_raster_vec(
    raster: tuple[int, int, float, float, float, float, Any],
    lats: np.ndarray,
    lons: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized bilinear lookup on a 3DEP F32 raster; returns `(elev_m, in_bounds_mask)`."""
    w, h, lon_nw, lat_nw, dx_deg, dy_deg, grid = raster
    arr = np.asarray(grid, dtype=np.float32).reshape((h, w))
    fx = (lons - lon_nw) / dx_deg
    fy = (lat_nw - lats) / dy_deg
    in_bounds = (fx >= 0.0) & (fy >= 0.0) & (fx <= w - 1.001) & (fy <= h - 1.001)
    fx_c = np.clip(fx, 0.0, w - 1.001)
    fy_c = np.clip(fy, 0.0, h - 1.001)
    ix = fx_c.astype(np.int32)
    iy = fy_c.astype(np.int32)
    tx = fx_c - ix
    ty = fy_c - iy
    z00 = arr[iy, ix]
    z10 = arr[iy, ix + 1]
    z01 = arr[iy + 1, ix]
    z11 = arr[iy + 1, ix + 1]
    z = (z00 * (1.0 - tx) + z10 * tx) * (1.0 - ty) + (z01 * (1.0 - tx) + z11 * tx) * ty
    valid = in_bounds & np.isfinite(z) & (z > -1000.0)
    z = np.where(valid, z, np.nan)
    return z, valid


def compute_horizon_profile_360(
    raster: tuple[int, int, float, float, float, float, Any],
    lat: float,
    lon: float,
    *,
    az_step_deg: int = 5,
    max_dist_m: float = 12000.0,
) -> tuple[float, list[dict[str, float]]]:
    """
    Vectorized 360° DEM horizon profiler with Earth curvature + refraction drop.
    Returns `(observer_elev_m, [{"az_deg": 0, "horizon_deg": ...}, ...])`.
    """
    obs_z_arr, _ = _sample_raster_vec(raster, np.array([[lat]]), np.array([[lon]]))
    obs_z = float(obs_z_arr[0, 0]) if np.isfinite(obs_z_arr[0, 0]) else 0.0
    eye_z = obs_z + 1.8

    az_degs = np.arange(0, 360, az_step_deg, dtype=np.float64)
    az_rads = np.radians(az_degs)[:, None]  # (A, 1)
    # Log-spaced distance rings from 90 m to max_dist_m for crisp nearby ridge/canyon detection
    dists = np.geomspace(90.0, max_dist_m, 44)[None, :]  # (1, D)

    m_lon = meters_per_deg_lon(lat)
    sample_lats = lat + (np.cos(az_rads) * dists) / M_PER_DEG_LAT
    sample_lons = lon + (np.sin(az_rads) * dists) / m_lon

    z_samples, valid = _sample_raster_vec(raster, sample_lats, sample_lons)
    curv_drop = (dists * dists) / (2.0 * R_EARTH_REFRACTED_M)
    angles_deg = np.degrees(np.arctan2(z_samples - curv_drop - eye_z, dists))
    angles_deg = np.where(valid, angles_deg, -90.0)
    max_angles = np.max(angles_deg, axis=1)
    max_angles = np.where(max_angles < -10.0, -0.5, max_angles)

    profile = [
        {"az_deg": float(az_degs[i]), "horizon_deg": round(float(max_angles[i]), 2)}
        for i in range(len(az_degs))
    ]
    return obs_z, profile


def _interp_horizon_deg(profile: list[dict[str, float]], az_deg: float) -> float:
    n = len(profile)
    if n == 0:
        return 0.0
    step = 360.0 / n
    a = (az_deg % 360.0) / step
    i0 = int(math.floor(a)) % n
    i1 = (i0 + 1) % n
    frac = a - math.floor(a)
    return profile[i0]["horizon_deg"] * (1.0 - frac) + profile[i1]["horizon_deg"] * frac


def _check_dem_los(
    raster: tuple[int, int, float, float, float, float, Any],
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    *,
    samples: int = 36,
) -> tuple[bool, float, float]:
    """Checks curved-Earth DEM line-of-sight from observer `(lat1, lon1)` to subject `(lat2, lon2)`."""
    m_lon = meters_per_deg_lon(0.5 * (lat1 + lat2))
    dy = (lat2 - lat1) * M_PER_DEG_LAT
    dx = (lon2 - lon1) * m_lon
    dist_m = max(10.0, math.hypot(dx, dy))
    bearing_deg = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0

    ts = np.linspace(0.0, 1.0, samples)
    lats = lat1 + (lat2 - lat1) * ts
    lons = lon1 + (lon2 - lon1) * ts
    zs, valid = _sample_raster_vec(raster, lats, lons)
    if not (np.isfinite(zs[0]) and np.isfinite(zs[-1])):
        return True, dist_m, bearing_deg
    start_z = float(zs[0]) + 1.8
    end_z = float(zs[-1]) + 4.0
    d_step = dist_m * ts
    curv = (d_step * (dist_m - d_step)) / (2.0 * R_EARTH_REFRACTED_M)
    ray_z = start_z + (end_z - start_z) * ts - curv
    inner = slice(2, samples - 2)
    obstruction = zs[inner] - ray_z[inner]
    max_obs = float(np.nanmax(obstruction)) if np.any(np.isfinite(obstruction)) else -10.0
    return max_obs <= 6.0, dist_m, bearing_deg


def compute_terrain_blocked_solar_day(
    raster: tuple[int, int, float, float, float, float, Any],
    lat: float,
    lon: float,
    date_str: str,
) -> dict[str, Any]:
    """
    Computes exact flat-horizon vs. terrain-blocked sunrise/sunset, golden hour windows,
    360° horizon profile, and best season of year for `(lat, lon)`.
    """
    tz_off = _utc_offset_hours(lon, date_str)
    obs_z, profile = compute_horizon_profile_360(raster, lat, lon, az_step_deg=5, max_dist_m=12000.0)

    # Scan morning (04:30 - 11:00) and evening (14:00 - 21:30) at 2-minute resolution
    flat_sunrise: float | None = None
    true_sunrise: float | None = None
    sunrise_az: float | None = None
    sunrise_hor: float = 0.0

    for m in range(270, 661, 2):
        az, el = solar_position_local(lat, lon, date_str, float(m), tz_off)
        if flat_sunrise is None and el >= -0.3:
            flat_sunrise = float(m)
        hor = _interp_horizon_deg(profile, az)
        if true_sunrise is None and el >= max(-0.3, hor):
            true_sunrise = float(m)
            sunrise_az = round(az, 1)
            sunrise_hor = round(hor, 1)
            break

    flat_sunset: float | None = None
    true_sunset: float | None = None
    sunset_az: float | None = None
    sunset_hor: float = 0.0

    for m in range(1290, 840, -2):
        az, el = solar_position_local(lat, lon, date_str, float(m), tz_off)
        if flat_sunset is None and el >= -0.3:
            flat_sunset = float(m)
        hor = _interp_horizon_deg(profile, az)
        if true_sunset is None and el >= max(-0.3, hor):
            true_sunset = float(m)
            sunset_az = round(az, 1)
            sunset_hor = round(hor, 1)
            break

    sunrise_delay_min = (
        int(round(true_sunrise - flat_sunrise))
        if true_sunrise is not None and flat_sunrise is not None
        else 0
    )
    sunset_early_min = (
        int(round(flat_sunset - true_sunset))
        if true_sunset is not None and flat_sunset is not None
        else 0
    )

    # Best season / annual horizon-clearance check across 12 months (21st of each month)
    year_int = int(date_str.split("-")[0])
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    best_sr_month = ("Jun", 90.0)
    best_ss_month = ("Jun", 90.0)
    for mo in range(1, 13):
        sample_date = f"{year_int:04d}-{mo:02d}-21"
        mo_tz = _utc_offset_hours(lon, sample_date)
        # Approximate sunrise/sunset azimuth at ~1° solar elevation
        for m in range(280, 560, 8):
            az, el = solar_position_local(lat, lon, sample_date, float(m), mo_tz)
            if el >= 0.5:
                h = _interp_horizon_deg(profile, az)
                if h < best_sr_month[1]:
                    best_sr_month = (month_names[mo - 1], round(h, 1))
                break
        for m in range(1260, 960, -8):
            az, el = solar_position_local(lat, lon, sample_date, float(m), mo_tz)
            if el >= 0.5:
                h = _interp_horizon_deg(profile, az)
                if h < best_ss_month[1]:
                    best_ss_month = (month_names[mo - 1], round(h, 1))
                break

    sr_start = (true_sunrise - 12.0) if true_sunrise is not None else 390.0
    sr_end = (true_sunrise + 42.0) if true_sunrise is not None else 445.0
    ss_start = (true_sunset - 42.0) if true_sunset is not None else 1015.0
    ss_end = (true_sunset + 14.0) if true_sunset is not None else 1070.0

    # Horizon openness metric (mean elevation angle in E 55-125° and W 235-305°)
    east_vals = [p["horizon_deg"] for p in profile if 55.0 <= p["az_deg"] <= 125.0]
    west_vals = [p["horizon_deg"] for p in profile if 235.0 <= p["az_deg"] <= 305.0]
    mean_east_hor = round(sum(east_vals) / max(1, len(east_vals)), 1)
    mean_west_hor = round(sum(west_vals) / max(1, len(west_vals)), 1)

    return {
        "observer_elev_m": round(obs_z, 1),
        "observer_elev_ft": round(obs_z * 3.28084, 1),
        "flat_sunrise_min": flat_sunrise,
        "true_sunrise_min": true_sunrise,
        "flat_sunrise_local": format_minutes_hhmm(flat_sunrise),
        "true_sunrise_local": format_minutes_hhmm(true_sunrise),
        "sunrise_delay_min": sunrise_delay_min,
        "sunrise_azimuth_deg": sunrise_az,
        "sunrise_horizon_deg": sunrise_hor,
        "flat_sunset_min": flat_sunset,
        "true_sunset_min": true_sunset,
        "flat_sunset_local": format_minutes_hhmm(flat_sunset),
        "true_sunset_local": format_minutes_hhmm(true_sunset),
        "sunset_early_min": sunset_early_min,
        "sunset_azimuth_deg": sunset_az,
        "sunset_horizon_deg": sunset_hor,
        "sunrise_window_min": [round(sr_start, 1), round(sr_end, 1)],
        "sunset_window_min": [round(ss_start, 1), round(ss_end, 1)],
        "sunrise_window_local": f"{format_minutes_hhmm(sr_start)} – {format_minutes_hhmm(sr_end)}",
        "sunset_window_local": f"{format_minutes_hhmm(ss_start)} – {format_minutes_hhmm(ss_end)}",
        "mean_east_horizon_deg": mean_east_hor,
        "mean_west_horizon_deg": mean_west_hor,
        "best_season": {
            "best_sunrise_month": best_sr_month[0],
            "best_sunrise_horizon_deg": best_sr_month[1],
            "best_sunset_month": best_ss_month[0],
            "best_sunset_horizon_deg": best_ss_month[1],
        },
        "horizon_profile": profile,
    }


def _load_photo_hotspots() -> list[tuple[float, float, float]]:
    """Loads high-density geotagged photo coordinates from `recreation.db` for Yosemite solitude scoring."""
    global _PHOTO_HOTSPOTS_CACHE
    if _PHOTO_HOTSPOTS_CACHE is not None:
        return _PHOTO_HOTSPOTS_CACHE
    pts: list[tuple[float, float, float]] = []
    if DEFAULT_RECREATION_DB.exists():
        try:
            conn = sqlite3.connect(str(DEFAULT_RECREATION_DB))
            rows = conn.execute(
                """
                SELECT latitude, longitude, COALESCE(rank_score, 50.0)
                FROM web_hikephoto
                WHERE latitude IS NOT NULL AND longitude IS NOT NULL
                  AND COALESCE(rank_score, 0) >= 65.0
                ORDER BY rank_score DESC
                LIMIT 350
                """
            ).fetchall()
            conn.close()
            pts = [(float(r[0]), float(r[1]), float(r[2])) for r in rows]
        except Exception:
            pts = []
    _PHOTO_HOTSPOTS_CACHE = pts
    return pts


def _extract_weather_context(weather_report: dict[str, Any] | None, phase: str) -> dict[str, Any]:
    if not weather_report:
        return {
            "has_weather": False,
            "fog_lid_ft": None,
            "fog_pct": 0.0,
            "low_pct": 20.0,
            "mid_pct": 20.0,
            "high_pct": 35.0,
            "base_light_odds": 62.0,
            "top_archetype_id": "golden_alpenglow",
            "top_archetype_label": "Golden Alpenglow",
            "top_archetype_prob": 55.0,
        }
    ph_obj = weather_report.get(phase) or weather_report.get("sunset") or weather_report
    fog_lid_ft = (
        ph_obj.get("fog_top_p50_ft")
        or ph_obj.get("inversion_top_ft")
        or ph_obj.get("fog_top_ft")
        or weather_report.get("fog_top_p50_ft")
        or weather_report.get("inversion_top_ft")
    )
    fog_pct = float(ph_obj.get("valley_inversion_fog_pct") or weather_report.get("valley_inversion_fog_pct") or 0.0)
    low_pct = float(ph_obj.get("cloud_low_pct") or weather_report.get("cloud_low_pct") or 0.0)
    mid_pct = float(ph_obj.get("cloud_mid_pct") or weather_report.get("cloud_mid_pct") or 0.0)
    high_pct = float(ph_obj.get("cloud_high_pct") or weather_report.get("cloud_high_pct") or 0.0)
    base_odds = float(
        ph_obj.get("calibrated_light_odds_pct")
        or ph_obj.get("sunset_probability_pct")
        or ph_obj.get("alpenglow_score")
        or weather_report.get("calibrated_light_odds_pct")
        or 58.0
    )

    arch_list = (
        ph_obj.get("light_archetypes")
        or weather_report.get("light_archetypes")
        or []
    )
    top_arch = arch_list[0] if isinstance(arch_list, list) and arch_list else {}
    return {
        "has_weather": True,
        "fog_lid_ft": float(fog_lid_ft) if fog_lid_ft is not None else None,
        "fog_pct": fog_pct,
        "low_pct": low_pct,
        "mid_pct": mid_pct,
        "high_pct": high_pct,
        "base_light_odds": base_odds,
        "top_archetype_id": str(top_arch.get("id") or "golden_alpenglow"),
        "top_archetype_label": str(top_arch.get("label") or top_arch.get("name") or "Golden Alpenglow"),
        "top_archetype_prob": float(top_arch.get("probability_pct") or base_odds),
    }


def _evaluate_weather_fit(
    elev_ft: float,
    mean_west_hor: float,
    mean_east_hor: float,
    phase: str,
    wctx: dict[str, Any],
) -> tuple[float, str, str]:
    """
    Computes `(weather_score_0_100, fog_status, why_tonight)` intertwining forecast with terrain elevation & horizon.
    """
    score = wctx["base_light_odds"]
    fog_lid = wctx["fog_lid_ft"]
    fog_pct = wctx["fog_pct"]
    low_pct = wctx["low_pct"]
    high_pct = wctx["high_pct"]
    arch_id = wctx["top_archetype_id"]
    arch_label = wctx["top_archetype_label"]

    fog_active = bool(fog_lid is not None and fog_lid > 120.0 and (fog_pct >= 25.0 or low_pct >= 42.0))
    fog_status = "clear"
    reasons: list[str] = []

    if fog_active and fog_lid is not None:
        clearance = elev_ft - fog_lid
        if clearance < -40.0:
            fog_status = "in_fog"
            score -= 34.0
            reasons.append(f"Below ~{int(round(fog_lid)):,} ft fog lid ({int(round(abs(clearance)))} ft under)")
        elif clearance < 90.0:
            fog_status = "fog_edge"
            score -= 6.0
            reasons.append(f"Right at ~{int(round(fog_lid)):,} ft fog edge — drifting mist")
        else:
            fog_status = "above_fog"
            score += 18.0
            reasons.append(f"Clears ~{int(round(fog_lid)):,} ft fog sea by +{int(round(clearance)):,} ft")

    # Horizon openness vs. archetype match
    active_hor = mean_east_hor if phase == "sunrise" else mean_west_hor
    if active_hor <= 3.5:
        score += 10.0
        if high_pct >= 25.0 and low_pct <= 45.0:
            score += 8.0
            reasons.append(f"Wide {phase} horizon catches {arch_label.lower()} color")
    elif active_hor >= 12.0:
        if "mist" in arch_id or "valley" in arch_id or low_pct >= 65.0:
            score += 6.0
            reasons.append("Sheltered canyon/valley works well in diffused overcast light")
        else:
            score -= 9.0
            reasons.append(f"High ridge blocks direct {phase} sun early ({active_hor:.0f}° horizon)")

    if not reasons:
        reasons.append(f"{arch_label} ({int(round(wctx['top_archetype_prob']))}% odds) with clean {phase} window")

    return round(max(8.0, min(99.0, score)), 1), fog_status, " · ".join(reasons[:2])


def _compute_solitude_score(
    lat: float,
    lon: float,
    route_miles: float,
    gain_ft: int,
    park_id: str | None,
) -> tuple[float, str, dict[str, Any]]:
    """
    Computes algorithmic Solitude Score (0–100) and Crowd Tier (`quiet_gem` | `low_crowd` | `iconic`).
    """
    m_lon = meters_per_deg_lon(lat)
    solitude = 68.0

    # 1. Hike effort solitude bonus (sweet spot 0.5–3.8 mi filters out roadside tripod crowds)
    if route_miles <= 0.25 and gain_ft <= 100:
        solitude -= 22.0
    elif route_miles < 0.6:
        solitude -= 6.0
    elif route_miles <= 3.8:
        solitude += 16.0
    else:
        solitude += 20.0
    if gain_ft >= 450:
        solitude += 6.0

    # 2. Iconic overcrowded hotspot penalty
    hotspots = FLAGSHIP_PARKS.get(park_id or "", {}).get("overcrowded_hotspots", [])
    nearest_hotspot_m = 99999.0
    for hs in hotspots:
        d = math.hypot((lat - hs["lat"]) * M_PER_DEG_LAT, (lon - hs["lon"]) * m_lon)
        nearest_hotspot_m = min(nearest_hotspot_m, d)
        rad = float(hs.get("radius_m", 220.0))
        if d < rad * 1.8:
            solitude -= 44.0 * math.exp(-((d / rad) ** 2))

    # 3. Yosemite geotagged photo cluster penalty (`web_hikephoto`)
    if park_id == "yosemite":
        photo_pts = _load_photo_hotspots()
        nearby_photos = 0
        for plat, plon, _rank in photo_pts:
            if abs(plat - lat) > 0.004 or abs(plon - lon) > 0.005:
                continue
            d = math.hypot((lat - plat) * M_PER_DEG_LAT, (lon - plon) * m_lon)
            if d < 240.0:
                nearby_photos += 1
        if nearby_photos > 0:
            solitude -= min(28.0, nearby_photos * 6.5)

    # 4. Live photographer crowd check-in feedback
    crowd_fb = get_crowd_feedback_near(lat, lon, radius_m=450.0)
    solitude += crowd_fb["solitude_delta"]

    solitude = round(max(5.0, min(99.0, solitude)), 1)
    if solitude >= 72.0:
        tier = "quiet_gem"
    elif solitude >= 48.0:
        tier = "low_crowd"
    else:
        tier = "iconic"
    return solitude, tier, crowd_fb


def discover_quiet_viewpoints(
    raster: tuple[int, int, float, float, float, float, Any],
    trails: list[dict[str, Any]],
    center_lat: float,
    center_lon: float,
    date_str: str,
    *,
    park_id: str | None = None,
    phase: str = "sunset",
    target_subject: dict[str, Any] | None = None,
    weather_report: dict[str, Any] | None = None,
    crowd_filter: str = "all",
    max_miles: float = 8.0,
    span_m: float = 28000.0,
    limit: int = 16,
) -> list[dict[str, Any]]:
    """
    Discovers safe, mapped-trail-only viewpoints across a park or framing a specific subject,
    intertwining solar-azimuth geometry, DEM cliff safety, Solitude Score, and live weather.
    """
    if not trails:
        return []

    half_m = span_m * 0.48
    m_lon = meters_per_deg_lon(center_lat)
    wctx = _extract_weather_context(weather_report, phase)
    subjects = (
        [target_subject]
        if target_subject
        else FLAGSHIP_PARKS.get(park_id or "", {}).get("subjects", [])
    )

    # Collect spatially-thinned candidate vertices directly ON mapped trails (<= 0m spur!)
    cell_deg_lat = 420.0 / M_PER_DEG_LAT
    cell_deg_lon = 420.0 / m_lon
    seen_cells: set[tuple[int, int]] = set()
    raw_candidates: list[dict[str, Any]] = []

    for trail in trails:
        dist_mi = float(trail.get("distance_miles") or 0.0)
        if max_miles > 0 and dist_mi > max_miles + 0.25:
            continue
        coords = trail.get("coords") or []
        if len(coords) < 2:
            continue
        # Sample up to 6 points evenly along each trail
        sample_idxs = sorted({0, len(coords) // 4, len(coords) // 2, (3 * len(coords)) // 4, len(coords) - 1})
        for idx in sample_idxs:
            la, lo = float(coords[idx][0]), float(coords[idx][1])
            if abs((la - center_lat) * M_PER_DEG_LAT) > half_m or abs((lo - center_lon) * m_lon) > half_m:
                continue
            cell = (int(math.floor(la / cell_deg_lat)), int(math.floor(lo / cell_deg_lon)))
            if cell in seen_cells:
                continue
            seen_cells.add(cell)
            raw_candidates.append(
                {
                    "lat": la,
                    "lon": lo,
                    "trail": trail,
                }
            )
            if len(raw_candidates) >= 95:
                break
        if len(raw_candidates) >= 95:
            break

    scored: list[dict[str, Any]] = []
    for cand in raw_candidates:
        la, lo = cand["lat"], cand["lon"]
        trail = cand["trail"]

        # Hard DEM cliff & slope safety gate
        dem = compute_dem_slope_and_cliff(raster, la, lo)
        if dem["is_cliff_hazard"]:
            continue

        solar = compute_terrain_blocked_solar_day(raster, la, lo, date_str)
        elev_ft = dem["elevation_ft"]
        route_mi = float(trail.get("distance_miles") or 0.0)
        gain_ft = int(trail.get("elevation_gain_ft") or 0)

        # Subject framing + solar-azimuth alignment
        best_subj_name = "Open Scenic Vista"
        best_view_az = solar["sunset_azimuth_deg"] if phase == "sunset" else solar["sunrise_azimuth_deg"]
        if best_view_az is None:
            best_view_az = 265.0 if phase == "sunset" else 95.0
        framing_score = 52.0
        los_clear = True
        subj_dist_mi: float | None = None
        best_subj_el_deg = 0.0

        sun_az_active = (
            solar["sunrise_azimuth_deg"] if phase == "sunrise" else solar["sunset_azimuth_deg"]
        ) or (95.0 if phase == "sunrise" else 265.0)

        for subj in subjects:
            clear, dist_m, bearing = _check_dem_los(raster, la, lo, subj["lat"], subj["lon"])
            if not clear or dist_m < 300.0 or dist_m > 16000.0:
                continue
            # Camera-to-subject azimuth vs. sun azimuth: front/side lighting (25°–125°) scores highest
            cam_from_subj_az = (bearing + 180.0) % 360.0
            angle_diff = abs(((cam_from_subj_az - sun_az_active + 540.0) % 360.0) - 180.0)
            if 15.0 <= angle_diff <= 75.0:
                light_bonus = 34.0  # Direct golden front/3/4 alpenglow
            elif angle_diff <= 118.0:
                light_bonus = 24.0  # Dramatic sculptural side-light
            else:
                light_bonus = 10.0  # Backlit silhouette / rim glow
            dist_score = 18.0 if 900.0 <= dist_m <= 6500.0 else 10.0
            total_f = 42.0 + light_bonus + dist_score
            if total_f > framing_score:
                framing_score = total_f
                best_subj_name = str(subj["name"])
                best_view_az = round(bearing, 1)
                los_clear = True
                subj_dist_mi = round(dist_m / 1609.344, 2)
                subj_z = float(subj.get("elev_m") or (float(subj.get("elev_ft") or 0.0) * 0.3048))
                if subj_z <= 0.0:
                    subj_dem = compute_dem_slope_and_cliff(raster, float(subj["lat"]), float(subj["lon"]))
                    subj_z = float(subj_dem["elevation_m"])
                curv_drop = (dist_m * dist_m) / (2.0 * R_EARTH_REFRACTED_M)
                best_subj_el_deg = math.degrees(
                    math.atan2((subj_z - curv_drop) - (float(dem["elevation_m"]) + 1.8), max(1.0, dist_m))
                )

        # If a specific target subject was requested, require clear line-of-sight!
        if target_subject is not None and subj_dist_mi is None:
            continue

        # 3-State Canopy Openness Lookup from pre-baked park pack (instant O(1))
        canopy_pack = load_park_canopy_pack(park_id)
        canopy_hit = lookup_trail_vertex_canopy_from_pack(canopy_pack, str(trail.get("id") or ""), la, lo)
        canopy_status = "unknown"
        canopy_label = "Canopy Unchecked"
        canopy_detail = ""
        canopy_height_m: float | None = None
        canopy_clearance_deg: float | None = None
        canopy_rank_adj = 0.0
        if canopy_hit is not None:
            c_cls = classify_canopy_sightline(
                canopy_hit["ring_center_deg"],
                canopy_hit["ring_best_12m_deg"],
                canopy_hit["overhead_canopy_m"],
                best_view_az,
                best_subj_el_deg,
                density_pct=canopy_hit["density_pct"],
                subject_name=best_subj_name if best_subj_name != "Open Scenic Vista" else None,
            )
            canopy_status = c_cls["status"]
            canopy_label = c_cls["label"]
            canopy_detail = c_cls["detail"]
            canopy_height_m = c_cls["overhead_canopy_m"]
            canopy_clearance_deg = c_cls["canopy_clearance_deg"]
            # Soft ranking penalty (demotes tree-blocked spots without completely hiding them)
            if canopy_status == "open":
                canopy_rank_adj = 5.0
            elif canopy_status == "partial":
                canopy_rank_adj = -4.0
            elif canopy_status == "occluded":
                canopy_rank_adj = -18.0

        solitude_score, crowd_tier, crowd_fb = _compute_solitude_score(
            la, lo, route_mi, gain_ft, park_id
        )
        weather_score, fog_status, why_tonight = _evaluate_weather_fit(
            elev_ft,
            solar["mean_west_horizon_deg"],
            solar["mean_east_horizon_deg"],
            phase,
            wctx,
        )

        # Combined Quiet Light Score (weather-intertwined + soft canopy openness adjustment)
        quiet_light_score = round(
            max(
                10.0,
                min(
                    99.0,
                    0.38 * weather_score + 0.34 * framing_score + 0.28 * solitude_score + canopy_rank_adj,
                ),
            ),
            1,
        )
        if fog_status == "in_fog":
            quiet_light_score = round(min(quiet_light_score, 38.0), 1)

        spot_title = trail["name"]
        if best_subj_name != "Open Scenic Vista" and target_subject is None:
            spot_label = f"{spot_title} → {best_subj_name}"
        else:
            spot_label = spot_title

        scored.append(
            {
                "id": f"ql_{round(la, 4):.4f}_{round(lo, 4):.4f}",
                "name": spot_label[:88],
                "trail_name": trail["name"],
                "subject_name": best_subj_name,
                "subject_dist_mi": subj_dist_mi,
                "lat": round(la, 6),
                "lon": round(lo, 6),
                "elev_m": dem["elevation_m"],
                "elev_ft": elev_ft,
                "slope_deg": dem["slope_deg"],
                "max_dropoff_deg_15m": dem["max_dropoff_deg_15m"],
                "hike_miles": round(route_mi, 2),
                "elevation_gain_ft": gain_ft,
                "difficulty": trail.get("difficulty", "Moderate"),
                "access_badge": format_access_badge(
                    on_trail=True,
                    distance_to_trail_m=0.0,
                    route_miles=route_mi,
                    gain_ft=gain_ft,
                    is_cliff_hazard=False,
                ),
                "crowd_tier": crowd_tier,
                "solitude_score": solitude_score,
                "crowd_checkins": crowd_fb,
                "framing_score": round(framing_score, 1),
                "weather_score": weather_score,
                "quiet_light_score": quiet_light_score,
                "fog_status": fog_status,
                "why_tonight": why_tonight,
                "view_azimuth_deg": best_view_az,
                "los_clear": los_clear,
                "canopy_status": canopy_status,
                "canopy_label": canopy_label,
                "canopy_detail": canopy_detail,
                "canopy_height_m": canopy_height_m,
                "canopy_clearance_deg": canopy_clearance_deg,
                "true_sunrise_local": solar["true_sunrise_local"],
                "true_sunset_local": solar["true_sunset_local"],
                "sunrise_delay_min": solar["sunrise_delay_min"],
                "sunset_early_min": solar["sunset_early_min"],
                "sunrise_window_min": solar["sunrise_window_min"],
                "sunset_window_min": solar["sunset_window_min"],
                "sunrise_window_local": solar["sunrise_window_local"],
                "sunset_window_local": solar["sunset_window_local"],
                "best_season": solar["best_season"],
            }
        )

    # Filter by crowd_tier if requested (fallback to all if filter yields < 3 spots)
    cf = str(crowd_filter or "all").strip().lower()
    if cf == "quiet_gem":
        filtered = [s for s in scored if s["crowd_tier"] == "quiet_gem"]
        if len(filtered) >= 3:
            scored = filtered
    elif cf == "low_crowd":
        filtered = [s for s in scored if s["crowd_tier"] in ("quiet_gem", "low_crowd")]
        if len(filtered) >= 3:
            scored = filtered

    scored.sort(key=lambda s: (-s["quiet_light_score"], -s["solitude_score"]))
    return scored[:limit]


def inspect_spot_light(
    raster: tuple[int, int, float, float, float, float, Any],
    lat: float,
    lon: float,
    date_str: str,
    *,
    phase: str = "sunset",
    weather_report: dict[str, Any] | None = None,
    trails: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Instant Click-Anywhere Spot Light Inspector payload (`/api/spot-light`):
      - True terrain-blocked sunrise & sunset (+ early/late minutes vs flat horizon)
      - Today's ideal light windows & live weather archetype + fog-lid clearance
      - Best season of year (annual lowest-horizon solar azimuth months)
      - Reachability & DEM cliff safety (nearest trail, slope, cliff dropoff)
    """
    if trails is None:
        trails, _ = get_trails_in_bbox(lat, lon, span_m=12000.0, allow_overpass=False, max_trails=80)

    reach = evaluate_reachability(raster, lat, lon, trails)
    solar = compute_terrain_blocked_solar_day(raster, lat, lon, date_str)
    wctx = _extract_weather_context(weather_report, phase)
    sr_score, sr_fog, sr_why = _evaluate_weather_fit(
        reach["elevation_ft"], solar["mean_west_horizon_deg"], solar["mean_east_horizon_deg"], "sunrise", wctx
    )
    ss_score, ss_fog, ss_why = _evaluate_weather_fit(
        reach["elevation_ft"], solar["mean_west_horizon_deg"], solar["mean_east_horizon_deg"], "sunset", wctx
    )

    park_id = detect_park_for_coord(lat, lon)
    nearest_mi = reach["nearest_trail"]["route_distance_miles"] if reach["nearest_trail"] else 1.5
    nearest_gain = reach["nearest_trail"]["elevation_gain_ft"] if reach["nearest_trail"] else 300
    solitude, crowd_tier, crowd_fb = _compute_solitude_score(lat, lon, nearest_mi, nearest_gain, park_id)

    ideal_phase = "sunrise" if sr_score > ss_score + 4.0 else "sunset"
    ideal_window_local = (
        solar["sunrise_window_local"] if ideal_phase == "sunrise" else solar["sunset_window_local"]
    )
    ideal_score = sr_score if ideal_phase == "sunrise" else ss_score
    ideal_why = sr_why if ideal_phase == "sunrise" else ss_why
    fog_status = sr_fog if ideal_phase == "sunrise" else ss_fog

    ideal_az = (
        solar["sunrise_azimuth_deg"] if ideal_phase == "sunrise" else solar["sunset_azimuth_deg"]
    ) or (95.0 if ideal_phase == "sunrise" else 265.0)
    ideal_hor = (
        solar["sunrise_horizon_deg"] if ideal_phase == "sunrise" else solar["sunset_horizon_deg"]
    ) or 0.0
    canopy_summary: dict[str, Any] | None = None
    try:
        ch = evaluate_canopy_horizon(
            lat,
            lon,
            raster,
            target_az_deg=float(ideal_az),
            target_el_deg=float(ideal_hor),
            park_id=park_id,
            num_bins=36,
            allow_remote=True,
        )
        canopy_summary = {
            "status": ch["status"],
            "label": ch["label"],
            "detail": ch["detail"],
            "overhead_canopy_m": ch["overhead_canopy_m"],
            "foreground_max_canopy_m": ch["foreground_max_canopy_m"],
            "canopy_clearance_deg": ch["canopy_clearance_deg"],
            "source": ch["source"],
        }
    except Exception:
        canopy_summary = None

    return {
        "lat": round(lat, 6),
        "lon": round(lon, 6),
        "date": date_str,
        "park_id": park_id,
        "elevation_m": reach["elevation_m"],
        "elevation_ft": reach["elevation_ft"],
        "reachability": reach,
        "canopy": canopy_summary,
        "solitude_score": solitude,
        "crowd_tier": crowd_tier,
        "crowd_checkins": crowd_fb,
        "ideal_phase": ideal_phase,
        "ideal_window_local": ideal_window_local,
        "ideal_light_score": ideal_score,
        "fog_status": fog_status,
        "why_ideal": ideal_why,
        "archetype_label": wctx["top_archetype_label"],
        "sunrise": {
            "true_local": solar["true_sunrise_local"],
            "flat_local": solar["flat_sunrise_local"],
            "delay_min": solar["sunrise_delay_min"],
            "azimuth_deg": solar["sunrise_azimuth_deg"],
            "horizon_deg": solar["sunrise_horizon_deg"],
            "window_local": solar["sunrise_window_local"],
            "window_min": solar["sunrise_window_min"],
            "score": sr_score,
        },
        "sunset": {
            "true_local": solar["true_sunset_local"],
            "flat_local": solar["flat_sunset_local"],
            "early_min": solar["sunset_early_min"],
            "azimuth_deg": solar["sunset_azimuth_deg"],
            "horizon_deg": solar["sunset_horizon_deg"],
            "window_local": solar["sunset_window_local"],
            "window_min": solar["sunset_window_min"],
            "score": ss_score,
        },
        "best_season": solar["best_season"],
        "horizon_profile": solar["horizon_profile"],
    }


def fetch_7day_best_days(
    lat: float,
    lon: float,
    *,
    timeout_s: float = 5.5,
) -> list[dict[str, Any]]:
    """
    Fetches & caches a lightweight 7-day sunrise/sunset light-quality strip from Open-Meteo.
    Returns 7 day summaries with `date`, `day_label`, `sunrise_score`, `sunset_score`, `best_phase`, `tag`.
    """
    cache_key = f"{round(lat, 2):.2f}:{round(lon, 2):.2f}"
    now = time.time()
    with _CACHE_LOCK:
        hit = _BEST_DAYS_CACHE.get(cache_key)
        if hit is not None and (now - hit[0]) < 7200.0:
            return hit[1]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    disk_path = CACHE_DIR / f"best7d_{cache_key.replace(':', '_')}.json"
    if disk_path.exists() and (now - disk_path.stat().st_mtime) < 7200.0:
        try:
            days = json.loads(disk_path.read_text(encoding="utf-8"))
            with _CACHE_LOCK:
                _BEST_DAYS_CACHE[cache_key] = (now, days)
            return days
        except Exception:
            pass

    tz_name = _timezone_for_lon(lon)
    from .weather.nwp_corridor import _get_json, _open_meteo_url

    base_url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat:.4f}&longitude={lon:.4f}"
        "&hourly=cloud_cover_low,cloud_cover_mid,cloud_cover_high,precipitation_probability"
        "&daily=sunrise,sunset"
        f"&timezone={tz_name}&forecast_days=7"
    )
    try:
        doc = _get_json(_open_meteo_url(base_url), timeout=timeout_s, retries=1)
        if not isinstance(doc, dict):
            return []
    except Exception:
        return []

    hourly = doc.get("hourly") or {}
    times = hourly.get("time") or []
    lows = hourly.get("cloud_cover_low") or []
    mids = hourly.get("cloud_cover_mid") or []
    highs = hourly.get("cloud_cover_high") or []
    precips = hourly.get("precipitation_probability") or []

    idx_by_hour: dict[str, int] = {t: i for i, t in enumerate(times)}
    daily = doc.get("daily") or {}
    d_dates = daily.get("time") or []
    d_sr = daily.get("sunrise") or []
    d_ss = daily.get("sunset") or []

    def _score_hour(iso_ts: str) -> tuple[float, str]:
        hr_key = iso_ts[:13] + ":00"
        i = idx_by_hour.get(hr_key)
        if i is None:
            return 55.0, "Golden Light"
        lo = float(lows[i] or 0.0)
        mi = float(mids[i] or 0.0)
        hi = float(highs[i] or 0.0)
        pr = float(precips[i] or 0.0)
        # Sweet spot: 25–75% high/mid clouds, low < 35%, low precip
        burner = min(30.0, hi * 0.42 + mi * 0.28) if (hi + mi) <= 135.0 else max(8.0, 35.0 - (hi + mi - 135.0) * 0.3)
        low_pen = max(0.0, (lo - 25.0) * 0.55)
        pr_pen = pr * 0.38
        score = max(12.0, min(96.0, 58.0 + burner - low_pen - pr_pen))
        if pr >= 55.0:
            tag = "Stormy"
        elif lo >= 65.0 and hi <= 45.0:
            tag = "Cloud-Sea / Fog"
        elif hi >= 35.0 and lo <= 35.0:
            tag = "Cirrus Burner"
        elif lo <= 20.0 and hi <= 25.0:
            tag = "Crisp Alpenglow"
        else:
            tag = "Broken Drama"
        return round(score, 0), tag

    days: list[dict[str, Any]] = []
    for idx, d_str in enumerate(d_dates[:7]):
        sr_iso = d_sr[idx] if idx < len(d_sr) else f"{d_str}T07:00"
        ss_iso = d_ss[idx] if idx < len(d_ss) else f"{d_str}T17:30"
        sr_sc, sr_tag = _score_hour(sr_iso)
        ss_sc, ss_tag = _score_hour(ss_iso)
        best_phase = "sunrise" if sr_sc > ss_sc else "sunset"
        best_sc = max(sr_sc, ss_sc)
        best_tag = sr_tag if best_phase == "sunrise" else ss_tag
        try:
            d_obj = dt.date.fromisoformat(d_str)
            day_lbl = d_obj.strftime("%a %d")
        except Exception:
            day_lbl = d_str[-5:]
        days.append(
            {
                "date": d_str,
                "day_label": day_lbl,
                "sunrise_score": int(sr_sc),
                "sunset_score": int(ss_sc),
                "best_phase": best_phase,
                "best_score": int(best_sc),
                "tag": best_tag,
            }
        )

    try:
        disk_path.write_text(json.dumps(days), encoding="utf-8")
    except Exception:
        pass
    with _CACHE_LOCK:
        _BEST_DAYS_CACHE[cache_key] = (now, days)
    return days
