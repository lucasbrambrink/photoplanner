"""
Live NWS / FAA Surface Station Assimilation (`api.weather.gov` METAR & RAWS).

Fetches the nearest active surface weather stations around a target landmark or
coastal corridor point to anchor `0-3h` nowcasts with real-time observed:
- 2 m temperature, dewpoint, and relative humidity (true surface LCL cloud base)
- Nephelometer horizontal visibility (surface haze / marine mist extinction)
- Ceilometer cloud layers (`FEW`, `SCT`, `BKN`, `OVC`, `VV`) & exact base altitudes
- 10 m observed wind vector and sea-level / station pressure
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT_DIR = Path(__file__).resolve().parents[2]
OBS_CACHE_DIR = ROOT_DIR / "data" / "weather_cache" / "nws_obs"
USER_AGENT = "PhotoPlanner/2.0 (landscape-optics-corridor; github.com/lucasbrambrink/photoplanner)"

_MEM_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_MEM_LOCK = threading.Lock()
_MEM_CACHE_MAX = 128
_MEM_TTL_SECONDS = 600.0  # 10 minutes


def _mem_cache_get(key: str, now_mono: float) -> dict[str, Any] | None:
    with _MEM_LOCK:
        entry = _MEM_CACHE.get(key)
        if entry is None:
            return None
        ts, cached = entry
        if now_mono - ts < _MEM_TTL_SECONDS:
            return cached
        _MEM_CACHE.pop(key, None)
        return None


def _mem_cache_put(key: str, now_mono: float, val: dict[str, Any]) -> None:
    with _MEM_LOCK:
        if key not in _MEM_CACHE and len(_MEM_CACHE) >= _MEM_CACHE_MAX:
            oldest_k = min(_MEM_CACHE, key=lambda k: _MEM_CACHE[k][0])
            _MEM_CACHE.pop(oldest_k, None)
        _MEM_CACHE[key] = (now_mono, val)


def _atomic_write_text(dest: Path, text: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, dest)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        raise

_CLOUD_AMOUNT_FRACTION: dict[str, float] = {
    "CLR": 0.0,
    "SKC": 0.0,
    "NCD": 0.0,
    "NSC": 0.02,
    "FEW": 0.18,
    "SCT": 0.42,
    "BKN": 0.76,
    "OVC": 0.96,
    "VV": 1.00,
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_km = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * r_km * math.asin(min(1.0, math.sqrt(a)))


def _get_json(url: str, timeout: float = 5.5) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/geo+json, application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_val(prop: Any) -> float | None:
    if not isinstance(prop, dict):
        return None
    v = prop.get("value")
    if v is None:
        return None
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


# Reference ASOS stations for fast historical archive queries (IEM ASOS network)
_ASOS_ARCHIVE_STATIONS: list[tuple[str, str, float, float, float]] = [
    ("HAF", "Half Moon Bay Airport", 37.5134, -122.5012, 20.0),
    ("SFO", "San Francisco Intl", 37.6196, -122.3656, 4.0),
    ("OAK", "Oakland Intl", 37.7213, -122.2208, 3.0),
    ("DVO", "Gnoss Field Marin County", 38.1436, -122.5561, 1.0),
    ("APC", "Napa County Airport", 38.2132, -122.2807, 11.0),
    ("STS", "Charles M. Schulz Sonoma", 38.5090, -122.8129, 38.0),
    ("WVI", "Watsonville Municipal", 36.9357, -121.7896, 49.0),
    ("MRY", "Monterey Regional", 36.5870, -121.8430, 78.0),
    ("SNS", "Salinas Municipal", 36.6628, -121.6064, 26.0),
    ("SBP", "San Luis Obispo Regional", 35.2368, -120.6424, 64.0),
    ("SMX", "Santa Maria Public", 34.8989, -120.4575, 80.0),
    ("SJC", "San Jose Intl", 37.3626, -121.9290, 19.0),
    ("SAC", "Sacramento Executive", 38.5125, -121.4935, 7.0),
    ("MOD", "Modesto City-County", 37.6258, -120.9544, 30.0),
    ("MCE", "Merced Regional", 37.2847, -120.5139, 47.0),
    ("FAT", "Fresno Yosemite Intl", 36.7762, -119.7181, 102.0),
    ("MMH", "Mammoth Yosemite Airport", 37.6241, -118.8378, 2173.0),
    ("BIH", "Eastern Sierra Regional Bishop", 37.3731, -118.3636, 1257.0),
    ("TVL", "Lake Tahoe Airport", 38.8939, -119.9953, 1909.0),
    ("RNO", "Reno-Tahoe Intl", 39.4991, -119.7681, 1346.0),
    ("LAX", "Los Angeles Intl", 33.9425, -118.4081, 38.0),
    ("SBA", "Santa Barbara Municipal", 34.4262, -119.8404, 4.0),
    ("SAN", "San Diego Intl", 32.7336, -117.1897, 5.0),
    ("SEA", "Seattle-Tacoma Intl", 47.4490, -122.3093, 132.0),
    ("PDX", "Portland Intl", 45.5887, -122.5975, 9.0),
]


def _compute_koschmieder_aod_proxy(
    vis_m: float | None,
    rh_pct: float | None,
) -> float | None:
    """
    Koschmieder surface extinction proxy for dry haze/wildfire smoke.
    US ASOS visibility sensors cap unrestricted visibility at 10.0 SM (~16,093 m), so
    we only infer smoke/haze AOD when visibility is genuinely restricted (< 9.5 SM)
    AND air is not saturated coastal mist/fog (`rh_pct < 82%`). Between 70% and 82% RH,
    hygroscopic aerosol swelling is smoothly attenuated so humid marine mist is never
    misclassified as heavy wildfire smoke (`AOD ~ 0.85`).
    """
    if vis_m is None or not (2500.0 < vis_m < 15_250.0):
        return None
    if rh_pct is not None and rh_pct >= 82.0:
        return None
    beta_sfc = 3.912 / max(2500.0, vis_m)
    raw_aod = beta_sfc * 1100.0
    if rh_pct is not None and rh_pct > 70.0:
        # Smooth hygroscopic attenuation from 1.0 at 70% RH down to 0.25 near 82% RH
        dry_frac = max(0.25, 1.0 - 0.75 * ((rh_pct - 70.0) / 12.0))
        raw_aod *= dry_frac
    return round(max(0.04, min(0.85, raw_aod)), 3)


def fetch_historical_asos_observation(
    lat: float,
    lon: float,
    target_utc: dt.datetime,
    max_distance_km: float = 115.0,
    causal_only: bool = True,
) -> dict[str, Any] | None:
    """
    Fetches archived hourly/5-minute ASOS surface ceilometer, visibility, temperature,
    and RH observations nearest to `(lat, lon)` at `target_utc` from the Iowa
    Environmental Mesonet (`mesonet.agron.iastate.edu`) ASOS archive.

    When `causal_only=True` (default), strictly requires `obs_dt <= target_utc` so no
    post-target observation leaks into hindcasts or nowcasts.
    """
    if target_utc.tzinfo is None:
        target_utc = target_utc.replace(tzinfo=dt.timezone.utc)
    else:
        target_utc = target_utc.astimezone(dt.timezone.utc)

    candidates = sorted(
        (
            (_haversine_km(lat, lon, slat, slon), sid, sname, slat, slon, selev)
            for sid, sname, slat, slon, selev in _ASOS_ARCHIVE_STATIONS
        ),
        key=lambda item: item[0],
    )
    candidates = [c for c in candidates if c[0] <= max_distance_km][:3]
    if not candidates:
        return None

    OBS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    day_start = (target_utc - dt.timedelta(hours=3)).date()
    day_end = (target_utc + dt.timedelta(hours=3)).date() + dt.timedelta(days=1)

    for dist_km, sid, sname, st_lat, st_lon, st_elev_m in candidates:
        mode_tag = "causal" if causal_only else "centered"
        # Bucket cache key by hour so queries a few minutes apart reuse the downloaded 2-day ASOS CSV
        cache_file = (
            OBS_CACHE_DIR
            / f"asos_v5_hist_{mode_tag}_{sid}_{target_utc.strftime('%Y%m%d_%H')}.json"
        )
        if cache_file.exists():
            try:
                return json.loads(cache_file.read_text(encoding="utf-8"))
            except Exception:
                pass

        url = (
            "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
            f"?station={sid}&data=tmpf&data=dwpf&data=relh&data=vsby"
            f"&data=sknt&data=drct&data=alti"
            f"&data=skyc1&data=skyc2&data=skyc3&data=skyc4"
            f"&data=skyl1&data=skyl2&data=skyl3&data=skyl4"
            f"&year1={day_start.year}&month1={day_start.month}&day1={day_start.day}"
            f"&year2={day_end.year}&month2={day_end.month}&day2={day_end.day}"
            "&tz=Etc%2FUTC&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no"
        )
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                csv_text = resp.read().decode("utf-8", errors="ignore")
        except Exception:
            continue

        lines = [ln.strip() for ln in csv_text.splitlines() if ln.strip() and not ln.startswith("#")]
        if len(lines) < 2:
            continue
        headers = lines[0].split(",")
        best_row: dict[str, str] | None = None
        best_dt: dt.datetime | None = None
        best_abs_s = 1e12

        max_allowed_dt = (
            target_utc
            if causal_only
            else (target_utc + dt.timedelta(minutes=8))
        )
        for ln in lines[1:]:
            parts = ln.split(",")
            if len(parts) != len(headers):
                continue
            row = dict(zip(headers, parts))
            valid_str = row.get("valid", "")
            try:
                obs_dt = dt.datetime.strptime(valid_str, "%Y-%m-%d %H:%M").replace(
                    tzinfo=dt.timezone.utc
                )
            except ValueError:
                continue
            if obs_dt > max_allowed_dt:
                continue
            diff_s = abs((obs_dt - target_utc).total_seconds())
            # Prefer rows that actually include sky cover or temperature within +/- 75 min
            has_sky = row.get("skyc1", "M") != "M"
            score_s = diff_s - (300.0 if has_sky else 0.0)
            if diff_s <= 5400.0 and score_s < best_abs_s:
                best_abs_s = score_s
                best_row = row
                best_dt = obs_dt

        if best_row is None or best_dt is None:
            continue

        def _fval(key: str) -> float | None:
            raw = best_row.get(key, "M") if best_row else "M"
            if raw in ("M", "T", "", None):
                return None
            try:
                return float(raw)
            except ValueError:
                return None

        tmpf = _fval("tmpf")
        dwpf = _fval("dwpf")
        temp_c = ((tmpf - 32.0) * 5.0 / 9.0) if tmpf is not None else None
        dew_c = ((dwpf - 32.0) * 5.0 / 9.0) if dwpf is not None else None
        rh_pct = _fval("relh")
        vsby_mi = _fval("vsby")
        vis_m = (vsby_mi * 1609.344) if vsby_mi is not None else None
        sknt = _fval("sknt")
        wind_ms = (sknt * 0.514444) if sknt is not None else None
        wind_dir = _fval("drct")
        alti_inhg = _fval("alti")
        pressure_hpa = (alti_inhg * 33.8639) if alti_inhg is not None else None

        parsed_layers: list[dict[str, Any]] = []
        fog_frac = 0.0
        low_frac = 0.0
        mid_frac = 0.0
        high_frac = 0.0
        lowest_ceiling_asl_m: float | None = None
        fog_base_asl_m: float | None = None

        for idx_l in (1, 2, 3, 4):
            amt = (best_row.get(f"skyc{idx_l}", "M") or "M").strip().upper()
            if amt in ("M", ""):
                continue
            frac = _CLOUD_AMOUNT_FRACTION.get(amt, 0.0)
            skyl_ft = _fval(f"skyl{idx_l}")
            base_agl_m = (skyl_ft * 0.3048) if skyl_ft is not None else None
            base_asl_m = (st_elev_m + base_agl_m) if base_agl_m is not None else None
            parsed_layers.append(
                {
                    "amount": amt,
                    "cloud_fraction": frac,
                    "base_agl_m": round(base_agl_m, 1) if base_agl_m is not None else None,
                    "base_asl_m": round(base_asl_m, 1) if base_asl_m is not None else None,
                }
            )
            if frac >= 0.65 and base_asl_m is not None:
                if lowest_ceiling_asl_m is None or base_asl_m < lowest_ceiling_asl_m:
                    lowest_ceiling_asl_m = base_asl_m
            if amt == "VV":
                fog_frac = 1.0
                low_frac = max(low_frac, 1.0)
                if base_asl_m is not None and (fog_base_asl_m is None or base_asl_m < fog_base_asl_m):
                    fog_base_asl_m = base_asl_m
            elif base_agl_m is not None:
                if base_agl_m < 650.0:
                    fog_frac = max(fog_frac, frac)
                    low_frac = max(low_frac, frac)
                    # Harmonize with live NWS parser: require SCT/BKN/OVC (frac >= 0.35), not FEW
                    if frac >= 0.35 and base_asl_m is not None and (
                        fog_base_asl_m is None or base_asl_m < fog_base_asl_m
                    ):
                        fog_base_asl_m = base_asl_m
                elif base_agl_m < 2200.0:
                    low_frac = max(low_frac, frac)
                elif base_agl_m < 6200.0:
                    mid_frac = max(mid_frac, frac)
                else:
                    high_frac = max(high_frac, frac)

        if vsby_mi is not None and vsby_mi < 2.5 and (rh_pct is None or rh_pct >= 86.0):
            vis_fog = min(1.0, max(0.35, (2.5 - vsby_mi) / 2.2))
            fog_frac = max(fog_frac, vis_fog)
            low_frac = max(low_frac, vis_fog)
            if fog_base_asl_m is None:
                fog_base_asl_m = round(st_elev_m + 35.0, 1)

        lcl_asl_m: float | None = None
        if temp_c is not None and dew_c is not None:
            lcl_asl_m = round(st_elev_m + max(40.0, 125.0 * max(0.0, temp_c - dew_c)), 1)

        aod_proxy = _compute_koschmieder_aod_proxy(vis_m, rh_pct)

        result: dict[str, Any] = {
            "station_id": f"K{sid}" if len(sid) == 3 else sid,
            "station_name": sname,
            "station_lat": round(st_lat, 4),
            "station_lon": round(st_lon, 4),
            "station_elevation_m": round(st_elev_m, 1),
            "distance_km": round(dist_km, 1),
            "timestamp_utc": best_dt.isoformat(),
            "age_minutes": round(abs((target_utc - best_dt).total_seconds()) / 60.0, 1),
            "text_description": "Archived ASOS Laser Ceilometer (IEM)",
            "temp_c": round(temp_c, 2) if temp_c is not None else None,
            "dewpoint_c": round(dew_c, 2) if dew_c is not None else None,
            "rh_pct": round(rh_pct, 1) if rh_pct is not None else None,
            "visibility_m": round(vis_m, 0) if vis_m is not None else None,
            "visibility_miles": round(vsby_mi, 2) if vsby_mi is not None else None,
            "wind_speed_ms": round(wind_ms, 2) if wind_ms is not None else None,
            "wind_dir_deg": round(wind_dir, 0) if wind_dir is not None else None,
            "pressure_hpa": round(pressure_hpa, 1) if pressure_hpa is not None else None,
            "lcl_asl_m": lcl_asl_m,
            "fog_base_asl_m": round(fog_base_asl_m, 1) if fog_base_asl_m is not None else None,
            "lowest_ceiling_asl_m": round(lowest_ceiling_asl_m, 1)
            if lowest_ceiling_asl_m is not None
            else None,
            "fog_cloud_fraction": round(fog_frac, 3),
            "low_cloud_fraction": round(low_frac, 3),
            "mid_cloud_fraction": round(mid_frac, 3),
            "high_cloud_fraction": round(high_frac, 3),
            "aod_550nm_proxy": aod_proxy,
            "cloud_layers": parsed_layers,
        }
        try:
            _atomic_write_text(cache_file, json.dumps(result))
        except Exception:
            pass
        return result

    return None


def _parse_nws_cloud_layers(
    raw_layers: list[dict[str, Any]],
    st_elev_m: float,
) -> tuple[list[dict[str, Any]], float, float, float, float, float | None, float | None]:
    """
    Parses NWS `cloudLayers` objects into `(parsed_layers, fog_frac, low_frac, mid_frac,
    high_frac, fog_base_asl_m, lowest_ceiling_asl_m)`.
    Handles `VV` (vertical visibility / indefinite ceiling in dense fog, including `VV///`
    where `base` is `None`) BEFORE the `base_agl_m is None` guard.
    """
    parsed_layers: list[dict[str, Any]] = []
    fog_frac = 0.0
    low_frac = 0.0
    mid_frac = 0.0
    high_frac = 0.0
    fog_base_asl_m: float | None = None
    lowest_ceiling_asl_m: float | None = None

    for cl in raw_layers:
        amt = str(cl.get("amount") or "").upper().strip()
        frac = _CLOUD_AMOUNT_FRACTION.get(amt, 0.0)
        base_agl_m = _extract_val(cl.get("base"))
        base_asl_m = (st_elev_m + base_agl_m) if base_agl_m is not None else None
        parsed_layers.append(
            {
                "amount": amt,
                "cloud_fraction": frac,
                "base_agl_m": base_agl_m,
                "base_asl_m": round(base_asl_m, 1) if base_asl_m is not None else None,
            }
        )
        if frac >= 0.65 and base_asl_m is not None:
            if lowest_ceiling_asl_m is None or base_asl_m < lowest_ceiling_asl_m:
                lowest_ceiling_asl_m = base_asl_m

        if amt == "VV":
            fog_frac = 1.0
            low_frac = max(low_frac, 1.0)
            eff_fog_base = base_asl_m if base_asl_m is not None else (st_elev_m + 15.0)
            if fog_base_asl_m is None or eff_fog_base < fog_base_asl_m:
                fog_base_asl_m = eff_fog_base
            if lowest_ceiling_asl_m is None or eff_fog_base < lowest_ceiling_asl_m:
                lowest_ceiling_asl_m = eff_fog_base
        elif base_agl_m is None:
            if amt in ("CLR", "SKC"):
                pass
        elif base_agl_m < 650.0:
            fog_frac = max(fog_frac, frac)
            low_frac = max(low_frac, frac)
            if frac >= 0.35 and base_asl_m is not None:
                if fog_base_asl_m is None or base_asl_m < fog_base_asl_m:
                    fog_base_asl_m = base_asl_m
        elif base_agl_m < 2200.0:
            low_frac = max(low_frac, frac)
        elif base_agl_m < 6200.0:
            mid_frac = max(mid_frac, frac)
        else:
            high_frac = max(high_frac, frac)

    return (
        parsed_layers,
        fog_frac,
        low_frac,
        mid_frac,
        high_frac,
        fog_base_asl_m,
        lowest_ceiling_asl_m,
    )


_RAW_METAR_SKY_RE = re.compile(
    r"\b(FEW|SCT|BKN|OVC|VV)(\d{3}|///)(?:CB|TCU)?\b|\b(CLR|SKC|NCD|NSC|CAVOK)\b"
)
_RAW_METAR_WX_FOG_RE = re.compile(r"\b(?:[-+]|VC)?(?:MI|PR|BC|DR|BL|SH|TS|FZ)?(FG|BR|DZ|RA)\b")


def _parse_raw_metar_clouds(raw_message: str) -> tuple[list[dict[str, Any]], set[str]]:
    """
    Fallback parser for raw METAR strings when `api.weather.gov` omits `cloudLayers`.
    Only inspects the main METAR body (before `RMK`) so remark groups don't pollute sky layers.
    Returns `(synthetic_nws_cloud_layers, wx_codes)`.
    """
    if not raw_message:
        return [], set()
    body = raw_message.split(" RMK", 1)[0].strip().upper()
    layers: list[dict[str, Any]] = []
    for m in _RAW_METAR_SKY_RE.finditer(body):
        if m.group(3):
            tok = m.group(3)
            amt = "CLR" if tok in ("CLR", "SKC", "NCD", "NSC", "CAVOK") else tok
            layers.append({"amount": amt, "base": {"value": None}})
        else:
            amt = m.group(1)
            h_tok = m.group(2)
            base_m = (int(h_tok) * 100.0 * 0.3048) if (h_tok and h_tok.isdigit()) else None
            layers.append({"amount": amt, "base": {"value": base_m}})
    wx_codes = {m.group(1) for m in _RAW_METAR_WX_FOG_RE.finditer(body) if m.group(1)}
    return layers, wx_codes


def _build_nws_obs_record(
    op: dict[str, Any],
    props: dict[str, Any],
    sid: str,
    st_lat: float,
    st_lon: float,
    st_elev_m: float,
    dist_km: float,
    now_utc: dt.datetime,
    max_age_min: float | None = 180.0,
) -> dict[str, Any] | None:
    ts_str = op.get("timestamp")
    if not ts_str:
        return None
    try:
        obs_dt = dt.datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    except ValueError:
        return None

    age_min = (now_utc - obs_dt).total_seconds() / 60.0
    if max_age_min is not None and age_min > max_age_min:
        return None

    temp_c = _extract_val(op.get("temperature"))
    dew_c = _extract_val(op.get("dewpoint"))
    rh_pct = _extract_val(op.get("relativeHumidity"))
    vis_m = _extract_val(op.get("visibility"))
    wind_dir = _extract_val(op.get("windDirection"))
    wind_val = _extract_val(op.get("windSpeed"))
    wind_unit = ((op.get("windSpeed") or {}).get("unitCode") or "").lower()
    if wind_val is not None:
        if "km_h" in wind_unit or "km/h" in wind_unit:
            wind_ms = wind_val / 3.6
        elif "kt" in wind_unit or "knot" in wind_unit:
            wind_ms = wind_val * 0.514444
        else:
            wind_ms = wind_val
    else:
        wind_ms = None

    baro_pa = _extract_val(op.get("barometricPressure")) or _extract_val(
        op.get("seaLevelPressure")
    )
    pressure_hpa = (baro_pa / 100.0) if (baro_pa and baro_pa > 20000.0) else None

    # Parse ceilometer cloud layers, falling back to raw METAR sky tokens when NWS omits cloudLayers
    raw_layers = op.get("cloudLayers") or []
    raw_msg = str(op.get("rawMessage") or "")
    raw_metar_layers, wx_codes = _parse_raw_metar_clouds(raw_msg)
    if not raw_layers and raw_metar_layers:
        raw_layers = raw_metar_layers

    (
        parsed_layers,
        fog_frac,
        low_frac,
        mid_frac,
        high_frac,
        fog_base_asl_m,
        lowest_ceiling_asl_m,
    ) = _parse_nws_cloud_layers(raw_layers, st_elev_m)

    if temp_c is None and vis_m is None and not parsed_layers:
        return None

    if rh_pct is None and temp_c is not None and dew_c is not None:
        es = 6.112 * math.exp((17.67 * temp_c) / (temp_c + 243.5))
        e = 6.112 * math.exp((17.67 * dew_c) / (dew_c + 243.5))
        rh_pct = max(2.0, min(100.0, 100.0 * e / max(0.01, es)))

    lcl_asl_m: float | None = None
    if temp_c is not None and dew_c is not None:
        lcl_agl_m = max(40.0, 125.0 * max(0.0, temp_c - dew_c))
        lcl_asl_m = round(st_elev_m + lcl_agl_m, 1)

    vis_miles = round(vis_m / 1609.344, 2) if vis_m is not None else None
    if vis_miles is not None and vis_miles < 2.5 and (rh_pct is None or rh_pct >= 86.0):
        vis_fog = min(1.0, max(0.35, (2.5 - vis_miles) / 2.2))
        fog_frac = max(fog_frac, vis_fog)
        low_frac = max(low_frac, vis_fog)
        if fog_base_asl_m is None:
            fog_base_asl_m = round(st_elev_m + 35.0, 1)

    if "FG" in wx_codes:
        fog_frac = max(fog_frac, 0.92)
        low_frac = max(low_frac, 0.95)
        if fog_base_asl_m is None:
            fog_base_asl_m = round(st_elev_m + 30.0, 1)
    elif "BR" in wx_codes or "DZ" in wx_codes:
        fog_frac = max(fog_frac, 0.60)
        low_frac = max(low_frac, 0.72)

    aod_proxy = _compute_koschmieder_aod_proxy(vis_m, rh_pct)

    return {
        "station_id": sid,
        "station_name": props.get("name") or sid,
        "station_lat": round(st_lat, 4),
        "station_lon": round(st_lon, 4),
        "station_elevation_m": round(st_elev_m, 1),
        "distance_km": round(dist_km, 1),
        "timestamp_utc": obs_dt.isoformat(),
        "age_minutes": round(max(0.0, age_min), 1),
        "text_description": op.get("textDescription") or "",
        "temp_c": round(temp_c, 2) if temp_c is not None else None,
        "dewpoint_c": round(dew_c, 2) if dew_c is not None else None,
        "rh_pct": round(rh_pct, 1) if rh_pct is not None else None,
        "visibility_m": round(vis_m, 0) if vis_m is not None else None,
        "visibility_miles": vis_miles,
        "wind_speed_ms": round(wind_ms, 2) if wind_ms is not None else None,
        "wind_dir_deg": round(wind_dir, 0) if wind_dir is not None else None,
        "pressure_hpa": round(pressure_hpa, 1) if pressure_hpa is not None else None,
        "lcl_asl_m": lcl_asl_m,
        "fog_base_asl_m": round(fog_base_asl_m, 1) if fog_base_asl_m is not None else None,
        "lowest_ceiling_asl_m": round(lowest_ceiling_asl_m, 1)
        if lowest_ceiling_asl_m is not None
        else None,
        "fog_cloud_fraction": round(fog_frac, 3),
        "low_cloud_fraction": round(low_frac, 3),
        "mid_cloud_fraction": round(mid_frac, 3),
        "high_cloud_fraction": round(high_frac, 3),
        "aod_550nm_proxy": aod_proxy,
        "cloud_layers": parsed_layers,
    }


def _is_icao_metar_station(sid: str) -> bool:
    """True for 4-letter ICAO airport ASOS/AWOS stations (e.g. KSFO, KOAK, KHAF, KDVO) with ceilometers."""
    s = (sid or "").strip().upper()
    return len(s) == 4 and s.isalpha() and s[0] in ("K", "P", "C", "T")


def _prioritize_asos_station_features(
    features: list[dict[str, Any]],
    lat: float,
    lon: float,
    max_distance_km: float,
    limit: int = 6,
) -> list[tuple[dict[str, Any], float]]:
    """
    Filters NWS observationStations features within `max_distance_km` and ranks 4-letter ICAO
    ASOS/METAR airport stations ahead of 5-char RAWS/mesonet/buoy sensors (which lack ceilometers).
    """
    ranked: list[tuple[int, float, dict[str, Any]]] = []
    for feat in features[:18]:
        props = feat.get("properties") or {}
        sid = props.get("stationIdentifier")
        if not sid:
            continue
        coords = (feat.get("geometry") or {}).get("coordinates") or [lon, lat]
        st_lon, st_lat = float(coords[0]), float(coords[1])
        dist_km = _haversine_km(lat, lon, st_lat, st_lon)
        if dist_km > max_distance_km:
            continue
        tier = 0 if _is_icao_metar_station(sid) else 1
        ranked.append((tier, dist_km, feat))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [(feat, dist_km) for _, dist_km, feat in ranked[:limit]]


def fetch_nearest_station_observation(
    lat: float,
    lon: float,
    max_distance_km: float = 85.0,
    target_utc: dt.datetime | None = None,
) -> dict[str, Any] | None:
    """
    Queries `api.weather.gov` for the closest reporting METAR/RAWS station within
    `max_distance_km` when live (`target_utc is None`), or queries the IEM ASOS
    historical archive when `target_utc` is more than 2.5 hours in the past.
    """
    if target_utc is not None:
        now_u = dt.datetime.now(dt.timezone.utc)
        t_u = (
            target_utc.replace(tzinfo=dt.timezone.utc)
            if target_utc.tzinfo is None
            else target_utc.astimezone(dt.timezone.utc)
        )
        if (now_u - t_u).total_seconds() > 9000.0:
            return fetch_historical_asos_observation(
                lat, lon, t_u, max_distance_km=max(max_distance_km, 115.0)
            )

    # Quick CONUS / Alaska / Hawaii bounding check for api.weather.gov
    if not (18.0 <= lat <= 72.0 and -170.0 <= lon <= -64.0):
        return None

    cache_key = f"nws_v3:{lat:.2f}:{lon:.2f}"
    now_mono = time.monotonic()
    cached_mem = _mem_cache_get(cache_key, now_mono)
    if cached_mem is not None:
        return cached_mem

    OBS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    disk_file = OBS_CACHE_DIR / f"obs_v3_{lat:.2f}_{lon:.2f}.json"
    if disk_file.exists():
        age_s = time.time() - disk_file.stat().st_mtime
        if age_s < _MEM_TTL_SECONDS:
            try:
                cached = json.loads(disk_file.read_text(encoding="utf-8"))
                _mem_cache_put(cache_key, now_mono, cached)
                return cached
            except Exception:
                pass

    try:
        pts = _get_json(f"https://api.weather.gov/points/{lat:.4f},{lon:.4f}", timeout=5.0)
        stations_url = pts.get("properties", {}).get("observationStations")
        if not stations_url:
            return None

        st_collection = _get_json(stations_url, timeout=5.0)
        features = st_collection.get("features") or []
        now_utc = dt.datetime.now(dt.timezone.utc)

        # Rank 4-letter ICAO ASOS/METAR airport stations ahead of closer temp-only RAWS/buoy sensors
        fallback_result: dict[str, Any] | None = None
        fallback_rank: tuple[int, float] = (-1, 1e9)

        for feat, dist_km in _prioritize_asos_station_features(features, lat, lon, max_distance_km, limit=6):
            props = feat.get("properties") or {}
            sid = props.get("stationIdentifier")
            if not sid:
                continue
            coords = (feat.get("geometry") or {}).get("coordinates") or [lon, lat]
            st_lon, st_lat = float(coords[0]), float(coords[1])
            st_elev_m = _extract_val(props.get("elevation")) or 0.0
            try:
                obs_doc = _get_json(
                    f"https://api.weather.gov/stations/{sid}/observations/latest",
                    timeout=4.5,
                )
            except Exception:
                continue

            op = obs_doc.get("properties") or {}
            result = _build_nws_obs_record(
                op, props, sid, st_lat, st_lon, st_elev_m, dist_km, now_utc, max_age_min=180.0
            )
            if result is None:
                continue

            has_ceil = bool(result.get("cloud_layers"))
            has_vis = result.get("visibility_m") is not None
            # Immediately accept the nearest station if it reports ceilometer/cloud layers + visibility
            if has_ceil and has_vis:
                _mem_cache_put(cache_key, now_mono, result)
                try:
                    _atomic_write_text(disk_file, json.dumps(result))
                except Exception:
                    pass
                return result

            # Otherwise rank quality tier (ceilometer > visibility > temp-only) and keep best fallback
            tier = 2 if has_ceil else (1 if has_vis else 0)
            cand_rank = (tier, -dist_km)
            if cand_rank > fallback_rank:
                fallback_rank = cand_rank
                fallback_result = result

        if fallback_result is not None:
            _mem_cache_put(cache_key, now_mono, fallback_result)
            try:
                _atomic_write_text(disk_file, json.dumps(fallback_result))
            except Exception:
                pass
            return fallback_result
    except Exception:
        return None

    return None


def fetch_today_hourly_station_observations(
    lat: float,
    lon: float,
    req_date: dt.date,
    tz_name: str,
    max_distance_km: float = 65.0,
) -> dict[int, dict[str, Any]]:
    """
    Fetches today's elapsed hourly METAR/ASOS observations (`00:00` local through now)
    from `api.weather.gov` so scrubbing back to earlier hours of today (e.g. 8am/9am
    morning marine stratus gloom when it is 10:30am) reflects real observed ceilometer
    and visibility conditions rather than un-assimilated NWP forecasts.

    Returns `{local_hour_int: obs_dict}` with `rawMessage` sky-layer fallback enabled.
    """
    if not (18.0 <= lat <= 72.0 and -170.0 <= lon <= -64.0):
        return {}

    try:
        tz_obj = ZoneInfo(tz_name)
    except Exception:
        tz_obj = dt.timezone.utc

    now_utc = dt.datetime.now(dt.timezone.utc)
    today_local = now_utc.astimezone(tz_obj).date()
    if req_date != today_local:
        return {}

    cache_key = f"nws_today_hr_v2:{lat:.2f}:{lon:.2f}:{req_date.isoformat()}"
    now_mono = time.monotonic()
    cached_mem = _mem_cache_get(cache_key, now_mono)
    if cached_mem is not None:
        return {int(k): v for k, v in cached_mem.items()}

    OBS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    disk_file = OBS_CACHE_DIR / f"obs_today_hr_v2_{lat:.2f}_{lon:.2f}_{req_date.isoformat()}.json"
    if disk_file.exists():
        age_s = time.time() - disk_file.stat().st_mtime
        if age_s < _MEM_TTL_SECONDS:
            try:
                cached = json.loads(disk_file.read_text(encoding="utf-8"))
                _mem_cache_put(cache_key, now_mono, cached)
                return {int(k): v for k, v in cached.items()}
            except Exception:
                pass

    day_start_local = dt.datetime(req_date.year, req_date.month, req_date.day, 0, 0, tzinfo=tz_obj)
    start_utc = (day_start_local - dt.timedelta(minutes=45)).astimezone(dt.timezone.utc)
    start_iso = start_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        pts = _get_json(f"https://api.weather.gov/points/{lat:.4f},{lon:.4f}", timeout=5.0)
        stations_url = pts.get("properties", {}).get("observationStations")
        if not stations_url:
            return {}

        st_collection = _get_json(stations_url, timeout=5.0)
        features = st_collection.get("features") or []

        best_hourly: dict[int, dict[str, Any]] = {}
        best_rank: tuple[int, int, float] = (-1, -1, -1e9)

        for feat, dist_km in _prioritize_asos_station_features(features, lat, lon, max_distance_km, limit=6):
            props = feat.get("properties") or {}
            sid = props.get("stationIdentifier")
            if not sid:
                continue
            coords = (feat.get("geometry") or {}).get("coordinates") or [lon, lat]
            st_lon, st_lat = float(coords[0]), float(coords[1])
            st_elev_m = _extract_val(props.get("elevation")) or 0.0

            try:
                obs_col = _get_json(
                    f"https://api.weather.gov/stations/{sid}/observations?start={start_iso}&limit=160",
                    timeout=5.5,
                )
            except Exception:
                continue

            obs_feats = obs_col.get("features") or []
            if not obs_feats:
                continue

            # Bucket observations by local hour, preferring entries with sky/ceilometer layers closest to :30
            hr_picks: dict[int, tuple[float, dict[str, Any]]] = {}
            for of in obs_feats:
                op = of.get("properties") or {}
                rec = _build_nws_obs_record(
                    op, props, sid, st_lat, st_lon, st_elev_m, dist_km, now_utc, max_age_min=None
                )
                if rec is None:
                    continue
                try:
                    odt = dt.datetime.fromisoformat(rec["timestamp_utc"].replace("Z", "+00:00"))
                except ValueError:
                    continue
                loc_dt = odt.astimezone(tz_obj)
                if loc_dt.date() != req_date:
                    continue
                hr = loc_dt.hour
                # Score closeness to hr:30, strongly favoring records with explicit sky/ceilometer tokens
                dist_min = abs((loc_dt.minute + loc_dt.second / 60.0) - 30.0)
                has_sky = bool(rec.get("cloud_layers"))
                has_vis = rec.get("visibility_m") is not None
                score = dist_min - (120.0 if has_sky else 0.0) - (20.0 if has_vis else 0.0)
                prev = hr_picks.get(hr)
                if prev is None or score < prev[0]:
                    hr_picks[hr] = (score, rec)

            if not hr_picks:
                continue

            hourly_map = {h: v[1] for h, v in hr_picks.items()}
            sky_hrs = sum(1 for v in hourly_map.values() if v.get("cloud_layers"))
            total_hrs = len(hourly_map)
            cand_rank = (sky_hrs, total_hrs, -dist_km)
            if cand_rank > best_rank:
                best_rank = cand_rank
                best_hourly = hourly_map
            # Stop early if a close station (<= 25 km) has strong ceilometer coverage across elapsed hours
            if dist_km <= 25.0 and sky_hrs >= max(3, now_utc.astimezone(tz_obj).hour - 2):
                break

        if best_hourly:
            wire_cache = {str(k): v for k, v in best_hourly.items()}
            _mem_cache_put(cache_key, now_mono, wire_cache)
            try:
                _atomic_write_text(disk_file, json.dumps(wire_cache))
            except Exception:
                pass
            return best_hourly
    except Exception:
        return {}

    return {}

