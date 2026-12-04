//! NOAA / IGRA / UWYO Upper-Air Radiosonde (RAOB) Sounding Client (`raob.rs`).
//!
//! Direct ground-truth measurement of boundary-layer marine inversions (`inversion_base_asl_m`,
//! `inversion_top_asl_m`, `inversion_strength_k`) and mid/upper tropospheric steering winds
//! (`700/500/300 hPa`) from the US NWS radiosonde network (CONUS + Alaska + Hawaii — Public Domain).
//!
//! Mirrors the audited safety rules from `planner/weather/raob_sounding.py`:
//! - Full CONUS + AK + HI network with coastal/mountain-barrier awareness (never crosses the Sierra
//!   or Cascades to match a coastal site with an inland desert sounding).
//! - Operational 60-minute causality lag (00Z available >= 01:00Z, 12Z available >= 13:00Z).
//! - Shallow surface-skin radiative inversion filter (`agl_base < 35 m && strength_k < 2.2 K`).
//! - Never fabricates missing dewpoints (`Option<f32>` preserved cleanly).

use crate::cache;
use chrono::{DateTime, Duration, TimeZone, Timelike, Utc};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy)]
pub struct RaobStation {
    pub id: &'static str,
    pub wmo_id: &'static str,
    pub name: &'static str,
    pub lat: f64,
    pub lon: f64,
    pub elev_m: f32,
    pub is_coastal: bool,
}

/// Comprehensive CONUS + Alaska + Hawaii NWS radiosonde network.
pub const RAOB_STATIONS: &[RaobStation] = &[
    // Pacific Coast & West
    RaobStation { id: "KOAK", wmo_id: "72493", name: "Oakland, CA", lat: 37.73, lon: -122.22, elev_m: 3.0, is_coastal: true },
    RaobStation { id: "KVBG", wmo_id: "72393", name: "Vandenberg, CA", lat: 34.75, lon: -120.57, elev_m: 100.0, is_coastal: true },
    RaobStation { id: "KNKX", wmo_id: "72293", name: "San Diego Miramar, CA", lat: 32.85, lon: -117.12, elev_m: 134.0, is_coastal: true },
    RaobStation { id: "KMFR", wmo_id: "72597", name: "Medford, OR", lat: 42.37, lon: -122.87, elev_m: 405.0, is_coastal: false },
    RaobStation { id: "KSLE", wmo_id: "72694", name: "Salem, OR", lat: 44.91, lon: -123.00, elev_m: 61.0, is_coastal: true },
    RaobStation { id: "KUIL", wmo_id: "72797", name: "Quillayute, WA", lat: 47.95, lon: -124.55, elev_m: 62.0, is_coastal: true },
    RaobStation { id: "KOTX", wmo_id: "72786", name: "Spokane, WA", lat: 47.68, lon: -117.63, elev_m: 728.0, is_coastal: false },
    // Sierra / Intermountain / Rockies / Southwest
    RaobStation { id: "KREV", wmo_id: "72489", name: "Reno, NV", lat: 39.57, lon: -119.80, elev_m: 1515.0, is_coastal: false },
    RaobStation { id: "KVEF", wmo_id: "72388", name: "Las Vegas, NV", lat: 36.05, lon: -115.18, elev_m: 697.0, is_coastal: false },
    RaobStation { id: "KLKN", wmo_id: "72582", name: "Elko, NV", lat: 40.87, lon: -115.73, elev_m: 1608.0, is_coastal: false },
    RaobStation { id: "KBOI", wmo_id: "72681", name: "Boise, ID", lat: 43.57, lon: -116.22, elev_m: 874.0, is_coastal: false },
    RaobStation { id: "KTFX", wmo_id: "72776", name: "Great Falls, MT", lat: 47.46, lon: -111.38, elev_m: 1130.0, is_coastal: false },
    RaobStation { id: "KSLC", wmo_id: "72572", name: "Salt Lake City, UT", lat: 40.77, lon: -111.97, elev_m: 1289.0, is_coastal: false },
    RaobStation { id: "KRIW", wmo_id: "72672", name: "Riverton, WY", lat: 43.06, lon: -108.48, elev_m: 1688.0, is_coastal: false },
    RaobStation { id: "KGJT", wmo_id: "72476", name: "Grand Junction, CO", lat: 39.12, lon: -108.53, elev_m: 1472.0, is_coastal: false },
    RaobStation { id: "KDNR", wmo_id: "72469", name: "Denver, CO", lat: 39.77, lon: -104.88, elev_m: 1611.0, is_coastal: false },
    RaobStation { id: "KFGZ", wmo_id: "72376", name: "Flagstaff, AZ", lat: 35.23, lon: -111.82, elev_m: 2179.0, is_coastal: false },
    RaobStation { id: "KTWC", wmo_id: "72274", name: "Tucson, AZ", lat: 32.23, lon: -110.95, elev_m: 751.0, is_coastal: false },
    RaobStation { id: "KABQ", wmo_id: "72365", name: "Albuquerque, NM", lat: 35.04, lon: -106.62, elev_m: 1619.0, is_coastal: false },
    // Plains / Midwest / East / Appalachia
    RaobStation { id: "KRAP", wmo_id: "72662", name: "Rapid City, SD", lat: 44.07, lon: -103.21, elev_m: 1030.0, is_coastal: false },
    RaobStation { id: "KMPX", wmo_id: "72649", name: "Chanhassen, MN", lat: 44.85, lon: -93.56, elev_m: 287.0, is_coastal: false },
    RaobStation { id: "KDDC", wmo_id: "72451", name: "Dodge City, KS", lat: 37.77, lon: -99.97, elev_m: 790.0, is_coastal: false },
    RaobStation { id: "KOUN", wmo_id: "72357", name: "Norman, OK", lat: 35.18, lon: -97.44, elev_m: 345.0, is_coastal: false },
    RaobStation { id: "KBNA", wmo_id: "72327", name: "Nashville, TN", lat: 36.25, lon: -86.56, elev_m: 180.0, is_coastal: false },
    RaobStation { id: "KRNK", wmo_id: "72318", name: "Blacksburg, VA", lat: 37.20, lon: -80.41, elev_m: 648.0, is_coastal: false },
    RaobStation { id: "KGSO", wmo_id: "72317", name: "Greensboro, NC", lat: 36.08, lon: -79.95, elev_m: 277.0, is_coastal: false },
    RaobStation { id: "KIAD", wmo_id: "72403", name: "Sterling, VA", lat: 38.98, lon: -77.49, elev_m: 85.0, is_coastal: false },
    RaobStation { id: "KOKX", wmo_id: "72501", name: "Upton, NY", lat: 40.87, lon: -72.86, elev_m: 20.0, is_coastal: true },
    RaobStation { id: "KALY", wmo_id: "72518", name: "Albany, NY", lat: 42.69, lon: -73.83, elev_m: 96.0, is_coastal: false },
    RaobStation { id: "KGYX", wmo_id: "74389", name: "Gray, ME", lat: 43.89, lon: -70.26, elev_m: 125.0, is_coastal: true },
    RaobStation { id: "KCAR", wmo_id: "72712", name: "Caribou, ME", lat: 46.87, lon: -68.01, elev_m: 191.0, is_coastal: false },
    RaobStation { id: "KCHH", wmo_id: "74494", name: "Chatham, MA", lat: 41.66, lon: -69.96, elev_m: 16.0, is_coastal: true },
    RaobStation { id: "KMFL", wmo_id: "72202", name: "Miami, FL", lat: 25.75, lon: -80.38, elev_m: 4.0, is_coastal: true },
    // Alaska & Hawaii
    RaobStation { id: "PANC", wmo_id: "70273", name: "Anchorage, AK", lat: 61.17, lon: -150.02, elev_m: 40.0, is_coastal: true },
    RaobStation { id: "PAFA", wmo_id: "70261", name: "Fairbanks, AK", lat: 64.81, lon: -147.86, elev_m: 135.0, is_coastal: false },
    RaobStation { id: "PANT", wmo_id: "70398", name: "Annette Island, AK", lat: 55.04, lon: -131.57, elev_m: 37.0, is_coastal: true },
    RaobStation { id: "PHLI", wmo_id: "91165", name: "Lihue, HI", lat: 21.98, lon: -159.35, elev_m: 36.0, is_coastal: true },
    RaobStation { id: "PHTO", wmo_id: "91285", name: "Hilo, HI", lat: 19.72, lon: -155.07, elev_m: 11.0, is_coastal: true },
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaobLevel {
    pub pressure_hpa: f32,
    pub alt_asl_m: f32,
    pub temp_c: f32,
    pub dewpoint_c: Option<f32>,
    pub wind_east_ms: Option<f32>,
    pub wind_north_ms: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaobSounding {
    pub station_id: String,
    pub station_name: String,
    pub distance_km: f32,
    pub station_elev_m: f32,
    pub valid_utc: String,
    pub age_hours: f32,
    /// Measured marine / subsidence inversion base ASL (`m`), excluding shallow radiative skin layers.
    pub inversion_base_asl_m: Option<f32>,
    /// Measured marine / subsidence inversion top ASL (`m`).
    pub inversion_top_asl_m: Option<f32>,
    /// Measured inversion temperature rise (`K`).
    pub inversion_strength_k: f32,
    /// Measured 700 hPa / 500 hPa steering wind vector `(u_east_ms, v_north_ms)`.
    pub steering_wind_700_ms: Option<(f32, f32)>,
    pub steering_wind_500_ms: Option<(f32, f32)>,
    pub levels: Vec<RaobLevel>,
}

fn haversine_km(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let r = 6371.0;
    let dlat = (lat2 - lat1).to_radians();
    let dlon = (lon2 - lon1).to_radians();
    let a = (dlat * 0.5).sin().powi(2)
        + lat1.to_radians().cos() * lat2.to_radians().cos() * (dlon * 0.5).sin().powi(2);
    2.0 * r * a.clamp(0.0, 1.0).sqrt().asin()
}

/// Selects the best synoptic RAOB station within `max_km`, avoiding cross-barrier coastal/inland mismatches
/// (e.g., never assigning Reno `KREV` to Big Sur or Oakland `KOAK` to high inland Nevada).
pub fn select_best_raob_station(
    lat: f64,
    lon: f64,
    is_coastal_query: bool,
    max_km: f64,
) -> Option<(RaobStation, f64)> {
    let mut best: Option<(RaobStation, f64, f64)> = None;
    for &st in RAOB_STATIONS {
        let dist = haversine_km(lat, lon, st.lat, st.lon);
        if dist > max_km {
            continue;
        }
        // Penalize crossing a major coastal/mountain divide (e.g. Pacific coast vs Great Basin)
        let barrier_penalty = if is_coastal_query && !st.is_coastal {
            240.0
        } else if !is_coastal_query && st.is_coastal && lon > -120.5 && lon < -100.0 {
            220.0
        } else {
            0.0
        };
        let score = dist + barrier_penalty;
        if best.map(|(_, _, b)| score < b).unwrap_or(true) {
            best = Some((st, dist, score));
        }
    }
    best.and_then(|(st, dist, score)| {
        // Reject if only cross-barrier stations exist beyond 300 km effective distance
        if score <= max_km + 120.0 {
            Some((st, dist))
        } else {
            None
        }
    })
}

/// Returns the latest operationally available synoptic RAOB cycle (`00Z` or `12Z`) with a 60-minute
/// causality lag (`00Z` ready at `01:00Z`, `12Z` ready at `13:00Z`).
pub fn latest_available_raob_cycle(reference_utc: DateTime<Utc>) -> DateTime<Utc> {
    let ready = reference_utc - Duration::minutes(60);
    let cyc_h = if ready.hour() >= 12 { 12 } else { 0 };
    Utc.with_ymd_and_hms(
        ready.year(),
        ready.month(),
        ready.day(),
        cyc_h,
        0,
        0,
    )
    .single()
    .unwrap_or(ready)
}

use chrono::Datelike;

/// Extracts the strongest real boundary-layer/subsidence thermal inversion (`<= 4200 m ASL`),
/// filtering out shallow nighttime surface radiative skin inversions (`agl_base < 35 m && dT < 2.2 K`).
pub fn detect_inversion_from_levels(
    levels: &[RaobLevel],
    station_elev_m: f32,
) -> (Option<f32>, Option<f32>, f32) {
    if levels.len() < 3 {
        return (None, None, 0.0);
    }
    let mut best_base: Option<f32> = None;
    let mut best_top: Option<f32> = None;
    let mut best_dt = 0.0_f32;

    let mut i = 0usize;
    while i + 1 < levels.len() {
        let z0 = levels[i].alt_asl_m;
        if z0 > 4200.0 {
            break;
        }
        if levels[i + 1].temp_c > levels[i].temp_c {
            let base_z = z0;
            let base_t = levels[i].temp_c;
            let mut j = i + 1;
            let mut max_t = levels[j].temp_c;
            let mut top_z = levels[j].alt_asl_m;
            while j + 1 < levels.len()
                && levels[j + 1].alt_asl_m <= 4500.0
                && levels[j + 1].temp_c >= levels[j].temp_c - 0.15
            {
                j += 1;
                if levels[j].temp_c > max_t {
                    max_t = levels[j].temp_c;
                    top_z = levels[j].alt_asl_m;
                }
            }
            let dt = max_t - base_t;
            let agl_base = (base_z - station_elev_m).max(0.0);
            let is_shallow_skin = agl_base < 35.0 && dt < 2.2;
            if !is_shallow_skin && dt >= 0.8 && dt > best_dt {
                best_dt = dt;
                best_base = Some(base_z);
                best_top = Some(top_z);
            }
            i = j;
        } else {
            i += 1;
        }
    }
    (best_base, best_top, best_dt)
}

/// Parses IEM/NOAA RAOB JSON (`profiles[0].profile`) cleanly without fabricating missing dewpoints.
pub fn parse_raob_json(
    v: &serde_json::Value,
    st: RaobStation,
    dist_km: f64,
    valid_utc: DateTime<Utc>,
    ref_utc: DateTime<Utc>,
) -> Option<RaobSounding> {
    let profiles = v.get("profiles")?.as_array()?;
    let first = profiles.first()?;
    let rows = first.get("profile")?.as_array()?;
    let mut levels = Vec::with_capacity(rows.len());
    for row in rows {
        let p = row.get("pres").and_then(|x| x.as_f64())? as f32;
        let z = row.get("hght").and_then(|x| x.as_f64())? as f32;
        let t = row.get("tmpc").and_then(|x| x.as_f64())? as f32;
        if !p.is_finite() || !z.is_finite() || !t.is_finite() {
            continue;
        }
        let td = row.get("dwpc").and_then(|x| x.as_f64()).map(|x| x as f32);
        let (u, v_w) = match (
            row.get("sknt").and_then(|x| x.as_f64()),
            row.get("drct").and_then(|x| x.as_f64()),
        ) {
            (Some(kts), Some(dir_deg)) if kts.is_finite() && dir_deg.is_finite() => {
                let spd = kts * 0.514444;
                let rad = dir_deg.to_radians();
                // Meteorological wind direction is "from": eastward = -spd * sin(dir), northward = -spd * cos(dir)
                (Some((-spd * rad.sin()) as f32), Some((-spd * rad.cos()) as f32))
            }
            _ => (None, None),
        };
        levels.push(RaobLevel {
            pressure_hpa: p,
            alt_asl_m: z,
            temp_c: t,
            dewpoint_c: td,
            wind_east_ms: u,
            wind_north_ms: v_w,
        });
    }
    if levels.len() < 4 {
        return None;
    }
    levels.sort_by(|a, b| a.alt_asl_m.total_cmp(&b.alt_asl_m));

    let (inv_base, inv_top, inv_dt) = detect_inversion_from_levels(&levels, st.elev_m);

    let find_wind_near = |target_hpa: f32| -> Option<(f32, f32)> {
        levels
            .iter()
            .filter_map(|l| {
                let (u, vw) = (l.wind_east_ms?, l.wind_north_ms?);
                let dp = (l.pressure_hpa - target_hpa).abs();
                if dp <= 35.0 {
                    Some((dp, (u, vw)))
                } else {
                    None
                }
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, uv)| uv)
    };

    let age_h = ((ref_utc - valid_utc).num_minutes().max(0) as f32) / 60.0;
    Some(RaobSounding {
        station_id: st.id.to_string(),
        station_name: st.name.to_string(),
        distance_km: dist_km as f32,
        station_elev_m: st.elev_m,
        valid_utc: valid_utc.to_rfc3339(),
        age_hours: age_h,
        inversion_base_asl_m: inv_base,
        inversion_top_asl_m: inv_top,
        inversion_strength_k: inv_dt,
        steering_wind_700_ms: find_wind_near(700.0),
        steering_wind_500_ms: find_wind_near(500.0),
        levels,
    })
}

/// Fetches the latest operationally available RAOB sounding for `(lat, lon)` (cached 3 hours).
/// Uses NOAA-origin public-domain NWS radiosonde profiles (disabled automatically if >380 km away
/// or outside the NWS network).
pub fn fetch_nearest_raob(
    lat: f64,
    lon: f64,
    is_coastal_query: bool,
    reference_utc: DateTime<Utc>,
    cache_dir: &Path,
) -> Option<RaobSounding> {
    let (st, dist_km) = select_best_raob_station(lat, lon, is_coastal_query, 380.0)?;
    let cycle_utc = latest_available_raob_cycle(reference_utc);
    let ts_key = cycle_utc.format("%Y%m%d%H").to_string();
    let cache_key = format!("raob_v1_{}_{}", st.id, ts_key);

    if let Some(cached) = cache::get_json::<RaobSounding>(cache_dir, &cache_key, 10_800) {
        return Some(cached);
    }

    // Try NOAA/IEM JSON endpoint (note: in strict commercial mode, skip IEM and try NOAA IGRA/SPC)
    let ts_iso = cycle_utc.format("%Y-%m-%dT%H:%M:%SZ").to_string();
    let urls: Vec<String> = if cache::is_commercial_mode() {
        // NOAA SPC observed upper-air text/JSON mirror is US public domain
        vec![format!(
            "https://www.spc.noaa.gov/exper/soundings/{}_OBS/{}.txt",
            cycle_utc.format("%y%m%d%H"),
            &st.id[1..] // 3-letter station ID (e.g. OAK)
        )]
    } else {
        vec![format!(
            "https://mesonet.agron.iastate.edu/json/raob.py?station={}&ts={}",
            st.id, ts_iso
        )]
    };

    let agent = cache::http_client();
    for url in urls {
        let Ok(resp) = agent.get(&url).call() else {
            continue;
        };
        let Ok(bytes) = cache::read_bounded(resp.into_reader(), 1024 * 1024) else {
            continue;
        };
        if url.ends_with(".txt") {
            if let Ok(text) = std::str::from_utf8(&bytes) {
                if let Some(sounding) =
                    parse_spc_raob_txt(text, st, dist_km, cycle_utc, reference_utc)
                {
                    cache::put_json(cache_dir, &cache_key, &sounding);
                    return Some(sounding);
                }
            }
        } else if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) {
            if let Some(sounding) = parse_raob_json(&v, st, dist_km, cycle_utc, reference_utc) {
                cache::put_json(cache_dir, &cache_key, &sounding);
                return Some(sounding);
            }
        }
    }
    None
}

/// Parses NOAA SPC public-domain `%RAW%` upper-air sounding text (`PRES, HGHT, TEMP, DWPT, WDIR, WSPD`).
pub fn parse_spc_raob_txt(
    text: &str,
    st: RaobStation,
    dist_km: f64,
    valid_utc: DateTime<Utc>,
    ref_utc: DateTime<Utc>,
) -> Option<RaobSounding> {
    let mut in_raw = false;
    let mut levels = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with("%RAW%") {
            in_raw = true;
            continue;
        }
        if t.starts_with("%END%") {
            break;
        }
        if !in_raw || t.is_empty() {
            continue;
        }
        let cols: Vec<&str> = t.split(',').map(|s| s.trim()).collect();
        if cols.len() < 6 {
            continue;
        }
        let p: f32 = cols[0].parse().ok()?;
        let z: f32 = cols[1].parse().ok()?;
        let tc: f32 = cols[2].parse().ok()?;
        if p <= 0.0 || z < -500.0 || tc < -120.0 || tc > 70.0 {
            continue;
        }
        let td: Option<f32> = cols[3]
            .parse::<f32>()
            .ok()
            .filter(|&d| d > -120.0 && d <= tc + 0.5);
        let dir: Option<f64> = cols[4].parse::<f64>().ok().filter(|&d| (0.0..=360.0).contains(&d));
        let kts: Option<f64> = cols[5].parse::<f64>().ok().filter(|&k| (0.0..=300.0).contains(&k));
        let (u, vw) = match (kts, dir) {
            (Some(k), Some(d)) => {
                let spd = k * 0.514444;
                let rad = d.to_radians();
                (Some((-spd * rad.sin()) as f32), Some((-spd * rad.cos()) as f32))
            }
            _ => (None, None),
        };
        levels.push(RaobLevel {
            pressure_hpa: p,
            alt_asl_m: z,
            temp_c: tc,
            dewpoint_c: td,
            wind_east_ms: u,
            wind_north_ms: vw,
        });
    }
    if levels.len() < 4 {
        return None;
    }
    levels.sort_by(|a, b| a.alt_asl_m.total_cmp(&b.alt_asl_m));
    let (inv_base, inv_top, inv_dt) = detect_inversion_from_levels(&levels, st.elev_m);
    let find_wind_near = |target_hpa: f32| -> Option<(f32, f32)> {
        levels
            .iter()
            .filter_map(|l| {
                let (u, vw) = (l.wind_east_ms?, l.wind_north_ms?);
                let dp = (l.pressure_hpa - target_hpa).abs();
                if dp <= 35.0 {
                    Some((dp, (u, vw)))
                } else {
                    None
                }
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, uv)| uv)
    };
    let age_h = ((ref_utc - valid_utc).num_minutes().max(0) as f32) / 60.0;
    Some(RaobSounding {
        station_id: st.id.to_string(),
        station_name: st.name.to_string(),
        distance_km: dist_km as f32,
        station_elev_m: st.elev_m,
        valid_utc: valid_utc.to_rfc3339(),
        age_hours: age_h,
        inversion_base_asl_m: inv_base,
        inversion_top_asl_m: inv_top,
        inversion_strength_k: inv_dt,
        steering_wind_700_ms: find_wind_near(700.0),
        steering_wind_500_ms: find_wind_near(500.0),
        levels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_raob_skin_inversion_filtered_and_real_marine_inversion_detected() {
        let levels = vec![
            // Shallow surface skin inversion (agl=0..25m, dT=+1.4K) -> must be ignored!
            RaobLevel { pressure_hpa: 1015.0, alt_asl_m: 10.0, temp_c: 11.0, dewpoint_c: Some(10.5), wind_east_ms: None, wind_north_ms: None },
            RaobLevel { pressure_hpa: 1012.0, alt_asl_m: 35.0, temp_c: 12.4, dewpoint_c: Some(10.8), wind_east_ms: None, wind_north_ms: None },
            RaobLevel { pressure_hpa: 970.0, alt_asl_m: 420.0, temp_c: 10.5, dewpoint_c: Some(10.2), wind_east_ms: None, wind_north_ms: None },
            // Real marine subsidence inversion (420m -> 760m, dT=+6.5K)!
            RaobLevel { pressure_hpa: 930.0, alt_asl_m: 760.0, temp_c: 17.0, dewpoint_c: Some(2.0), wind_east_ms: None, wind_north_ms: None },
            RaobLevel { pressure_hpa: 850.0, alt_asl_m: 1500.0, temp_c: 12.0, dewpoint_c: None, wind_east_ms: None, wind_north_ms: None },
        ];
        let (base, top, dt) = detect_inversion_from_levels(&levels, 10.0);
        assert_eq!(base, Some(420.0));
        assert_eq!(top, Some(760.0));
        assert!((dt - 6.5).abs() < 1e-4);
    }

    #[test]
    fn test_raob_causality_lag_and_spc_parse() {
        let t = Utc.with_ymd_and_hms(2026, 6, 15, 12, 30, 0).unwrap();
        let cyc = latest_available_raob_cycle(t);
        // At 12:30Z, 12Z sounding is not yet operationally available (needs 13:00Z) -> must return 00Z
        assert_eq!(cyc.hour(), 0);

        let spc = "\
%TITLE%
 OAK 260615/0000
%RAW%
 1012.0,   10.0,  14.0,  12.0, 270.0,  10.0
  960.0,  480.0,  11.5,  11.0, 280.0,  14.0
  920.0,  850.0,  18.5, -9999.0, 290.0, 18.0
  700.0, 3120.0,   4.0,  -8.0, 270.0,  25.0
%END%
";
        let st = RAOB_STATIONS[0];
        let parsed = parse_spc_raob_txt(spc, st, 15.0, cyc, t).expect("SPC RAOB parse");
        assert!(parsed.levels[2].dewpoint_c.is_none(), "missing -9999 dewpoint must stay None");
        assert_eq!(parsed.inversion_base_asl_m, Some(480.0));
        assert!(parsed.steering_wind_700_ms.is_some());
    }
}
