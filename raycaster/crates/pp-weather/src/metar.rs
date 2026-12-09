//! Live NOAA Aviation Weather METAR / ASOS Ground-Truth Observation Client (`metar.rs`).
//!
//! Fetches real-time measured cloud ceilings (`BKN`/`OVC` base in feet), surface visibility (miles),
//! present weather (`FG`, `BR`, `HZ`, `FU` smoke, `-SN`, `RA`), temperature/dewpoint spread, and
//! wind gusts from `https://aviationweather.gov/api/data/metar` (free NOAA API, no key required).
//! Ranks nearby stations by combined horizontal + elevation distance so mountain airports (e.g.
//! `KMMH`, `KJAC`, `KTRK`) are preferred over distant low-elevation valley stations.

use crate::cache;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetarCloudLayer {
    pub cover: String,
    pub base_agl_ft: Option<u32>,
    pub base_asl_m: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetarObservation {
    pub station_id: String,
    pub station_name: String,
    pub distance_km: f32,
    pub station_elev_m: f32,
    pub elev_diff_m: f32,
    pub obs_time_utc: String,
    pub obs_age_minutes: u32,
    pub clouds: Vec<MetarCloudLayer>,
    /// Lowest `BKN` / `OVC` / `VV` cloud ceiling AGL in feet (if overcast/broken ceiling exists).
    pub ceiling_agl_ft: Option<u32>,
    /// Lowest `BKN` / `OVC` / `VV` cloud ceiling ASL in meters.
    pub ceiling_asl_m: Option<f32>,
    /// Estimated total sky cover `[0..100%]` derived from METAR sky condition codes.
    pub sky_cover_pct: f32,
    /// Measured horizontal visibility in statute miles (`10.0+` = unlimited).
    pub visibility_mi: Option<f32>,
    pub temp_c: Option<f32>,
    pub dewpoint_c: Option<f32>,
    pub wind_speed_kt: Option<f32>,
    pub wind_gust_kt: Option<f32>,
    pub wx_string: String,
    pub is_fog_or_mist: bool,
    pub is_smoke_or_haze: bool,
    pub is_active_precip: bool,
    /// `true` when lightning/thunderstorm (`TS`) is reported at the station (even if dry).
    #[serde(default)]
    pub is_thunderstorm: bool,
    /// Calibrated hourly precipitation rate estimate (`mm/hr`) derived from METAR intensity prefix (`-`/mod/`+`).
    #[serde(default)]
    pub precip_mm_hr_est: f32,
    pub raw_metar: String,
    /// `true` when station is close enough horizontally (`<= 55 km`) AND vertically (`|dz| <= 700 m`,
    /// or `<= 350 m` in coastal marine zones) to actively fuse into the 0–3 hr nowcast.
    pub fusion_eligible: bool,
    /// Upper altitude limit of the automated ASOS/AWOS laser ceilometer (`Some(12000)` ft AGL when
    /// automated `CLR` or `AUTO`/`AO1`/`AO2` reports no cloud layer above 12,000 ft AGL).
    #[serde(default)]
    pub ceilometer_max_agl_ft: Option<u32>,
}

impl MetarObservation {
    /// Recomputes `obs_age_minutes` dynamically from `obs_time_utc` so cached observations
    /// never freeze at their original cache-write age.
    pub fn refresh_age(&mut self, now_utc: DateTime<Utc>) {
        if let Ok(dt) = DateTime::parse_from_rfc3339(&self.obs_time_utc) {
            self.obs_age_minutes = now_utc
                .signed_duration_since(dt.with_timezone(&Utc))
                .num_minutes()
                .clamp(0, 720) as u32;
        }
    }

    /// Concise 1-line summary for HUD display (e.g. `"KSFO (12m) · OVC 900 ft · 5 mi BR"`).
    pub fn compact_summary(&self) -> String {
        let ceil = if let Some(ft) = self.ceiling_agl_ft {
            let cov = self
                .clouds
                .iter()
                .filter(|c| matches!(c.cover.as_str(), "OVC" | "BKN" | "VV" | "OVX"))
                .min_by_key(|c| c.base_agl_ft.unwrap_or(u32::MAX))
                .map(|c| c.cover.as_str())
                .unwrap_or("OVC");
            format!("{} {} ft", cov, ft)
        } else if let Some(first) = self.clouds.first() {
            if let Some(ft) = first.base_agl_ft {
                format!("{} {} ft", first.cover, ft)
            } else {
                first.cover.clone()
            }
        } else {
            "CLR".to_string()
        };

        let vis = self
            .visibility_mi
            .map(|v| {
                if v >= 9.9 {
                    "10+ mi".to_string()
                } else if v >= 2.0 {
                    format!("{:.0} mi", v)
                } else {
                    format!("{:.1} mi", v)
                }
            })
            .unwrap_or_default();

        let wx = self.wx_string.trim();
        let mut parts = vec![format!("{} ({}m)", self.station_id, self.obs_age_minutes), ceil];
        if !vis.is_empty() {
            parts.push(vis);
        }
        if !wx.is_empty() {
            parts.push(wx.to_string());
        }
        parts.join(" · ")
    }
}

/// Computes `0..0.65` ground-truth fusion weight for live METAR observations, decaying smoothly
/// to `0.0` at `3.0 hr` forecast lead time or if the observation is stale (`> 120 min`).
pub fn metar_fusion_weight(lead_hours: f32, obs_age_min: u32, fusion_eligible: bool) -> f32 {
    if !fusion_eligible || obs_age_min > 120 {
        return 0.0;
    }
    let lead_abs = lead_hours.abs();
    if lead_abs >= 3.0 {
        return 0.0;
    }
    let lead_w = (1.0 - lead_abs / 3.0).powf(1.35);
    let age_w = (1.0 - (obs_age_min as f32 / 140.0)).clamp(0.35, 1.0);
    (0.65 * lead_w * age_w).clamp(0.0, 0.65)
}

fn haversine_km(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let r = 6371.0;
    let dlat = (lat2 - lat1).to_radians();
    let dlon = (lon2 - lon1).to_radians();
    let a = (dlat * 0.5).sin().powi(2)
        + lat1.to_radians().cos() * lat2.to_radians().cos() * (dlon * 0.5).sin().powi(2);
    2.0 * r * a.clamp(0.0, 1.0).sqrt().asin()
}

/// Parses METAR visibility strings including `"10+"`, `"6+"`, `"1/2"`, `"1 1/2"`, `"2 1/4"`,
/// and dense-fog `"M1/4"` (less than 1/4 statute mile).
fn parse_vis_mi(v: &serde_json::Value) -> Option<f32> {
    if let Some(n) = v.as_f64() {
        return Some(n.clamp(0.0, 20.0) as f32);
    }
    let raw = v.as_str()?.trim();
    if raw.is_empty() {
        return None;
    }
    if let Some(stripped) = raw.strip_suffix('+') {
        return stripped.trim().parse::<f32>().ok().map(|x| x.clamp(0.0, 20.0));
    }
    // Less-than prefix ("M1/4" = < 0.25 mi dense fog)
    let (less_than, s) = if let Some(rest) = raw.strip_prefix('M') {
        (true, rest.trim())
    } else {
        (false, raw)
    };
    let val = if let Some((whole_part, frac_part)) = s.split_once(' ') {
        let whole = whole_part.trim().parse::<f32>().ok()?;
        let (num, den) = frac_part.trim().split_once('/')?;
        let n = num.trim().parse::<f32>().ok()?;
        let d = den.trim().parse::<f32>().ok()?;
        if d <= 0.0 {
            return None;
        }
        whole + n / d
    } else if let Some((num, den)) = s.split_once('/') {
        let n = num.trim().parse::<f32>().ok()?;
        let d = den.trim().parse::<f32>().ok()?;
        if d <= 0.0 {
            return None;
        }
        n / d
    } else {
        s.parse::<f32>().ok()?
    };
    let adjusted = if less_than { val * 0.8 } else { val };
    Some(adjusted.clamp(0.0, 20.0))
}

fn cover_to_pct(cover: &str) -> f32 {
    match cover {
        "CLR" | "SKC" | "CAVOK" | "NSC" => 4.0,
        "FEW" => 20.0,
        "SCT" => 45.0,
        "BKN" => 78.0,
        "OVC" | "OVX" | "VV" => 96.0,
        _ => 30.0,
    }
}

fn parse_awc_timestamp(s: &str) -> Option<DateTime<Utc>> {
    if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        return Some(dt.with_timezone(&Utc));
    }
    // AWC frequently emits "YYYY-MM-DD HH:MM:SS" (UTC, space separator, no 'Z')
    let norm = format!("{}Z", s.trim().replace(' ', "T"));
    DateTime::parse_from_rfc3339(&norm)
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

/// Parses an aviationweather.gov METAR JSON array and selects the best nearby station for `(lat, lon, target_elev_m)`.
pub fn parse_best_metar_from_json(
    json: &serde_json::Value,
    lat: f64,
    lon: f64,
    target_elev_m: f64,
    now_utc: DateTime<Utc>,
) -> Option<MetarObservation> {
    let arr = json.as_array()?;
    let mut best: Option<(f64, MetarObservation)> = None;
    let coastal_zone = crate::calibration::is_coastal_marine_zone(lat, lon, target_elev_m);

    for item in arr {
        let Some(id) = item.get("icaoId").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(slat) = item.get("lat").and_then(|v| v.as_f64()) else {
            continue;
        };
        let Some(slon) = item.get("lon").and_then(|v| v.as_f64()) else {
            continue;
        };
        let dist_km = haversine_km(lat, lon, slat, slon);
        if dist_km > 95.0 {
            continue;
        }
        let elev_opt = item.get("elev").and_then(|v| v.as_f64()).filter(|v| v.is_finite());
        let has_known_elev = elev_opt.is_some();
        let station_elev_m = elev_opt.unwrap_or(0.0);
        let elev_diff_m = if has_known_elev {
            target_elev_m - station_elev_m
        } else {
            0.0
        };

        // Parse observation timestamp (`obsTime` unix seconds or `reportTime` ISO/AWC string).
        // Skip records with completely unparseable timestamps rather than faking `obs_age_min = 0`.
        let Some(obs_dt) = item
            .get("obsTime")
            .and_then(|v| v.as_i64())
            .and_then(|ts| DateTime::<Utc>::from_timestamp(ts, 0))
            .or_else(|| {
                item.get("reportTime")
                    .and_then(|v| v.as_str())
                    .and_then(parse_awc_timestamp)
            })
        else {
            continue;
        };
        let obs_age_min = now_utc
            .signed_duration_since(obs_dt)
            .num_minutes()
            .clamp(0, 360) as u32;
        if obs_age_min > 180 {
            continue;
        }

        let mut clouds = Vec::new();
        let mut ceiling_agl_ft: Option<u32> = None;
        let mut max_reported_base_ft: u32 = 0;
        let mut sky_cover_pct = 0.0f32;
        let mut has_explicit_cloud_report = false;
        let mut reported_automated_clr = false;
        let mut reported_full_skc = false;
        if let Some(clds) = item.get("clouds").and_then(|v| v.as_array()) {
            for cld in clds {
                let cov = cld
                    .get("cover")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_uppercase();
                if cov.is_empty() {
                    continue;
                }
                has_explicit_cloud_report = true;
                if cov == "CLR" {
                    reported_automated_clr = true;
                } else if matches!(cov.as_str(), "SKC" | "CAVOK") {
                    reported_full_skc = true;
                }
                let base_ft = cld
                    .get("base")
                    .and_then(|v| v.as_f64())
                    .map(|f| f.max(0.0).round() as u32);
                if let Some(ft) = base_ft {
                    max_reported_base_ft = max_reported_base_ft.max(ft);
                }
                let base_asl_m = base_ft.map(|ft| station_elev_m as f32 + (ft as f32) * 0.3048);
                sky_cover_pct = sky_cover_pct.max(cover_to_pct(&cov));
                if matches!(cov.as_str(), "BKN" | "OVC" | "VV" | "OVX") {
                    if let Some(ft) = base_ft {
                        ceiling_agl_ft = Some(ceiling_agl_ft.map_or(ft, |prev| prev.min(ft)));
                    }
                }
                clouds.push(MetarCloudLayer {
                    cover: cov,
                    base_agl_ft: base_ft,
                    base_asl_m,
                });
            }
        }
        // Top-level vertical visibility (`vertVis`, in feet) captures obscured fog `VV002` ceilings
        if let Some(vv_ft) = item
            .get("vertVis")
            .and_then(|v| v.as_f64())
            .map(|f| f.max(0.0).round() as u32)
        {
            has_explicit_cloud_report = true;
            sky_cover_pct = sky_cover_pct.max(96.0);
            ceiling_agl_ft = Some(ceiling_agl_ft.map_or(vv_ft, |prev| prev.min(vv_ft)));
        }
        if !has_explicit_cloud_report {
            // Do not pretend missing cloud array means 4% clear sky; treat as unknown (neutral)
            sky_cover_pct = 25.0;
        }
        let raw_metar = item
            .get("rawOb")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        // Detect automated ASOS/AWOS ceilometer (`CLR` or `AUTO`/`AO1`/`AO2` in raw METAR):
        // laser ceilometers cannot see clouds above 12,000 ft AGL unless a human augmented it!
        let is_auto_station = raw_metar
            .split_whitespace()
            .any(|t| matches!(t, "AUTO" | "AO1" | "AO2" | "AO1A" | "AO2A"));
        let ceilometer_max_agl_ft = if (reported_automated_clr
            || (is_auto_station && max_reported_base_ft <= 12_000))
            && !reported_full_skc
        {
            Some(12_000)
        } else {
            None
        };
        let ceiling_asl_m = ceiling_agl_ft.map(|ft| station_elev_m as f32 + (ft as f32) * 0.3048);
        let visibility_mi = item.get("visib").and_then(parse_vis_mi);
        let temp_c = item.get("temp").and_then(|v| v.as_f64()).map(|v| v as f32);
        let dewpoint_c = item.get("dewp").and_then(|v| v.as_f64()).map(|v| v as f32);
        let wind_speed_kt = item.get("wspd").and_then(|v| v.as_f64()).map(|v| v as f32);
        let wind_gust_kt = item.get("wgst").and_then(|v| v.as_f64()).map(|v| v as f32);
        let wx_string = item
            .get("wxString")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();

        // Parse weather tokens individually:
        // - Ignore vicinity (`VC*`), blowing/drifting snow (`BLSN`/`DRSN`) for precip, and patchy ground fog (`MIFG`/`BCFG`/`PRFG`) for dense sky-obscuring fog.
        // - Separate dry thunderstorm (`TS` without precip) from active rainfall/snowfall, and calibrate `precip_mm_hr_est` by `-`/mod/`+` intensity!
        let mut is_fog_or_mist = false;
        let mut is_smoke_or_haze = false;
        let mut is_active_precip = false;
        let mut is_thunderstorm = false;
        let mut precip_mm_hr_est = 0.0_f32;
        for raw_tok in wx_string.split_whitespace() {
            let tok = raw_tok.to_ascii_uppercase();
            if tok.starts_with("VC") {
                continue;
            }
            let (intensity_mult, core) = if let Some(rest) = tok.strip_prefix('-') {
                (0.25_f32, rest)
            } else if let Some(rest) = tok.strip_prefix('+') {
                (2.6_f32, rest)
            } else {
                (1.0_f32, tok.as_str())
            };
            // Dense overhead fog/mist (exclude shallow/patchy ground fog `MIFG`/`BCFG`/`PRFG`)
            if (core.contains("FG")
                && !core.starts_with("MI")
                && !core.starts_with("BC")
                && !core.starts_with("PR"))
                || core.contains("BR")
            {
                is_fog_or_mist = true;
            }
            if core.contains("FU")
                || core.contains("HZ")
                || core.contains("DU")
                || core.contains("VA")
                || core.contains("SA")
            {
                is_smoke_or_haze = true;
            }
            if core.contains("TS") {
                is_thunderstorm = true;
            }
            // Exclude wind-blown surface snow (`BLSN`, `DRSN`) from falling precipitation!
            let is_blowing_snow = core.starts_with("BL") || core.starts_with("DR");
            let has_falling_precip = !is_blowing_snow
                && (core.contains("RA")
                    || core.contains("SN")
                    || core.contains("DZ")
                    || core.contains("SH")
                    || core.contains("UP")
                    || core.contains("PL")
                    || core.contains("GR")
                    || core.contains("GS")
                    || core.contains("SG"));
            if has_falling_precip {
                is_active_precip = true;
                let base_rate = if core.contains("DZ") || core.contains("SG") {
                    0.8
                } else if core.contains("SN") {
                    1.8
                } else {
                    3.2
                };
                precip_mm_hr_est = precip_mm_hr_est.max((base_rate * intensity_mult).clamp(0.2, 20.0));
            }
        }

        let station_name = item
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or(id)
            .trim()
            .to_string();

        // Elevation-aware station ranking: prefer stations at similar altitude + with cloud reports & known elev
        let missing_cld_pen = if has_explicit_cloud_report { 0.0 } else { 28.0 };
        let missing_elev_pen = if has_known_elev { 0.0 } else { 35.0 };
        let score = dist_km
            + elev_diff_m.abs() / 42.0
            + (obs_age_min as f64) * 0.12
            + missing_cld_pen
            + missing_elev_pen;
        let max_elev_diff_m = if coastal_zone { 350.0 } else { 700.0 };
        let fusion_eligible = dist_km <= 55.0
            && has_known_elev
            && elev_diff_m.abs() <= max_elev_diff_m
            && has_explicit_cloud_report;

        let obs = MetarObservation {
            station_id: id.to_string(),
            station_name,
            distance_km: dist_km as f32,
            station_elev_m: station_elev_m as f32,
            elev_diff_m: elev_diff_m as f32,
            obs_time_utc: obs_dt.to_rfc3339(),
            obs_age_minutes: obs_age_min,
            clouds,
            ceiling_agl_ft,
            ceiling_asl_m,
            sky_cover_pct,
            visibility_mi,
            temp_c,
            dewpoint_c,
            wind_speed_kt,
            wind_gust_kt,
            wx_string,
            is_fog_or_mist,
            is_smoke_or_haze,
            is_active_precip,
            is_thunderstorm,
            precip_mm_hr_est,
            raw_metar,
            fusion_eligible,
            ceilometer_max_agl_ft,
        };

        if best.as_ref().is_none_or(|(best_s, _)| score < *best_s) {
            best = Some((score, obs));
        }
    }

    best.map(|(_, obs)| obs)
}

/// Fetches the nearest live NOAA METAR/ASOS observation within ~85 km (15-min disk cache, shared pool).
pub fn fetch_nearest_metar(
    lat: f64,
    lon: f64,
    target_elev_m: f64,
    cache_dir: &Path,
) -> Option<MetarObservation> {
    let key = format!("metar_v3_{:.2}_{:.2}_{:.0}", lat, lon, target_elev_m / 100.0);
    if let Some(mut cached) = cache::get_json::<MetarObservation>(cache_dir, &key, 900) {
        cached.refresh_age(Utc::now());
        return Some(cached);
    }

    let dlat = 0.78;
    let dlon = (0.78 / lat.to_radians().cos().abs().max(0.15)).min(3.5);
    let lat0 = (lat - dlat).clamp(-89.9, 89.9);
    let lat1 = (lat + dlat).clamp(-89.9, 89.9);
    let lon0 = (lon - dlon).clamp(-179.9, 179.9);
    let lon1 = (lon + dlon).clamp(-179.9, 179.9);
    let url = format!(
        "https://aviationweather.gov/api/data/metar?bbox={:.3},{:.3},{:.3},{:.3}&format=json",
        lat0, lon0, lat1, lon1
    );

    let resp = cache::http_client().get(&url).call().ok()?;
    if resp.status() == 204 {
        return None;
    }
    let bytes = cache::read_bounded(resp.into_reader(), 2 * 1024 * 1024).ok()?;
    let json = serde_json::from_slice::<serde_json::Value>(&bytes).ok()?;
    let obs = parse_best_metar_from_json(&json, lat, lon, target_elev_m, Utc::now())?;
    cache::put_json(cache_dir, &key, &obs);
    Some(obs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_parse_metar_json_ceilings_visibility_and_elevation_ranking() {
        let now = Utc::now();
        let ts = now.timestamp() - 600; // 10 min ago
        let payload = json!([
            {
                "icaoId": "KMCE",
                "name": "Merced Regional",
                "lat": 37.2847,
                "lon": -120.5139,
                "elev": 47.0,
                "obsTime": ts,
                "temp": 14.0,
                "dewp": 12.0,
                "visib": "2",
                "wxString": "BR",
                "clouds": [
                    {"cover": "OVC", "base": 600}
                ],
                "rawOb": "KMCE 031753Z 00000KT 2SM BR OVC006 14/12 A3010"
            },
            {
                "icaoId": "KMMH",
                "name": "Mammoth Yosemite",
                "lat": 37.6240,
                "lon": -118.8378,
                "elev": 2175.0,
                "obsTime": ts,
                "temp": -1.0,
                "dewp": -4.0,
                "visib": "10+",
                "wxString": "",
                "clouds": [
                    {"cover": "SCT", "base": 8000},
                    {"cover": "BKN", "base": 14000}
                ],
                "rawOb": "KMMH 031753Z 25012KT 10SM SCT080 BKN140 M01/M04 A3012"
            }
        ]);

        // For Half Dome (2695 m), mountain station KMMH (2175 m) beats valley fog airport KMCE (47 m)!
        let obs = parse_best_metar_from_json(&payload, 37.7459, -119.5332, 2695.0, now)
            .expect("should select nearest mountain METAR");
        assert_eq!(obs.station_id, "KMMH");
        assert_eq!(obs.ceiling_agl_ft, Some(14000));
        assert!(obs.visibility_mi.unwrap_or(0.0) >= 10.0);
        assert!(!obs.is_fog_or_mist);

        // For low-elevation coastal SF (35 m) next to KSFO-like OVC008 fog:
        let sf_payload = json!([
            {
                "icaoId": "KSFO",
                "name": "San Francisco Intl",
                "lat": 37.6188,
                "lon": -122.3754,
                "elev": 4.0,
                "obsTime": ts,
                "temp": 13.0,
                "dewp": 12.0,
                "visib": "3",
                "wxString": "BR",
                "clouds": [
                    {"cover": "FEW", "base": 400},
                    {"cover": "OVC", "base": 800}
                ],
                "rawOb": "KSFO 031756Z 28014KT 3SM BR FEW004 OVC008 13/12 A3005"
            }
        ]);
        let sf_obs = parse_best_metar_from_json(&sf_payload, 37.8199, -122.4783, 35.0, now)
            .expect("should parse KSFO");
        assert_eq!(sf_obs.station_id, "KSFO");
        assert_eq!(sf_obs.ceiling_agl_ft, Some(800));
        assert!(sf_obs.is_fog_or_mist);
        assert!(sf_obs.fusion_eligible);
        assert!(metar_fusion_weight(0.5, sf_obs.obs_age_minutes, sf_obs.fusion_eligible) > 0.4);
        assert_eq!(metar_fusion_weight(3.5, sf_obs.obs_age_minutes, sf_obs.fusion_eligible), 0.0);
    }
}
