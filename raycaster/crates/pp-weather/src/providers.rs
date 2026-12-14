//! Commercial-Safe Direct Cloud Weather Providers (`providers.rs`).
//!
//! Fetches orthogonal NWP, AI, statistical-blend, and aerosol datasets directly from
//! public-domain (NOAA NODD AWS S3) and CC-BY-4.0 / Open-Government-Licence sources:
//! - **NOAA NAM Nest** (`noaa-nam-pds`, 3 km CONUS, 0–60h, Public Domain)
//! - **NOAA NBM** (`noaa-nbm-grib2-pds`, 2.5 km CONUS/AK/HI calibrated blend, 1–10d, Public Domain)
//! - **NOAA GFS + GEFS + GEFS-Aerosols** (`noaa-gfs-bdp-pds`, `noaa-gefs-pds`, global, Public Domain)
//! - **ECMWF IFS & AIFS Single** (`ecmwf-forecasts` AWS S3, global, CC-BY-4.0)
//! - **ECCC HRDPS** (`dd.weather.gc.ca`, 2.5 km North America, Open Gov Licence – Canada)
//! - **MET Norway Locationforecast 2.0** (`api.met.no`, global JSON, CC-BY-4.0)

use crate::cache;
use crate::grib2_common::{
    fetch_grib2_ranges_parallel, parse_ecmwf_index, parse_noaa_idx, ByteRangeSpec,
    DecodedGrib2Field,
};
use chrono::{DateTime, Duration, TimeZone, Timelike, Utc};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Independent forecasting center / physics family for correlation-discounted BMA weighting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelFamily {
    NoaaHrrr,
    NoaaNamNest,
    NoaaNbm,
    NoaaGfs,
    NoaaGefs,
    EcmwfIfs,
    EcmwfAifs,
    EcccHrdps,
    EcccGemGlobal,
    DwdIcon,
    DwdIconD2,
    MeteoFranceArome,
    JmaMsm,
    MetNorway,
    OpenMeteoCommercial,
}

impl ModelFamily {
    pub fn label(self) -> &'static str {
        match self {
            Self::NoaaHrrr => "NOAA HRRR 3km",
            Self::NoaaNamNest => "NOAA NAM Nest 3km",
            Self::NoaaNbm => "NOAA NBM 2.5km",
            Self::NoaaGfs => "NOAA GFS 0.25°",
            Self::NoaaGefs => "NOAA GEFS 31-mem",
            Self::EcmwfIfs => "ECMWF IFS 0.25°",
            Self::EcmwfAifs => "ECMWF AIFS AI",
            Self::EcccHrdps => "ECCC HRDPS 2.5km",
            Self::EcccGemGlobal => "ECCC GEM Global",
            Self::DwdIcon => "DWD ICON",
            Self::DwdIconD2 => "DWD ICON-D2 2.2km",
            Self::MeteoFranceArome => "Météo-France AROME 1.3km",
            Self::JmaMsm => "JMA MSM 5km",
            Self::MetNorway => "MET Norway",
            Self::OpenMeteoCommercial => "Open-Meteo",
        }
    }

    /// Coarse independence group so models sharing initial conditions (e.g. GFS+GEFS or IFS+AIFS)
    /// are correlation-discounted rather than double-counted in ensemble spread.
    pub fn ic_group(self) -> &'static str {
        match self {
            Self::NoaaHrrr => "rap_hrrr",
            Self::NoaaNamNest => "nam_fv3",
            Self::NoaaNbm => "nbm_calibrated",
            Self::NoaaGfs | Self::NoaaGefs => "ncep_gfs",
            Self::EcmwfIfs | Self::EcmwfAifs => "ecmwf_ifs",
            Self::EcccHrdps | Self::EcccGemGlobal => "eccc_gem",
            Self::DwdIcon | Self::DwdIconD2 => "dwd_icon",
            Self::MeteoFranceArome => "meteofrance_arome",
            Self::JmaMsm => "jma_msm",
            Self::MetNorway => "met_no",
            Self::OpenMeteoCommercial => "open_meteo",
        }
    }

    pub fn attribution(self) -> &'static str {
        match self {
            Self::NoaaHrrr | Self::NoaaNamNest | Self::NoaaNbm | Self::NoaaGfs | Self::NoaaGefs => {
                "NOAA NODD (Public Domain)"
            }
            Self::EcmwfIfs | Self::EcmwfAifs => "ECMWF Open Data (CC BY 4.0)",
            Self::EcccHrdps | Self::EcccGemGlobal => {
                "ECCC MSC Open Data (Open Government Licence – Canada)"
            }
            Self::DwdIcon | Self::DwdIconD2 => "DWD Open Data (CC BY 4.0)",
            Self::MeteoFranceArome => "Météo-France Open Data (Etalab 2.0)",
            Self::JmaMsm => "JMA / Open-Meteo (CC BY 4.0)",
            Self::MetNorway => "MET Norway (CC BY 4.0)",
            Self::OpenMeteoCommercial => "Open-Meteo (CC BY 4.0)",
        }
    }
}

/// Standardized forecast sample from one independent weather model at the target point + solar horizon corridor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCorridorMember {
    pub family: ModelFamily,
    pub model_name: String,
    pub resolution_km: f32,
    pub lead_hours: f32,
    pub cloud_low_pct: f32,
    pub cloud_mid_pct: f32,
    pub cloud_high_pct: f32,
    pub cloud_total_pct: f32,
    /// Horizon corridor (`35..175 km` along solar azimuth) cloud deck estimates (`0..100%`)
    pub gate_low_pct: f32,
    pub gate_mid_pct: f32,
    pub gate_high_pct: f32,
    pub precip_mm_hr: f32,
    pub precip_prob_pct: Option<f32>,
    pub snow_cm_hr: f32,
    pub temp_c: Option<f32>,
    pub dewpoint_c: Option<f32>,
    pub wind_kmh: Option<f32>,
    pub visibility_m: Option<f32>,
    pub ceiling_agl_m: Option<f32>,
    pub inversion_top_asl_m: Option<f32>,
    pub inversion_strength_k: Option<f32>,
    pub aod_550: Option<f32>,
    pub dust_ugm3: Option<f32>,
    pub ozone_du: Option<f32>,
    /// Ensemble spread if this provider is itself a multi-member ensemble (e.g. GEFS `gespr`).
    pub internal_cloud_spread_pct: Option<f32>,
}

/// Spherical destination point `(lat, lon)` with proper longitude wrapping (`[-180, 180]`).
pub fn destination_spherical(lat_deg: f64, lon_deg: f64, az_deg: f64, dist_km: f64) -> (f64, f64) {
    let r = 6371.0088;
    let delta = dist_km / r;
    let theta = az_deg.to_radians();
    let phi1 = lat_deg.to_radians();
    let lam1 = lon_deg.to_radians();

    let sin_phi2 = phi1.sin() * delta.cos() + phi1.cos() * delta.sin() * theta.cos();
    let phi2 = sin_phi2.clamp(-1.0, 1.0).asin();
    let y = theta.sin() * delta.sin() * phi1.cos();
    let x = delta.cos() - phi1.sin() * phi2.sin();
    let mut lam2 = (lam1 + y.atan2(x)).to_degrees();
    while lam2 > 180.0 {
        lam2 -= 360.0;
    }
    while lam2 < -180.0 {
        lam2 += 360.0;
    }
    (phi2.to_degrees().clamp(-89.9, 89.9), lam2)
}

fn sample_corridor_avg(
    field: Option<&DecodedGrib2Field>,
    lat: f64,
    lon: f64,
    sun_az_deg: f64,
    dists_km: &[f64],
    scale: f64,
) -> Option<f32> {
    let f = field?;
    let mut sum = 0.0;
    let mut n = 0usize;
    for &d in dists_km {
        let (plat, plon) = if d <= 0.1 {
            (lat, lon)
        } else {
            destination_spherical(lat, lon, sun_az_deg, d)
        };
        if let Some(v) = f.sample_latlon(plat, plon) {
            sum += v * scale;
            n += 1;
        }
    }
    if n > 0 {
        Some((sum / n as f64) as f32)
    } else {
        None
    }
}

/// Standard atmospheric lapse-rate adjustment (`-6.5 °C/km`) when a coarse model's surface
/// orography (`model_sfc_elev_m`) differs from the actual photography target elevation.
fn lapse_adjust_temp(
    temp_c: Option<f32>,
    model_sfc_elev_m: Option<f32>,
    target_elev_m: Option<f64>,
) -> Option<f32> {
    let t = temp_c?;
    if let (Some(msfc), Some(telev)) = (model_sfc_elev_m, target_elev_m) {
        if msfc.is_finite() && telev.is_finite() {
            let dz_m = (telev as f32 - msfc).clamp(-2800.0, 2800.0);
            return Some(t - 0.0065 * dz_m);
        }
    }
    Some(t)
}

/// Infers whether a decoded cloud-fraction grid is encoded in `0..1` (returns `100.0`) or `0..100`
/// (returns `1.0`) by inspecting the **entire grid's maximum finite value** rather than a single
/// point (eliminating 100× clear-sky spikes when a point happens to have `0.8%` cloud cover!).
fn field_pct_scale(field: Option<&DecodedGrib2Field>) -> f64 {
    let Some(f) = field else {
        return 1.0;
    };
    let mut max_v = 0.0_f32;
    // Stride across grid for speed on large grids while catching any >1.5% cloud deck anywhere on Earth
    let stride = (f.values.len() / 4096).max(1);
    for &v in f.values.iter().step_by(stride) {
        if v.is_finite() && v > max_v {
            max_v = v;
            if max_v > 1.5 {
                return 1.0;
            }
        }
    }
    if max_v > 0.0 && max_v <= 1.05 {
        100.0
    } else {
        1.0
    }
}

/// Parses accumulation window duration in hours from a NOAA `.idx` `fcst_info` string such as
/// `"0-1 hour acc fcst"`, `"1-7 hour acc fcst"`, or `"6-18 hour acc fcst"`.
fn parse_accum_hours(fcst_info: &str) -> f32 {
    let lower = fcst_info.to_ascii_lowercase();
    for tok in lower.split_whitespace() {
        if let Some((a, b)) = tok.split_once('-') {
            if let (Ok(h0), Ok(h1)) = (a.parse::<f32>(), b.parse::<f32>()) {
                if h1 > h0 {
                    return (h1 - h0).clamp(1.0, 24.0);
                }
            }
        }
    }
    1.0
}

fn is_deterministic_nbm_meta(extra_meta: &str) -> bool {
    let lower = extra_meta.to_ascii_lowercase();
    !lower.contains("prob")
        && !lower.contains("std dev")
        && !lower.contains("percentile")
        && !lower.contains("spread")
}

fn in_conus(lat: f64, lon: f64) -> bool {
    (24.0..=50.5).contains(&lat) && (-126.0..=-66.0).contains(&lon)
}

fn in_hrdps_domain(lat: f64, lon: f64) -> bool {
    (41.5..=70.0).contains(&lat) && (-142.0..=-52.0).contains(&lon)
}

/// Fetches **NOAA NBM 2.5 km** (`noaa-nbm-grib2-pds`, CONUS/AK/HI, Public Domain) calibrated guidance.
pub fn fetch_noaa_nbm_member(
    lat: f64,
    lon: f64,
    sun_az_deg: f64,
    valid_utc: DateTime<Utc>,
    cache_dir: &Path,
) -> Option<ModelCorridorMember> {
    fetch_noaa_nbm_member_at_elev(lat, lon, sun_az_deg, valid_utc, None, cache_dir)
}

pub fn fetch_noaa_nbm_member_at_elev(
    lat: f64,
    lon: f64,
    sun_az_deg: f64,
    valid_utc: DateTime<Utc>,
    target_elev_m: Option<f64>,
    cache_dir: &Path,
) -> Option<ModelCorridorMember> {
    let region = if in_conus(lat, lon) {
        "co"
    } else if (51.0..=72.0).contains(&lat) && (-179.0..=-129.0).contains(&lon) {
        "ak"
    } else if (18.5..=23.0).contains(&lat) && (-161.0..=-154.0).contains(&lon) {
        "hi"
    } else {
        return None;
    };

    let now_utc = Utc::now();
    let lead_from_now = ((valid_utc - now_utc).num_minutes() as f64) / 60.0;
    if !(-3.0..=240.0).contains(&lead_from_now) {
        return None;
    }

    let elev_tag = target_elev_m.map(|e| (e / 50.0).round() as i32).unwrap_or(-999);
    let cache_key = format!(
        "prov_nbm_v2_{}_{:.2}_{:.2}_{:.0}_{}_{}",
        region,
        lat,
        lon,
        sun_az_deg,
        elev_tag,
        valid_utc.format("%Y%m%d%H")
    );
    if let Some(cached) = cache::get_json::<ModelCorridorMember>(cache_dir, &cache_key, 1800) {
        return Some(cached);
    }

    let base_hour = Utc
        .with_ymd_and_hms(
            now_utc.year(),
            now_utc.month(),
            now_utc.day(),
            now_utc.hour(),
            0,
            0,
        )
        .single()?;

    let agent = cache::http_client();
    let mut chosen: Option<(String, String, f32)> = None;
    for back_h in 1i64..=4 {
        let run = base_hour - Duration::hours(back_h);
        let raw_lead = ((valid_utc - run).num_minutes() as f64 / 60.0).round() as i64;
        if !(1..=240).contains(&raw_lead) {
            continue;
        }
        // NBM core is hourly 1..=36h, 3-hourly 39..=192h, 6-hourly 198..=240h
        let fhr = if raw_lead <= 36 {
            raw_lead
        } else if raw_lead <= 192 {
            ((raw_lead + 1) / 3) * 3
        } else {
            ((raw_lead + 3) / 6) * 6
        };
        let url = format!(
            "https://noaa-nbm-grib2-pds.s3.amazonaws.com/blend.{}/{:02}/core/blend.t{:02}z.core.f{:03}.{}.grib2",
            run.format("%Y%m%d"),
            run.hour(),
            run.hour(),
            fhr,
            region
        );
        let idx_url = format!("{}.idx", url);
        if let Ok(resp) = agent.get(&idx_url).call() {
            if let Ok(bytes) = cache::read_bounded(resp.into_reader(), 1024 * 1024) {
                if let Ok(txt) = String::from_utf8(bytes) {
                    if !txt.is_empty() {
                        chosen = Some((url, txt, fhr as f32));
                        break;
                    }
                }
            }
        }
    }

    let (grib_url, idx_txt, lead_h) = chosen?;
    let entries = parse_noaa_idx(&idx_txt);
    let wanted: &[(&str, &str, &str)] = &[
        ("sky", "TCDC", "surface"),
        ("sky_alt", "SKY", "surface"),
        ("vis", "VIS", "surface"),
        ("ceil", "CEIL", "cloud ceiling"),
        ("tmp", "TMP", "2 m above ground"),
        ("dpt", "DPT", "2 m above ground"),
        ("wind", "WIND", "10 m above ground"),
        ("hgt", "HGT", "surface"),
    ];
    let mut specs = Vec::new();
    for &(key, var, lvl) in wanted {
        if let Some(e) = entries.iter().find(|e| {
            e.var == var
                && e.level.to_ascii_lowercase().contains(lvl)
                && is_deterministic_nbm_meta(&e.extra_meta)
        }) {
            specs.push(ByteRangeSpec {
                key: key.to_string(),
                start: e.start,
                end: e.end,
                sub_index: e.sub_index,
            });
        }
    }
    // Select deterministic APCP with shortest accumulation window (avoiding `prob >0.254` / `ens std dev`!)
    let apcp_entry = entries
        .iter()
        .filter(|e| {
            e.var == "APCP"
                && e.level.to_ascii_lowercase().contains("surface")
                && is_deterministic_nbm_meta(&e.extra_meta)
        })
        .min_by(|a, b| {
            parse_accum_hours(&a.fcst_info)
                .partial_cmp(&parse_accum_hours(&b.fcst_info))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    let apcp_accum_h = apcp_entry
        .map(|e| parse_accum_hours(&e.fcst_info))
        .unwrap_or(1.0);
    if let Some(e) = apcp_entry {
        specs.push(ByteRangeSpec {
            key: "apcp".to_string(),
            start: e.start,
            end: e.end,
            sub_index: e.sub_index,
        });
    }
    // Also grab calibrated NBM PoP (`APCP` `prob >0.254` shortest window)
    if let Some(e) = entries
        .iter()
        .filter(|e| {
            e.var == "APCP"
                && e.level.to_ascii_lowercase().contains("surface")
                && e.extra_meta.to_ascii_lowercase().contains("prob >0.254")
        })
        .min_by(|a, b| {
            parse_accum_hours(&a.fcst_info)
                .partial_cmp(&parse_accum_hours(&b.fcst_info))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    {
        specs.push(ByteRangeSpec {
            key: "pop_prob".to_string(),
            start: e.start,
            end: e.end,
            sub_index: e.sub_index,
        });
    }

    if specs.is_empty() {
        return None;
    }

    let fields = fetch_grib2_ranges_parallel(&grib_url, &specs);
    let sky_field = fields.get("sky").or_else(|| fields.get("sky_alt"));
    let total_sky = sample_corridor_avg(sky_field, lat, lon, sun_az_deg, &[0.0], 1.0)?
        .clamp(0.0, 100.0);
    let gate_sky = sample_corridor_avg(
        sky_field,
        lat,
        lon,
        sun_az_deg,
        &[35.0, 75.0, 125.0, 175.0],
        1.0,
    )
    .unwrap_or(total_sky)
    .clamp(0.0, 100.0);
    let precip_mm = sample_corridor_avg(fields.get("apcp"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .map(|v| (v / apcp_accum_h.max(1.0)).max(0.0))
        .unwrap_or(0.0);
    let pop_prob = sample_corridor_avg(fields.get("pop_prob"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .map(|v| v.clamp(0.0, 100.0));
    let vis_m = sample_corridor_avg(fields.get("vis"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .map(|v| v.clamp(100.0, 40_000.0));
    let ceil_m = sample_corridor_avg(fields.get("ceil"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .filter(|&c| c > 10.0 && c < 15_000.0);
    let model_sfc_elev_m = sample_corridor_avg(fields.get("hgt"), lat, lon, sun_az_deg, &[0.0], 1.0);
    let temp_c = lapse_adjust_temp(
        sample_corridor_avg(fields.get("tmp"), lat, lon, sun_az_deg, &[0.0], 1.0)
            .map(|k| k - 273.15),
        model_sfc_elev_m,
        target_elev_m,
    );
    let dew_c = lapse_adjust_temp(
        sample_corridor_avg(fields.get("dpt"), lat, lon, sun_az_deg, &[0.0], 1.0)
            .map(|k| k - 273.15),
        model_sfc_elev_m,
        target_elev_m,
    );
    let wind_kmh = sample_corridor_avg(fields.get("wind"), lat, lon, sun_az_deg, &[0.0], 3.6);

    // Infer low/mid/high partition ratios cleanly (never zeroing gate clouds when overhead is 0%!)
    let (r_low, r_mid, r_high) = match ceil_m {
        Some(c) if c < 2400.0 => (1.0_f32, 0.45_f32, 0.25_f32),
        Some(c) if c < 6000.0 => (0.25, 0.85, 0.40),
        _ => (0.35, 0.45, 0.60),
    };
    let low_pct = (total_sky * r_low).clamp(0.0, 100.0);
    let mid_pct = (total_sky * r_mid).clamp(0.0, 100.0);
    let high_pct = (total_sky * r_high).clamp(0.0, 100.0);
    // For the distant horizon gate, use the ceiling-informed ratios when overhead is cloudy,
    // or balanced default ratios `(0.45, 0.45, 0.55)` when overhead is clear so a distant cloud wall is preserved!
    let (gr_low, gr_mid, gr_high) = if total_sky >= 10.0 {
        (r_low, r_mid, r_high)
    } else {
        (0.45_f32, 0.45_f32, 0.55_f32)
    };

    let member = ModelCorridorMember {
        family: ModelFamily::NoaaNbm,
        model_name: "NOAA NBM 2.5km".to_string(),
        resolution_km: 2.5,
        lead_hours: lead_h,
        cloud_low_pct: low_pct,
        cloud_mid_pct: mid_pct,
        cloud_high_pct: high_pct,
        cloud_total_pct: total_sky,
        gate_low_pct: (gate_sky * gr_low).clamp(0.0, 100.0),
        gate_mid_pct: (gate_sky * gr_mid).clamp(0.0, 100.0),
        gate_high_pct: (gate_sky * gr_high).clamp(0.0, 100.0),
        precip_mm_hr: precip_mm,
        precip_prob_pct: pop_prob,
        snow_cm_hr: if temp_c.unwrap_or(5.0) <= 0.5 && precip_mm > 0.05 {
            precip_mm * 0.9
        } else {
            0.0
        },
        temp_c,
        dewpoint_c: dew_c,
        wind_kmh,
        visibility_m: vis_m,
        ceiling_agl_m: ceil_m,
        inversion_top_asl_m: None,
        inversion_strength_k: None,
        aod_550: None,
        dust_ugm3: None,
        ozone_du: None,
        internal_cloud_spread_pct: None,
    };
    cache::put_json(cache_dir, &cache_key, &member);
    Some(member)
}

/// Fetches **NOAA NAM Nest 3 km** (`noaa-nam-pds`, CONUS, 0–60h, Public Domain) — an independent
/// mesoscale physics core vs. HRRR WRF.
pub fn fetch_noaa_nam_nest_member(
    lat: f64,
    lon: f64,
    sun_az_deg: f64,
    valid_utc: DateTime<Utc>,
    cache_dir: &Path,
) -> Option<ModelCorridorMember> {
    fetch_noaa_nam_nest_member_at_elev(lat, lon, sun_az_deg, valid_utc, None, cache_dir)
}

pub fn fetch_noaa_nam_nest_member_at_elev(
    lat: f64,
    lon: f64,
    sun_az_deg: f64,
    valid_utc: DateTime<Utc>,
    target_elev_m: Option<f64>,
    cache_dir: &Path,
) -> Option<ModelCorridorMember> {
    if !in_conus(lat, lon) {
        return None;
    }
    let now_utc = Utc::now();
    let lead_now = ((valid_utc - now_utc).num_minutes() as f64) / 60.0;
    if !(-3.0..=60.0).contains(&lead_now) {
        return None;
    }
    let elev_tag = target_elev_m.map(|e| (e / 50.0).round() as i32).unwrap_or(-999);
    let cache_key = format!(
        "prov_namnest_v2_{:.2}_{:.2}_{:.0}_{}_{}",
        lat,
        lon,
        sun_az_deg,
        elev_tag,
        valid_utc.format("%Y%m%d%H")
    );
    if let Some(cached) = cache::get_json::<ModelCorridorMember>(cache_dir, &cache_key, 2400) {
        return Some(cached);
    }

    // NAM Nest runs 00/06/12/18 UTC to +60h
    let cyc_base_h = (now_utc.hour() / 6) * 6;
    let base_cyc = Utc
        .with_ymd_and_hms(now_utc.year(), now_utc.month(), now_utc.day(), cyc_base_h, 0, 0)
        .single()?;
    let agent = cache::http_client();
    let mut chosen: Option<(String, String, f32)> = None;
    for step in 0i64..=2 {
        let run = base_cyc - Duration::hours(step * 6);
        let fhr = ((valid_utc - run).num_minutes() as f64 / 60.0).round() as i64;
        if !(1..=60).contains(&fhr) {
            continue;
        }
        let url = format!(
            "https://noaa-nam-pds.s3.amazonaws.com/nam.{}/nam.t{:02}z.conusnest.hiresf{:02}.tm00.grib2",
            run.format("%Y%m%d"),
            run.hour(),
            fhr
        );
        let idx_url = format!("{}.idx", url);
        if let Ok(resp) = agent.get(&idx_url).call() {
            if let Ok(bytes) = cache::read_bounded(resp.into_reader(), 1024 * 1024) {
                if let Ok(txt) = String::from_utf8(bytes) {
                    if !txt.is_empty() {
                        chosen = Some((url, txt, fhr as f32));
                        break;
                    }
                }
            }
        }
    }

    let (grib_url, idx_txt, lead_h) = chosen?;
    let entries = parse_noaa_idx(&idx_txt);
    let wanted: &[(&str, &str, &str)] = &[
        ("lcdc", "LCDC", "low cloud layer"),
        ("mcdc", "MCDC", "middle cloud layer"),
        ("hcdc", "HCDC", "high cloud layer"),
        ("tcdc", "TCDC", "entire atmosphere"),
        ("prate", "PRATE", "surface"),
        ("tmp2m", "TMP", "2 m above ground"),
        ("dpt2m", "DPT", "2 m above ground"),
        ("vis", "VIS", "surface"),
        ("hgt", "HGT", "surface"),
        ("t925", "TMP", "925 mb"),
        ("t850", "TMP", "850 mb"),
    ];
    let mut specs = Vec::new();
    for &(key, var, lvl) in wanted {
        if let Some(e) = entries
            .iter()
            .find(|e| e.var == var && e.level.to_ascii_lowercase().contains(lvl))
        {
            specs.push(ByteRangeSpec {
                key: key.to_string(),
                start: e.start,
                end: e.end,
                sub_index: e.sub_index,
            });
        }
    }
    if specs.is_empty() {
        return None;
    }

    let fields = fetch_grib2_ranges_parallel(&grib_url, &specs);
    let low_opt = sample_corridor_avg(fields.get("lcdc"), lat, lon, sun_az_deg, &[0.0], 1.0);
    let mid_opt = sample_corridor_avg(fields.get("mcdc"), lat, lon, sun_az_deg, &[0.0], 1.0);
    let high_opt = sample_corridor_avg(fields.get("hcdc"), lat, lon, sun_az_deg, &[0.0], 1.0);
    let tot_opt = sample_corridor_avg(fields.get("tcdc"), lat, lon, sun_az_deg, &[0.0], 1.0);
    // Require at least one cloud field to succeed so failed HTTP chunks never masquerade as 0% clear sky!
    if low_opt.is_none() && mid_opt.is_none() && high_opt.is_none() && tot_opt.is_none() {
        return None;
    }
    let low = low_opt.unwrap_or(0.0).clamp(0.0, 100.0);
    let mid = mid_opt.unwrap_or(0.0).clamp(0.0, 100.0);
    let high = high_opt.unwrap_or(0.0).clamp(0.0, 100.0);
    let tot = tot_opt
        .unwrap_or_else(|| low.max(mid).max(high))
        .clamp(0.0, 100.0);

    let g_dists = [35.0, 75.0, 125.0, 175.0];
    let g_low = sample_corridor_avg(fields.get("lcdc"), lat, lon, sun_az_deg, &g_dists, 1.0)
        .unwrap_or(low)
        .clamp(0.0, 100.0);
    let g_mid = sample_corridor_avg(fields.get("mcdc"), lat, lon, sun_az_deg, &g_dists, 1.0)
        .unwrap_or(mid)
        .clamp(0.0, 100.0);
    let g_high = sample_corridor_avg(fields.get("hcdc"), lat, lon, sun_az_deg, &g_dists, 1.0)
        .unwrap_or(high)
        .clamp(0.0, 100.0);

    let prate_mm = sample_corridor_avg(fields.get("prate"), lat, lon, sun_az_deg, &[0.0], 3600.0)
        .unwrap_or(0.0)
        .max(0.0);
    let model_sfc_elev_m = sample_corridor_avg(fields.get("hgt"), lat, lon, sun_az_deg, &[0.0], 1.0);
    let temp_c = lapse_adjust_temp(
        sample_corridor_avg(fields.get("tmp2m"), lat, lon, sun_az_deg, &[0.0], 1.0)
            .map(|k| k - 273.15),
        model_sfc_elev_m,
        target_elev_m,
    );
    let dew_c = lapse_adjust_temp(
        sample_corridor_avg(fields.get("dpt2m"), lat, lon, sun_az_deg, &[0.0], 1.0)
            .map(|k| k - 273.15),
        model_sfc_elev_m,
        target_elev_m,
    );
    let vis_m = sample_corridor_avg(fields.get("vis"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .map(|v| v.clamp(100.0, 40_000.0));

    // Guard subterranean 925/850 mb extrapolation over high-elevation mountain terrain!
    let eff_sfc_elev_m = target_elev_m
        .map(|e| e as f32)
        .or(model_sfc_elev_m)
        .unwrap_or(0.0);
    let inv_k = if eff_sfc_elev_m < 1400.0 {
        match (
            sample_corridor_avg(fields.get("t925"), lat, lon, sun_az_deg, &[0.0], 1.0),
            sample_corridor_avg(fields.get("t850"), lat, lon, sun_az_deg, &[0.0], 1.0),
        ) {
            (Some(t925), Some(t850)) if t850 > t925 => Some((t850 - t925).clamp(0.0, 15.0)),
            _ => None,
        }
    } else {
        None
    };

    let member = ModelCorridorMember {
        family: ModelFamily::NoaaNamNest,
        model_name: "NOAA NAM Nest 3km".to_string(),
        resolution_km: 3.0,
        lead_hours: lead_h,
        cloud_low_pct: low,
        cloud_mid_pct: mid,
        cloud_high_pct: high,
        cloud_total_pct: tot,
        gate_low_pct: g_low,
        gate_mid_pct: g_mid,
        gate_high_pct: g_high,
        precip_mm_hr: prate_mm,
        precip_prob_pct: None,
        snow_cm_hr: if temp_c.unwrap_or(5.0) <= 0.5 && prate_mm > 0.05 {
            prate_mm * 0.9
        } else {
            0.0
        },
        temp_c,
        dewpoint_c: dew_c,
        wind_kmh: None,
        visibility_m: vis_m,
        ceiling_agl_m: None,
        inversion_top_asl_m: inv_k.map(|_| 1460.0),
        inversion_strength_k: inv_k,
        aod_550: None,
        dust_ugm3: None,
        ozone_du: None,
        internal_cloud_spread_pct: None,
    };
    cache::put_json(cache_dir, &cache_key, &member);
    Some(member)
}

/// Fetches **NOAA GFS 0.25°** (`noaa-gfs-bdp-pds`, global, Public Domain) for commercial-safe global clouds & ozone.
pub fn fetch_noaa_gfs_member(
    lat: f64,
    lon: f64,
    sun_az_deg: f64,
    valid_utc: DateTime<Utc>,
    cache_dir: &Path,
) -> Option<ModelCorridorMember> {
    fetch_noaa_gfs_member_at_elev(lat, lon, sun_az_deg, valid_utc, None, cache_dir)
}

pub fn fetch_noaa_gfs_member_at_elev(
    lat: f64,
    lon: f64,
    sun_az_deg: f64,
    valid_utc: DateTime<Utc>,
    target_elev_m: Option<f64>,
    cache_dir: &Path,
) -> Option<ModelCorridorMember> {
    let now_utc = Utc::now();
    let lead_now = ((valid_utc - now_utc).num_minutes() as f64) / 60.0;
    if !(-6.0..=240.0).contains(&lead_now) {
        return None;
    }
    let elev_tag = target_elev_m.map(|e| (e / 50.0).round() as i32).unwrap_or(-999);
    let cache_key = format!(
        "prov_gfs_v2_{:.2}_{:.2}_{:.0}_{}_{}",
        lat,
        lon,
        sun_az_deg,
        elev_tag,
        valid_utc.format("%Y%m%d%H")
    );
    if let Some(cached) = cache::get_json::<ModelCorridorMember>(cache_dir, &cache_key, 3600) {
        return Some(cached);
    }

    let cyc_base_h = (now_utc.hour() / 6) * 6;
    let base_cyc = Utc
        .with_ymd_and_hms(now_utc.year(), now_utc.month(), now_utc.day(), cyc_base_h, 0, 0)
        .single()?;
    let agent = cache::http_client();
    let mut chosen: Option<(String, String, f32)> = None;
    for step in 1i64..=3 {
        let run = base_cyc - Duration::hours(step * 6);
        let raw_f = ((valid_utc - run).num_minutes() as f64 / 60.0).round() as i64;
        if !(1..=240).contains(&raw_f) {
            continue;
        }
        let fhr = if raw_f <= 120 {
            raw_f
        } else {
            ((raw_f + 1) / 3) * 3
        };
        let url = format!(
            "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{}/{:02}/atmos/gfs.t{:02}z.pgrb2.0p25.f{:03}",
            run.format("%Y%m%d"),
            run.hour(),
            run.hour(),
            fhr
        );
        let idx_url = format!("{}.idx", url);
        if let Ok(resp) = agent.get(&idx_url).call() {
            if let Ok(bytes) = cache::read_bounded(resp.into_reader(), 1024 * 1024) {
                if let Ok(txt) = String::from_utf8(bytes) {
                    if !txt.is_empty() {
                        chosen = Some((url, txt, fhr as f32));
                        break;
                    }
                }
            }
        }
    }

    let (grib_url, idx_txt, lead_h) = chosen?;
    let entries = parse_noaa_idx(&idx_txt);
    // Modern NOAA GFS v16+ publishes `TCDC:low cloud layer`, `TCDC:middle cloud layer`,
    // `TCDC:high cloud layer` (NOT `LCDC`/`MCDC`/`HCDC`, which silently missed and returned 0%!).
    // Fall back to `LCDC`/`MCDC`/`HCDC` only if `TCDC:* cloud layer` is absent.
    let find_cloud = |primary_var: &str, fallback_var: &str, lvl: &str| {
        entries
            .iter()
            .find(|e| e.var == primary_var && e.level.to_ascii_lowercase().contains(lvl))
            .or_else(|| {
                entries
                    .iter()
                    .find(|e| e.var == fallback_var && e.level.to_ascii_lowercase().contains(lvl))
            })
    };
    let mut specs = Vec::new();
    for (key, e_opt) in [
        ("lcdc", find_cloud("TCDC", "LCDC", "low cloud layer")),
        ("mcdc", find_cloud("TCDC", "MCDC", "middle cloud layer")),
        ("hcdc", find_cloud("TCDC", "HCDC", "high cloud layer")),
        (
            "tcdc",
            entries.iter().find(|e| {
                e.var == "TCDC" && e.level.to_ascii_lowercase().contains("entire atmosphere")
            }),
        ),
        (
            "prate",
            entries
                .iter()
                .find(|e| e.var == "PRATE" && e.level.to_ascii_lowercase().contains("surface")),
        ),
        (
            "tmp2m",
            entries.iter().find(|e| {
                e.var == "TMP" && e.level.to_ascii_lowercase().contains("2 m above ground")
            }),
        ),
        (
            "dpt2m",
            entries.iter().find(|e| {
                e.var == "DPT" && e.level.to_ascii_lowercase().contains("2 m above ground")
            }),
        ),
        (
            "hgt",
            entries
                .iter()
                .find(|e| e.var == "HGT" && e.level.to_ascii_lowercase().contains("surface")),
        ),
        (
            "tozne",
            entries.iter().find(|e| {
                e.var == "TOZNE" && e.level.to_ascii_lowercase().contains("entire atmosphere")
            }),
        ),
    ] {
        if let Some(e) = e_opt {
            specs.push(ByteRangeSpec {
                key: key.to_string(),
                start: e.start,
                end: e.end,
                sub_index: e.sub_index,
            });
        }
    }
    if specs.is_empty() {
        return None;
    }

    let fields = fetch_grib2_ranges_parallel(&grib_url, &specs);
    let low_opt = sample_corridor_avg(fields.get("lcdc"), lat, lon, sun_az_deg, &[0.0], 1.0);
    let mid_opt = sample_corridor_avg(fields.get("mcdc"), lat, lon, sun_az_deg, &[0.0], 1.0);
    let high_opt = sample_corridor_avg(fields.get("hcdc"), lat, lon, sun_az_deg, &[0.0], 1.0);
    let tot_opt = sample_corridor_avg(fields.get("tcdc"), lat, lon, sun_az_deg, &[0.0], 1.0);
    // Fail cleanly if no cloud field was decoded instead of caching fake 0% clear sky!
    if low_opt.is_none() && mid_opt.is_none() && high_opt.is_none() && tot_opt.is_none() {
        return None;
    }
    let low = low_opt.unwrap_or(0.0).clamp(0.0, 100.0);
    let mid = mid_opt.unwrap_or(0.0).clamp(0.0, 100.0);
    let high = high_opt.unwrap_or(0.0).clamp(0.0, 100.0);
    let tot = tot_opt
        .unwrap_or_else(|| low.max(mid).max(high))
        .clamp(0.0, 100.0);
    let g_dists = [40.0, 90.0, 150.0, 210.0];
    let g_low = sample_corridor_avg(fields.get("lcdc"), lat, lon, sun_az_deg, &g_dists, 1.0)
        .unwrap_or(low)
        .clamp(0.0, 100.0);
    let g_mid = sample_corridor_avg(fields.get("mcdc"), lat, lon, sun_az_deg, &g_dists, 1.0)
        .unwrap_or(mid)
        .clamp(0.0, 100.0);
    let g_high = sample_corridor_avg(fields.get("hcdc"), lat, lon, sun_az_deg, &g_dists, 1.0)
        .unwrap_or(high)
        .clamp(0.0, 100.0);

    let prate_mm = sample_corridor_avg(fields.get("prate"), lat, lon, sun_az_deg, &[0.0], 3600.0)
        .unwrap_or(0.0)
        .max(0.0);
    let model_sfc_elev_m = sample_corridor_avg(fields.get("hgt"), lat, lon, sun_az_deg, &[0.0], 1.0);
    let temp_c = lapse_adjust_temp(
        sample_corridor_avg(fields.get("tmp2m"), lat, lon, sun_az_deg, &[0.0], 1.0)
            .map(|k| k - 273.15),
        model_sfc_elev_m,
        target_elev_m,
    );
    let dew_c = lapse_adjust_temp(
        sample_corridor_avg(fields.get("dpt2m"), lat, lon, sun_az_deg, &[0.0], 1.0)
            .map(|k| k - 273.15),
        model_sfc_elev_m,
        target_elev_m,
    );
    let ozone_du = sample_corridor_avg(fields.get("tozne"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .filter(|&o| (180.0..=520.0).contains(&o));

    let member = ModelCorridorMember {
        family: ModelFamily::NoaaGfs,
        model_name: "NOAA GFS 0.25°".to_string(),
        resolution_km: 25.0,
        lead_hours: lead_h,
        cloud_low_pct: low,
        cloud_mid_pct: mid,
        cloud_high_pct: high,
        cloud_total_pct: tot,
        gate_low_pct: g_low,
        gate_mid_pct: g_mid,
        gate_high_pct: g_high,
        precip_mm_hr: prate_mm,
        precip_prob_pct: None,
        snow_cm_hr: if temp_c.unwrap_or(5.0) <= 0.5 && prate_mm > 0.05 {
            prate_mm * 0.9
        } else {
            0.0
        },
        temp_c,
        dewpoint_c: dew_c,
        wind_kmh: None,
        visibility_m: None,
        ceiling_agl_m: None,
        inversion_top_asl_m: None,
        inversion_strength_k: None,
        aod_550: None,
        dust_ugm3: None,
        ozone_du,
        internal_cloud_spread_pct: None,
    };
    cache::put_json(cache_dir, &cache_key, &member);
    Some(member)
}

/// Selects the Total Aerosol 550 nm `AOTK` entry from a NOAA GEFS-Aerosols `.idx` inventory,
/// avoiding species-specific (dust-only / black-carbon) or non-550 nm wavelength records.
fn find_gefs_total_aod_550_entry(entries: &[crate::grib2_common::IdxEntry]) -> Option<&crate::grib2_common::IdxEntry> {
    let is_aotk = |e: &&crate::grib2_common::IdxEntry| {
        e.var == "AOTK" && e.level.to_ascii_lowercase().contains("entire atmosphere")
    };
    // Priority 1: explicit Total Aerosol + 550 nm
    if let Some(e) = entries.iter().filter(is_aotk).find(|e| {
        let m = e.extra_meta.to_ascii_lowercase();
        m.contains("total aerosol") && (m.contains("550") || m.contains("0.55"))
    }) {
        return Some(e);
    }
    // Priority 2: explicit Total Aerosol (any wavelength, typically 550 nm default)
    if let Some(e) = entries
        .iter()
        .filter(is_aotk)
        .find(|e| e.extra_meta.to_ascii_lowercase().contains("total aerosol"))
    {
        return Some(e);
    }
    // Priority 3: explicit 550 nm without single-species tag
    if let Some(e) = entries.iter().filter(is_aotk).find(|e| {
        let m = e.extra_meta.to_ascii_lowercase();
        (m.contains("550") || m.contains("0.55"))
            && !m.contains("dust")
            && !m.contains("black carbon")
            && !m.contains("sea salt")
            && !m.contains("sulfate")
    }) {
        return Some(e);
    }
    // Fallback: first entire-atmosphere AOTK
    entries.iter().find(is_aotk)
}

fn fetch_gefs_aerosol_field(valid_utc: DateTime<Utc>) -> Option<DecodedGrib2Field> {
    let now_utc = Utc::now();
    let lead_now = ((valid_utc - now_utc).num_minutes() as f64) / 60.0;
    if !(-6.0..=120.0).contains(&lead_now) {
        return None;
    }
    let cyc_base_h = (now_utc.hour() / 6) * 6;
    let base_cyc = Utc
        .with_ymd_and_hms(now_utc.year(), now_utc.month(), now_utc.day(), cyc_base_h, 0, 0)
        .single()?;
    let agent = cache::http_client();
    for step in 1i64..=3 {
        let run = base_cyc - Duration::hours(step * 6);
        let raw_f = ((valid_utc - run).num_minutes() as f64 / 60.0).round() as i64;
        if !(0..=120).contains(&raw_f) {
            continue;
        }
        let fhr = ((raw_f + 1) / 3) * 3;
        let url = format!(
            "https://noaa-gefs-pds.s3.amazonaws.com/gefs.{}/{:02}/chem/pgrb2ap25/gefs.chem.t{:02}z.a2d_0p25.f{:03}.grib2",
            run.format("%Y%m%d"),
            run.hour(),
            run.hour(),
            fhr
        );
        let idx_url = format!("{}.idx", url);
        let Ok(resp) = agent.get(&idx_url).call() else {
            continue;
        };
        let Ok(bytes) = cache::read_bounded(resp.into_reader(), 512 * 1024) else {
            continue;
        };
        let Ok(txt) = String::from_utf8(bytes) else {
            continue;
        };
        let entries = parse_noaa_idx(&txt);
        let Some(e) = find_gefs_total_aod_550_entry(&entries) else {
            continue;
        };
        let specs = vec![ByteRangeSpec {
            key: "aotk".to_string(),
            start: e.start,
            end: e.end,
            sub_index: e.sub_index,
        }];
        let mut fields = fetch_grib2_ranges_parallel(&url, &specs);
        if let Some(f) = fields.remove("aotk") {
            return Some(f);
        }
    }
    None
}

/// Fetches **NOAA GEFS-Aerosols** (`noaa-gefs-pds` `chem/` GOCART Total Aerosol 550 nm AOD, Public Domain)
/// — a 100% commercially permitted, zero-API-key global wildfire smoke & dust AOD source.
pub fn fetch_gefs_aerosol_aod(
    lat: f64,
    lon: f64,
    valid_utc: DateTime<Utc>,
    cache_dir: &Path,
) -> Option<f32> {
    let now_utc = Utc::now();
    let lead_now = ((valid_utc - now_utc).num_minutes() as f64) / 60.0;
    if !(-6.0..=120.0).contains(&lead_now) {
        return None;
    }
    let cache_key = format!(
        "prov_gefs_chem_v2_{:.1}_{:.1}_{}",
        lat,
        lon,
        valid_utc.format("%Y%m%d%H")
    );
    if let Some(cached) = cache::get_json::<f32>(cache_dir, &cache_key, 3600) {
        return Some(cached);
    }
    let field = fetch_gefs_aerosol_field(valid_utc)?;
    let aod = field
        .sample_latlon(lat, lon)
        .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 5.0)?;
    let aod_f32 = aod as f32;
    cache::put_json(cache_dir, &cache_key, &aod_f32);
    Some(aod_f32)
}

/// Samples **NOAA GEFS-Aerosols** 550 nm AOD along the solar corridor (`[0, 60, 130, 200] km`)
/// so wildfire smoke walls upwind of the horizon are captured even when local air is clean!
pub fn fetch_gefs_aerosol_corridor_aod(
    lat: f64,
    lon: f64,
    sun_az_deg: f64,
    valid_utc: DateTime<Utc>,
    cache_dir: &Path,
) -> Option<(f32, f32)> {
    let cache_key = format!(
        "prov_gefs_chem_corr_v2_{:.1}_{:.1}_{:.0}_{}",
        lat,
        lon,
        sun_az_deg,
        valid_utc.format("%Y%m%d%H")
    );
    if let Some(cached) = cache::get_json::<(f32, f32)>(cache_dir, &cache_key, 3600) {
        return Some(cached);
    }
    let field = fetch_gefs_aerosol_field(valid_utc)?;
    let local = field
        .sample_latlon(lat, lon)
        .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 5.0)? as f32;
    let corridor = sample_corridor_avg(
        Some(&field),
        lat,
        lon,
        sun_az_deg,
        &[0.0, 60.0, 130.0, 200.0],
        1.0,
    )
    .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 5.0)
    .unwrap_or(local);
    let pair = (local, corridor);
    cache::put_json(cache_dir, &cache_key, &pair);
    Some(pair)
}

/// Fetches **ECMWF Open Data IFS (0.25°) or AIFS Single (0.25° AI)** directly from AWS S3
/// (`ecmwf-forecasts`, CC-BY-4.0 commercial-safe with attribution) using `.index` NDJSON byte ranges.
pub fn fetch_ecmwf_open_data_member(
    lat: f64,
    lon: f64,
    sun_az_deg: f64,
    valid_utc: DateTime<Utc>,
    is_aifs: bool,
    cache_dir: &Path,
) -> Option<ModelCorridorMember> {
    fetch_ecmwf_open_data_member_at_elev(lat, lon, sun_az_deg, valid_utc, is_aifs, None, cache_dir)
}

pub fn fetch_ecmwf_open_data_member_at_elev(
    lat: f64,
    lon: f64,
    sun_az_deg: f64,
    valid_utc: DateTime<Utc>,
    is_aifs: bool,
    target_elev_m: Option<f64>,
    cache_dir: &Path,
) -> Option<ModelCorridorMember> {
    let now_utc = Utc::now();
    let lead_now = ((valid_utc - now_utc).num_minutes() as f64) / 60.0;
    if !(-6.0..=240.0).contains(&lead_now) {
        return None;
    }
    let tag = if is_aifs { "aifs" } else { "ifs" };
    let elev_tag = target_elev_m.map(|e| (e / 50.0).round() as i32).unwrap_or(-999);
    let cache_key = format!(
        "prov_ecmwf_{}_v2_{:.2}_{:.2}_{:.0}_{}_{}",
        tag,
        lat,
        lon,
        sun_az_deg,
        elev_tag,
        valid_utc.format("%Y%m%d%H")
    );
    if let Some(cached) = cache::get_json::<ModelCorridorMember>(cache_dir, &cache_key, 3600) {
        return Some(cached);
    }

    let cyc_base_h = (now_utc.hour() / 6) * 6;
    let base_cyc = Utc
        .with_ymd_and_hms(now_utc.year(), now_utc.month(), now_utc.day(), cyc_base_h, 0, 0)
        .single()?;
    let agent = cache::http_client();
    let model_dir = if is_aifs { "aifs-single" } else { "ifs" };

    let mut chosen: Option<(DateTime<Utc>, String, i64, &'static str, String, String)> = None;
    for back in 1i64..=4 {
        let run = base_cyc - Duration::hours(back * 6);
        let raw_f = ((valid_utc - run).num_minutes() as f64 / 60.0).round() as i64;
        if !(0..=240).contains(&raw_f) {
            continue;
        }
        // ECMWF Open Data stream & step schedule:
        // - `aifs-single`: ALWAYS stream `"oper"` on all 4 cycles (`00/06/12/18z`), 6-hourly steps!
        // - `ifs`: `"oper"` on 00/12z (3-hourly <=144h, 6-hourly 150..=240h), `"scda"` on 06/18z (3-hourly <=90h ONLY!).
        let stream: &'static str = if is_aifs {
            "oper"
        } else if run.hour() == 0 || run.hour() == 12 {
            "oper"
        } else {
            "scda"
        };
        if !is_aifs && stream == "scda" && raw_f > 90 {
            continue;
        }
        let step_inc = if is_aifs || raw_f > 144 { 6i64 } else { 3i64 };
        let step_h = ((raw_f + step_inc / 2) / step_inc) * step_inc;
        if !is_aifs && stream == "scda" && step_h > 90 {
            continue;
        }
        let fname = format!(
            "{}{:02}0000-{}h-{}-fc",
            run.format("%Y%m%d"),
            run.hour(),
            step_h,
            stream
        );
        let base_url = format!(
            "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/{}/{:02}z/{}/0p25/{}/{}",
            run.format("%Y%m%d"),
            run.hour(),
            model_dir,
            stream,
            fname
        );
        let idx_url = format!("{}.index", base_url);
        if let Ok(resp) = agent.get(&idx_url).call() {
            if let Ok(bytes) = cache::read_bounded(resp.into_reader(), 512 * 1024) {
                if let Ok(txt) = String::from_utf8(bytes) {
                    if !txt.is_empty() {
                        chosen = Some((
                            run,
                            format!("{}.grib2", base_url),
                            step_h,
                            stream,
                            txt,
                            model_dir.to_string(),
                        ));
                        break;
                    }
                }
            }
        }
    }

    let (run, grib_url, step_h, stream, idx_txt, mdir) = chosen?;
    let lead_h = step_h as f32;
    let entries = parse_ecmwf_index(&idx_txt);
    let wanted: &[(&str, &str)] = &[
        ("lcc", "lcc"),
        ("mcc", "mcc"),
        ("hcc", "hcc"),
        ("tcc", "tcc"),
        ("t2m", "2t"),
        ("d2m", "2d"),
        ("tp", "tp"),
        ("z", "z"),
    ];
    let mut specs = Vec::new();
    for &(key, param) in wanted {
        if let Some(e) = entries
            .iter()
            .find(|e| e.param == param && (e.levtype == "sfc" || e.levtype.is_empty()))
        {
            specs.push(ByteRangeSpec {
                key: key.to_string(),
                start: e.offset,
                end: Some(e.offset + e.length.saturating_sub(1)),
                sub_index: 0,
            });
        }
    }
    if specs.is_empty() {
        return None;
    }

    let fields = fetch_grib2_ranges_parallel(&grib_url, &specs);
    // Determine 0..1 vs 0..100 from each decoded grid's global maximum (NOT the single point!)
    let tcc_scale = field_pct_scale(fields.get("tcc"));
    let lcc_scale = field_pct_scale(fields.get("lcc"));
    let mcc_scale = field_pct_scale(fields.get("mcc"));
    let hcc_scale = field_pct_scale(fields.get("hcc"));

    let tot = sample_corridor_avg(fields.get("tcc"), lat, lon, sun_az_deg, &[0.0], tcc_scale)?
        .clamp(0.0, 100.0);
    let low = sample_corridor_avg(fields.get("lcc"), lat, lon, sun_az_deg, &[0.0], lcc_scale)
        .map(|v| v.clamp(0.0, 100.0))
        .unwrap_or(tot * 0.45);
    let mid = sample_corridor_avg(fields.get("mcc"), lat, lon, sun_az_deg, &[0.0], mcc_scale)
        .map(|v| v.clamp(0.0, 100.0))
        .unwrap_or(tot * 0.45);
    let high = sample_corridor_avg(fields.get("hcc"), lat, lon, sun_az_deg, &[0.0], hcc_scale)
        .map(|v| v.clamp(0.0, 100.0))
        .unwrap_or(tot * 0.55);

    let g_dists = [40.0, 90.0, 150.0, 210.0];
    let g_tot =
        sample_corridor_avg(fields.get("tcc"), lat, lon, sun_az_deg, &g_dists, tcc_scale)
            .map(|v| v.clamp(0.0, 100.0))
            .unwrap_or(tot);
    let (gr_low, gr_mid, gr_high) = if tot >= 10.0 {
        (low / tot, mid / tot, high / tot)
    } else {
        (0.45, 0.45, 0.55)
    };
    let g_low = sample_corridor_avg(fields.get("lcc"), lat, lon, sun_az_deg, &g_dists, lcc_scale)
        .map(|v| v.clamp(0.0, 100.0))
        .unwrap_or((g_tot * gr_low).clamp(0.0, 100.0));
    let g_mid = sample_corridor_avg(fields.get("mcc"), lat, lon, sun_az_deg, &g_dists, mcc_scale)
        .map(|v| v.clamp(0.0, 100.0))
        .unwrap_or((g_tot * gr_mid).clamp(0.0, 100.0));
    let g_high =
        sample_corridor_avg(fields.get("hcc"), lat, lon, sun_az_deg, &g_dists, hcc_scale)
            .map(|v| v.clamp(0.0, 100.0))
            .unwrap_or((g_tot * gr_high).clamp(0.0, 100.0));

    let model_sfc_elev_m =
        sample_corridor_avg(fields.get("z"), lat, lon, sun_az_deg, &[0.0], 1.0 / 9.80665);
    let temp_c = lapse_adjust_temp(
        sample_corridor_avg(fields.get("t2m"), lat, lon, sun_az_deg, &[0.0], 1.0)
            .map(|k| k - 273.15),
        model_sfc_elev_m,
        target_elev_m,
    );
    let dew_c = lapse_adjust_temp(
        sample_corridor_avg(fields.get("d2m"), lat, lon, sun_az_deg, &[0.0], 1.0)
            .map(|k| k - 273.15),
        model_sfc_elev_m,
        target_elev_m,
    );

    // Extract `tp` (cumulative total precipitation since cycle start).
    // ECMWF IFS encodes `tp` in meters (`m`, global max typically 0.01..1.2 m -> scale 1000.0),
    // whereas ECMWF AIFS (`aifs-single`) encodes `tp` in `kg m^-2` (= `mm`, global max typically 10..400 mm -> scale 1.0).
    let tp_scale_for = |field: Option<&DecodedGrib2Field>| -> f64 {
        let gmax = field
            .map(|f| {
                f.values
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .fold(0.0_f32, f32::max) as f64
            })
            .unwrap_or(0.0);
        if gmax > 2.0 {
            1.0
        } else if is_aifs && gmax > 0.5 {
            1.0
        } else {
            1000.0
        }
    };
    let tp_scale = tp_scale_for(fields.get("tp"));
    let tp_now_mm = sample_corridor_avg(fields.get("tp"), lat, lon, sun_az_deg, &[0.0], tp_scale)
        .unwrap_or(0.0)
        .max(0.0);
    let step_inc = if is_aifs || step_h > 144 { 6i64 } else { 3i64 };
    let precip_mm_hr = if tp_now_mm <= 0.15 || step_h <= 0 {
        0.0
    } else if step_h <= step_inc {
        (tp_now_mm / (step_h as f32).max(1.0)).max(0.0)
    } else {
        let prev_step = step_h - step_inc;
        let prev_fname = format!(
            "{}{:02}0000-{}h-{}-fc",
            run.format("%Y%m%d"),
            run.hour(),
            prev_step,
            stream
        );
        let prev_base = format!(
            "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/{}/{:02}z/{}/0p25/{}/{}",
            run.format("%Y%m%d"),
            run.hour(),
            mdir,
            stream,
            prev_fname
        );
        let prev_tp_mm = agent
            .get(&format!("{}.index", prev_base))
            .call()
            .ok()
            .and_then(|r| cache::read_bounded(r.into_reader(), 512 * 1024).ok())
            .and_then(|b| String::from_utf8(b).ok())
            .and_then(|txt| {
                let pe = parse_ecmwf_index(&txt);
                let e = pe
                    .iter()
                    .find(|e| e.param == "tp" && (e.levtype == "sfc" || e.levtype.is_empty()))?;
                let pf = fetch_grib2_ranges_parallel(
                    &format!("{}.grib2", prev_base),
                    &[ByteRangeSpec {
                        key: "tp".to_string(),
                        start: e.offset,
                        end: Some(e.offset + e.length.saturating_sub(1)),
                        sub_index: 0,
                    }],
                );
                let prev_scale = tp_scale_for(pf.get("tp"));
                sample_corridor_avg(pf.get("tp"), lat, lon, sun_az_deg, &[0.0], prev_scale)
            });
        match prev_tp_mm {
            Some(p_mm) => ((tp_now_mm - p_mm).max(0.0)) / (step_inc as f32),
            None => (tp_now_mm / (step_h as f32).max(3.0)).min(2.5),
        }
    };

    let member = ModelCorridorMember {
        family: if is_aifs {
            ModelFamily::EcmwfAifs
        } else {
            ModelFamily::EcmwfIfs
        },
        model_name: if is_aifs {
            "ECMWF AIFS 0.25° AI".to_string()
        } else {
            "ECMWF IFS 0.25°".to_string()
        },
        resolution_km: 25.0,
        lead_hours: lead_h,
        cloud_low_pct: low,
        cloud_mid_pct: mid,
        cloud_high_pct: high,
        cloud_total_pct: tot,
        gate_low_pct: g_low,
        gate_mid_pct: g_mid,
        gate_high_pct: g_high,
        precip_mm_hr,
        precip_prob_pct: None,
        snow_cm_hr: if temp_c.unwrap_or(5.0) <= 0.5 && precip_mm_hr > 0.05 {
            precip_mm_hr * 0.9
        } else {
            0.0
        },
        temp_c,
        dewpoint_c: dew_c,
        wind_kmh: None,
        visibility_m: None,
        ceiling_agl_m: None,
        inversion_top_asl_m: None,
        inversion_strength_k: None,
        aod_550: None,
        dust_ugm3: None,
        ozone_du: None,
        internal_cloud_spread_pct: None,
    };
    cache::put_json(cache_dir, &cache_key, &member);
    Some(member)
}

/// Fetches **MET Norway Locationforecast 2.0** (`api.met.no`, global JSON, CC-BY-4.0 commercial OK).
/// Extremely fast (`<150 ms`), provides global low/mid/high cloud layers + precip + temp/dewpoint
/// with zero API key required (uses identified `User-Agent` per MET Norway Terms of Service).
pub fn fetch_met_norway_member(
    lat: f64,
    lon: f64,
    valid_utc: DateTime<Utc>,
    cache_dir: &Path,
) -> Option<ModelCorridorMember> {
    fetch_met_norway_member_at_elev(lat, lon, valid_utc, None, cache_dir)
}

pub fn fetch_met_norway_member_at_elev(
    lat: f64,
    lon: f64,
    valid_utc: DateTime<Utc>,
    target_elev_m: Option<f64>,
    cache_dir: &Path,
) -> Option<ModelCorridorMember> {
    let now_utc = Utc::now();
    let lead_h = ((valid_utc - now_utc).num_minutes() as f64) / 60.0;
    if !(-6.0..=216.0).contains(&lead_h) {
        return None;
    }
    let alt_m = target_elev_m
        .filter(|e| e.is_finite() && *e >= -100.0 && *e <= 9000.0)
        .map(|e| e.round() as i32);
    let cache_key = match alt_m {
        Some(a) => format!("prov_metno_v2_{:.3}_{:.3}_{}", lat, lon, (a / 50) * 50),
        None => format!("prov_metno_v2_{:.3}_{:.3}", lat, lon),
    };
    let doc: serde_json::Value =
        if let Some(cached) = cache::get_json::<serde_json::Value>(cache_dir, &cache_key, 2400) {
            cached
        } else {
            let url = match alt_m {
                Some(a) => format!(
                    "https://api.met.no/weatherapi/locationforecast/2.0/complete?lat={:.4}&lon={:.4}&altitude={}",
                    lat, lon, a
                ),
                None => format!(
                    "https://api.met.no/weatherapi/locationforecast/2.0/complete?lat={:.4}&lon={:.4}",
                    lat, lon
                ),
            };
            let resp = cache::http_client().get(&url).call().ok()?;
            let bytes = cache::read_bounded(resp.into_reader(), 2 * 1024 * 1024).ok()?;
            let parsed: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
            cache::put_json(cache_dir, &cache_key, &parsed);
            parsed
        };

    let series = doc
        .get("properties")?
        .get("timeseries")?
        .as_array()?;

    // Pick time-closest entry within <= 3 hours of valid_utc
    let best = series
        .iter()
        .filter_map(|item| {
            let ts = item.get("time")?.as_str()?;
            let dt = DateTime::parse_from_rfc3339(ts).ok()?.with_timezone(&Utc);
            let diff = (dt - valid_utc).num_minutes().abs();
            if diff <= 180 {
                Some((diff, item))
            } else {
                None
            }
        })
        .min_by_key(|(d, _)| *d)?
        .1;

    let inst = best.get("data")?.get("instant")?.get("details")?;
    let total = inst
        .get("cloud_area_fraction")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as f32;
    let low = inst
        .get("cloud_area_fraction_low")
        .and_then(|v| v.as_f64())
        .unwrap_or(total as f64 * 0.4) as f32;
    let mid = inst
        .get("cloud_area_fraction_medium")
        .and_then(|v| v.as_f64())
        .unwrap_or(total as f64 * 0.4) as f32;
    let high = inst
        .get("cloud_area_fraction_high")
        .and_then(|v| v.as_f64())
        .unwrap_or(total as f64 * 0.5) as f32;
    let temp_c = inst.get("air_temperature").and_then(|v| v.as_f64()).map(|x| x as f32);
    let dew_c = inst
        .get("dew_point_temperature")
        .and_then(|v| v.as_f64())
        .map(|x| x as f32);
    let wind_kmh = inst
        .get("wind_speed")
        .and_then(|v| v.as_f64())
        .map(|ms| (ms * 3.6) as f32);
    let precip_1h = best
        .get("data")
        .and_then(|d| d.get("next_1_hours"))
        .and_then(|n| n.get("details"))
        .and_then(|d| d.get("precipitation_amount"))
        .and_then(|v| v.as_f64())
        .or_else(|| {
            best.get("data")
                .and_then(|d| d.get("next_6_hours"))
                .and_then(|n| n.get("details"))
                .and_then(|d| d.get("precipitation_amount"))
                .and_then(|v| v.as_f64())
                .map(|v| v / 6.0)
        })
        .unwrap_or(0.0) as f32;
    let pop = best
        .get("data")
        .and_then(|d| d.get("next_1_hours"))
        .and_then(|n| n.get("details"))
        .and_then(|d| d.get("probability_of_precipitation"))
        .and_then(|v| v.as_f64())
        .or_else(|| {
            best.get("data")
                .and_then(|d| d.get("next_6_hours"))
                .and_then(|n| n.get("details"))
                .and_then(|d| d.get("probability_of_precipitation"))
                .and_then(|v| v.as_f64())
        })
        .map(|p| p as f32);

    Some(ModelCorridorMember {
        family: ModelFamily::MetNorway,
        model_name: "MET Norway Locationforecast".to_string(),
        resolution_km: 9.0,
        lead_hours: lead_h.max(0.0) as f32,
        cloud_low_pct: low.clamp(0.0, 100.0),
        cloud_mid_pct: mid.clamp(0.0, 100.0),
        cloud_high_pct: high.clamp(0.0, 100.0),
        cloud_total_pct: total.clamp(0.0, 100.0),
        gate_low_pct: low.clamp(0.0, 100.0),
        gate_mid_pct: mid.clamp(0.0, 100.0),
        gate_high_pct: high.clamp(0.0, 100.0),
        precip_mm_hr: precip_1h.max(0.0),
        precip_prob_pct: pop,
        snow_cm_hr: if temp_c.unwrap_or(5.0) <= 0.5 && precip_1h > 0.05 {
            precip_1h * 0.9
        } else {
            0.0
        },
        temp_c,
        dewpoint_c: dew_c,
        wind_kmh,
        visibility_m: None,
        ceiling_agl_m: None,
        inversion_top_asl_m: None,
        inversion_strength_k: None,
        aod_550: None,
        dust_ugm3: None,
        ozone_du: None,
        internal_cloud_spread_pct: None,
    })
}

/// Fetches **ECCC HRDPS 2.5 km** (`dd.weather.gc.ca`, Open Government Licence – Canada) for
/// North America (`lat >= 41.5`, covering Cascades, Glacier, Olympics, Northern Rockies, Northeast, Canada).
pub fn fetch_eccc_hrdps_member(
    lat: f64,
    lon: f64,
    sun_az_deg: f64,
    valid_utc: DateTime<Utc>,
    cache_dir: &Path,
) -> Option<ModelCorridorMember> {
    if !in_hrdps_domain(lat, lon) {
        return None;
    }
    let now_utc = Utc::now();
    let lead_now = ((valid_utc - now_utc).num_minutes() as f64) / 60.0;
    if !(-2.0..=48.0).contains(&lead_now) {
        return None;
    }
    let cache_key = format!(
        "prov_hrdps_v2_{:.2}_{:.2}_{:.0}_{}",
        lat,
        lon,
        sun_az_deg,
        valid_utc.format("%Y%m%d%H")
    );
    if let Some(cached) = cache::get_json::<ModelCorridorMember>(cache_dir, &cache_key, 2400) {
        return Some(cached);
    }

    let cyc_base_h = (now_utc.hour() / 6) * 6;
    let base_cyc = Utc
        .with_ymd_and_hms(now_utc.year(), now_utc.month(), now_utc.day(), cyc_base_h, 0, 0)
        .single()?;
    let agent = cache::http_client_bulk();

    for step in 0i64..=2 {
        let run = base_cyc - Duration::hours(step * 6);
        let fhr = ((valid_utc - run).num_minutes() as f64 / 60.0).round() as i64;
        if !(1..=48).contains(&fhr) {
            continue;
        }
        let date_str = run.format("%Y%m%d").to_string();
        let hh = format!("{:02}", run.hour());
        let fff = format!("{:03}", fhr);
        let tcdc_url = format!(
            "https://dd.weather.gc.ca/{}/WXO-DD/model_hrdps/continental/2.5km/{}/{}/{}T{}Z_MSC_HRDPS_TCDC_Sfc_RLatLon0.0225_PT{:03}H.grib2",
            date_str, hh, fff, date_str, hh, fhr
        );
        let Ok(resp) = agent.get(&tcdc_url).call() else {
            continue;
        };
        let Ok(bytes) = cache::read_bounded(resp.into_reader(), 6 * 1024 * 1024) else {
            continue;
        };
        let Ok(fields) = crate::grib2_common::decode_grib2_all_fields(&bytes) else {
            continue;
        };
        let Some(f0) = fields.first() else {
            continue;
        };
        let scale = field_pct_scale(Some(f0));
        let tot = sample_corridor_avg(Some(f0), lat, lon, sun_az_deg, &[0.0], scale)?
            .clamp(0.0, 100.0);
        let gate_tot = sample_corridor_avg(
            Some(f0),
            lat,
            lon,
            sun_az_deg,
            &[35.0, 75.0, 125.0, 175.0],
            scale,
        )
        .unwrap_or(tot)
        .clamp(0.0, 100.0);
        let member = ModelCorridorMember {
            family: ModelFamily::EcccHrdps,
            model_name: "ECCC HRDPS 2.5km".to_string(),
            resolution_km: 2.5,
            lead_hours: fhr as f32,
            cloud_low_pct: tot * 0.55,
            cloud_mid_pct: tot * 0.50,
            cloud_high_pct: tot * 0.45,
            cloud_total_pct: tot,
            gate_low_pct: gate_tot * 0.55,
            gate_mid_pct: gate_tot * 0.50,
            gate_high_pct: gate_tot * 0.45,
            precip_mm_hr: 0.0,
            precip_prob_pct: None,
            snow_cm_hr: 0.0,
            temp_c: None,
            dewpoint_c: None,
            wind_kmh: None,
            visibility_m: None,
            ceiling_agl_m: None,
            inversion_top_asl_m: None,
            inversion_strength_k: None,
            aod_550: None,
            dust_ugm3: None,
            ozone_du: None,
            internal_cloud_spread_pct: None,
        };
        cache::put_json(cache_dir, &cache_key, &member);
        return Some(member);
    }
    None
}

/// Fetches the region- and lead-time-appropriate orthogonal commercial-safe ensemble members
/// concurrently (only when `include_heavy_grids` is true, e.g., Tier-2 or commercial-mode server).
pub fn fetch_commercial_ensemble_members(
    lat: f64,
    lon: f64,
    sun_az_deg: f64,
    valid_utc: DateTime<Utc>,
    include_heavy_grids: bool,
    cache_dir: &Path,
) -> Vec<ModelCorridorMember> {
    fetch_commercial_ensemble_members_at_elev(
        lat,
        lon,
        sun_az_deg,
        valid_utc,
        None,
        include_heavy_grids,
        cache_dir,
    )
}

pub fn fetch_commercial_ensemble_members_at_elev(
    lat: f64,
    lon: f64,
    sun_az_deg: f64,
    valid_utc: DateTime<Utc>,
    target_elev_m: Option<f64>,
    include_heavy_grids: bool,
    cache_dir: &Path,
) -> Vec<ModelCorridorMember> {
    let mut members = Vec::new();
    if !include_heavy_grids {
        // Fast Tier-1: MET Norway lightweight global JSON cross-check (commercial CC-BY-4.0)
        if let Some(m) = fetch_met_norway_member_at_elev(lat, lon, valid_utc, target_elev_m, cache_dir) {
            members.push(m);
        }
        return members;
    }

    let (m_nbm, m_nam, m_gfs, m_ifs, m_aifs, m_metno, m_hrdps) = std::thread::scope(|s| {
        let h_nbm = s.spawn(|| {
            fetch_noaa_nbm_member_at_elev(lat, lon, sun_az_deg, valid_utc, target_elev_m, cache_dir)
        });
        let h_nam = s.spawn(|| {
            fetch_noaa_nam_nest_member_at_elev(
                lat,
                lon,
                sun_az_deg,
                valid_utc,
                target_elev_m,
                cache_dir,
            )
        });
        let h_gfs = s.spawn(|| {
            fetch_noaa_gfs_member_at_elev(lat, lon, sun_az_deg, valid_utc, target_elev_m, cache_dir)
        });
        let h_ifs = s.spawn(|| {
            fetch_ecmwf_open_data_member_at_elev(
                lat,
                lon,
                sun_az_deg,
                valid_utc,
                false,
                target_elev_m,
                cache_dir,
            )
        });
        let h_aifs = s.spawn(|| {
            fetch_ecmwf_open_data_member_at_elev(
                lat,
                lon,
                sun_az_deg,
                valid_utc,
                true,
                target_elev_m,
                cache_dir,
            )
        });
        let h_metno = s.spawn(|| {
            fetch_met_norway_member_at_elev(lat, lon, valid_utc, target_elev_m, cache_dir)
        });
        let h_hrdps = s.spawn(|| fetch_eccc_hrdps_member(lat, lon, sun_az_deg, valid_utc, cache_dir));
        (
            h_nbm.join().ok().flatten(),
            h_nam.join().ok().flatten(),
            h_gfs.join().ok().flatten(),
            h_ifs.join().ok().flatten(),
            h_aifs.join().ok().flatten(),
            h_metno.join().ok().flatten(),
            h_hrdps.join().ok().flatten(),
        )
    });

    for opt in [m_nbm, m_nam, m_gfs, m_ifs, m_aifs, m_metno, m_hrdps] {
        if let Some(m) = opt {
            members.push(m);
        }
    }
    members
}

/// Multi-point commercial-safe corridor sample returned by [`sample_commercial_hunt_batch`].
#[derive(Debug, Clone)]
pub struct CommercialHuntSample {
    pub cloud_low_pct: f32,
    pub cloud_mid_pct: f32,
    pub cloud_high_pct: f32,
    pub cloud_total_pct: f32,
    /// Horizon corridor (`70 km` + `160 km` along `sun_az_deg`) low/mid/high averages.
    pub gate_low_pct: f32,
    pub gate_mid_pct: f32,
    pub gate_high_pct: f32,
    pub precip_mm_hr: f32,
    pub precip_prob_pct: Option<f32>,
    pub temp_c: f32,
    pub wind_kmh: f32,
    pub visibility_m: f32,
    pub aod_550: f32,
    pub source_label: &'static str,
}

/// Samples a batch of `(lat, lon, elev_m, sun_az_deg)` regional hunting spots from a **single**
/// fetched commercial-safe global/CONUS GRIB2 snapshot (NOAA GFS 0.25° + GEFS-Aerosols 550 nm AOD)
/// in O(N) bilinear lookups with zero per-spot HTTP overhead!
pub fn sample_commercial_hunt_batch(
    spots: &[(f64, f64, f64, f64)],
    valid_utc: DateTime<Utc>,
) -> Vec<Option<CommercialHuntSample>> {
    if spots.is_empty() {
        return Vec::new();
    }
    let now_utc = Utc::now();
    let lead_now = ((valid_utc - now_utc).num_minutes() as f64) / 60.0;
    if !(-6.0..=240.0).contains(&lead_now) {
        return vec![None; spots.len()];
    }

    let (gfs_fields_opt, aod_field_opt) = std::thread::scope(|s| {
        let h_gfs = s.spawn(|| {
            let cyc_base_h = (now_utc.hour() / 6) * 6;
            let base_cyc = Utc
                .with_ymd_and_hms(now_utc.year(), now_utc.month(), now_utc.day(), cyc_base_h, 0, 0)
                .single()?;
            let agent = cache::http_client();
            let mut chosen: Option<(String, String)> = None;
            for step in 1i64..=3 {
                let run = base_cyc - Duration::hours(step * 6);
                let raw_f = ((valid_utc - run).num_minutes() as f64 / 60.0).round() as i64;
                if !(1..=240).contains(&raw_f) {
                    continue;
                }
                let fhr = if raw_f <= 120 {
                    raw_f
                } else {
                    ((raw_f + 1) / 3) * 3
                };
                let url = format!(
                    "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{}/{:02}/atmos/gfs.t{:02}z.pgrb2.0p25.f{:03}",
                    run.format("%Y%m%d"),
                    run.hour(),
                    run.hour(),
                    fhr
                );
                if let Ok(resp) = agent.get(&format!("{}.idx", url)).call() {
                    if let Ok(bytes) = cache::read_bounded(resp.into_reader(), 1024 * 1024) {
                        if let Ok(txt) = String::from_utf8(bytes) {
                            if !txt.is_empty() {
                                chosen = Some((url, txt));
                                break;
                            }
                        }
                    }
                }
            }
            let (grib_url, idx_txt) = chosen?;
            let entries = parse_noaa_idx(&idx_txt);
            let find_cloud = |primary_var: &str, fallback_var: &str, lvl: &str| {
                entries
                    .iter()
                    .find(|e| e.var == primary_var && e.level.to_ascii_lowercase().contains(lvl))
                    .or_else(|| {
                        entries
                            .iter()
                            .find(|e| e.var == fallback_var && e.level.to_ascii_lowercase().contains(lvl))
                    })
            };
            let mut specs = Vec::new();
            for (key, e_opt) in [
                ("lcdc", find_cloud("TCDC", "LCDC", "low cloud layer")),
                ("mcdc", find_cloud("TCDC", "MCDC", "middle cloud layer")),
                ("hcdc", find_cloud("TCDC", "HCDC", "high cloud layer")),
                (
                    "tcdc",
                    entries.iter().find(|e| {
                        e.var == "TCDC" && e.level.to_ascii_lowercase().contains("entire atmosphere")
                    }),
                ),
                (
                    "prate",
                    entries
                        .iter()
                        .find(|e| e.var == "PRATE" && e.level.to_ascii_lowercase().contains("surface")),
                ),
                (
                    "tmp2m",
                    entries.iter().find(|e| {
                        e.var == "TMP" && e.level.to_ascii_lowercase().contains("2 m above ground")
                    }),
                ),
                (
                    "u10",
                    entries.iter().find(|e| {
                        e.var == "UGRD" && e.level.to_ascii_lowercase().contains("10 m above ground")
                    }),
                ),
                (
                    "v10",
                    entries.iter().find(|e| {
                        e.var == "VGRD" && e.level.to_ascii_lowercase().contains("10 m above ground")
                    }),
                ),
                (
                    "vis",
                    entries
                        .iter()
                        .find(|e| e.var == "VIS" && e.level.to_ascii_lowercase().contains("surface")),
                ),
                (
                    "hgt",
                    entries
                        .iter()
                        .find(|e| e.var == "HGT" && e.level.to_ascii_lowercase().contains("surface")),
                ),
            ] {
                if let Some(e) = e_opt {
                    specs.push(ByteRangeSpec {
                        key: key.to_string(),
                        start: e.start,
                        end: e.end,
                        sub_index: e.sub_index,
                    });
                }
            }
            if specs.is_empty() {
                return None;
            }
            Some(fetch_grib2_ranges_parallel(&grib_url, &specs))
        });
        let h_aod = s.spawn(|| fetch_gefs_aerosol_field(valid_utc));
        (h_gfs.join().ok().flatten(), h_aod.join().ok().flatten())
    });

    let Some(fields) = gfs_fields_opt else {
        return vec![None; spots.len()];
    };
    let gate_dists = [70.0, 160.0];
    let aod_dists = [0.0, 70.0, 160.0];

    spots
        .iter()
        .map(|&(lat, lon, elev_m, sun_az_deg)| {
            let low_opt = sample_corridor_avg(fields.get("lcdc"), lat, lon, sun_az_deg, &[0.0], 1.0);
            let mid_opt = sample_corridor_avg(fields.get("mcdc"), lat, lon, sun_az_deg, &[0.0], 1.0);
            let high_opt = sample_corridor_avg(fields.get("hcdc"), lat, lon, sun_az_deg, &[0.0], 1.0);
            let tot_opt = sample_corridor_avg(fields.get("tcdc"), lat, lon, sun_az_deg, &[0.0], 1.0);
            if low_opt.is_none() && mid_opt.is_none() && high_opt.is_none() && tot_opt.is_none() {
                return None;
            }
            let low = low_opt.unwrap_or(0.0).clamp(0.0, 100.0);
            let mid = mid_opt.unwrap_or(0.0).clamp(0.0, 100.0);
            let high = high_opt.unwrap_or(0.0).clamp(0.0, 100.0);
            let tot = tot_opt
                .unwrap_or_else(|| low.max(mid).max(high))
                .clamp(0.0, 100.0);
            let g_low = sample_corridor_avg(fields.get("lcdc"), lat, lon, sun_az_deg, &gate_dists, 1.0)
                .unwrap_or(low)
                .clamp(0.0, 100.0);
            let g_mid = sample_corridor_avg(fields.get("mcdc"), lat, lon, sun_az_deg, &gate_dists, 1.0)
                .unwrap_or(mid)
                .clamp(0.0, 100.0);
            let g_high = sample_corridor_avg(fields.get("hcdc"), lat, lon, sun_az_deg, &gate_dists, 1.0)
                .unwrap_or(high)
                .clamp(0.0, 100.0);
            let prate = sample_corridor_avg(fields.get("prate"), lat, lon, sun_az_deg, &[0.0], 3600.0)
                .unwrap_or(0.0)
                .max(0.0);
            let msfc = sample_corridor_avg(fields.get("hgt"), lat, lon, sun_az_deg, &[0.0], 1.0);
            let temp_c = lapse_adjust_temp(
                sample_corridor_avg(fields.get("tmp2m"), lat, lon, sun_az_deg, &[0.0], 1.0)
                    .map(|k| k - 273.15),
                msfc,
                Some(elev_m),
            )
            .unwrap_or(12.0);
            let u10 = sample_corridor_avg(fields.get("u10"), lat, lon, sun_az_deg, &[0.0], 1.0).unwrap_or(0.0);
            let v10 = sample_corridor_avg(fields.get("v10"), lat, lon, sun_az_deg, &[0.0], 1.0).unwrap_or(0.0);
            let wind_kmh = (u10.hypot(v10) * 3.6).clamp(0.0, 180.0);
            let vis_m = sample_corridor_avg(fields.get("vis"), lat, lon, sun_az_deg, &[0.0], 1.0)
                .unwrap_or(24_000.0)
                .clamp(100.0, 40_000.0);
            let aod_550 = sample_corridor_avg(
                aod_field_opt.as_ref(),
                lat,
                lon,
                sun_az_deg,
                &aod_dists,
                1.0,
            )
            .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 5.0)
            .unwrap_or(0.10);

            Some(CommercialHuntSample {
                cloud_low_pct: low,
                cloud_mid_pct: mid,
                cloud_high_pct: high,
                cloud_total_pct: tot,
                gate_low_pct: g_low,
                gate_mid_pct: g_mid,
                gate_high_pct: g_high,
                precip_mm_hr: prate,
                precip_prob_pct: None,
                temp_c,
                wind_kmh,
                visibility_m: vis_m,
                aod_550,
                source_label: "NOAA GFS + GEFS-Aerosols",
            })
        })
        .collect()
}

use chrono::Datelike;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_destination_spherical_wraps_antimeridian_and_clamps_poles() {
        let (lat, lon) = destination_spherical(52.0, 179.5, 90.0, 200.0);
        assert!((-180.0..=180.0).contains(&lon), "lon must wrap across ±180°, got {}", lon);
        assert!(lon < -170.0, "heading east from +179.5° should cross to western hemisphere, got {}", lon);
        assert!((51.0..=53.0).contains(&lat));
    }

    #[test]
    fn test_model_family_attributions_and_ic_groups() {
        assert_eq!(ModelFamily::NoaaGfs.ic_group(), ModelFamily::NoaaGefs.ic_group());
        assert_eq!(ModelFamily::EcmwfIfs.ic_group(), ModelFamily::EcmwfAifs.ic_group());
        assert_eq!(ModelFamily::EcccHrdps.ic_group(), ModelFamily::EcccGemGlobal.ic_group());
        assert_ne!(ModelFamily::EcccHrdps, ModelFamily::EcccGemGlobal);
        assert_ne!(ModelFamily::NoaaHrrr.ic_group(), ModelFamily::NoaaNamNest.ic_group());
        assert!(ModelFamily::EcmwfIfs.attribution().contains("CC BY 4.0"));
    }

    #[test]
    fn test_parse_accum_hours_and_nbm_meta_filter() {
        assert!((parse_accum_hours("0-1 hour acc fcst") - 1.0).abs() < 1e-4);
        assert!((parse_accum_hours("1-7 hour acc fcst") - 6.0).abs() < 1e-4);
        assert!((parse_accum_hours("6-18 hour acc fcst") - 12.0).abs() < 1e-4);
        assert!(is_deterministic_nbm_meta(""));
        assert!(!is_deterministic_nbm_meta("prob >0.254"));
        assert!(!is_deterministic_nbm_meta("ens std dev"));
    }

    #[test]
    fn test_field_pct_scale_avoids_clear_sky_100x_spike() {
        use crate::grib2_common::GridProjection;
        let proj = GridProjection::LatLon {
            nx: 4,
            ny: 1,
            lat1_deg: 0.0,
            lon1_deg: 0.0,
            lat2_deg: 0.0,
            lon2_deg: 3.0,
            di_deg: 1.0,
            dj_deg: 1.0,
            scan_mode: 0x40,
        };
        // Percentage grid where target pixel is 0.8% but another grid cell has 85% cloud:
        let pct_grid = DecodedGrib2Field {
            nx: 4,
            ny: 1,
            discipline: 0,
            param_cat: 6,
            param_num: 1,
            projection: proj.clone(),
            values: vec![0.8, 0.0, 85.0, 12.0],
        };
        assert_eq!(field_pct_scale(Some(&pct_grid)), 1.0);
        // Unit fraction grid where max across grid is 0.92:
        let frac_grid = DecodedGrib2Field {
            nx: 4,
            ny: 1,
            discipline: 0,
            param_cat: 6,
            param_num: 1,
            projection: proj,
            values: vec![0.008, 0.0, 0.92, 0.12],
        };
        assert_eq!(field_pct_scale(Some(&frac_grid)), 100.0);
    }

    #[test]
    fn test_lapse_adjust_temp_and_gefs_aod_filter() {
        // Peak at 3000m in 1000m model cell -> 2000m higher -> -13.0 °C
        let t = lapse_adjust_temp(Some(15.0), Some(1000.0), Some(3000.0)).unwrap();
        assert!((t - 2.0).abs() < 1e-3);

        let idx = "\
1:0:d=2026120900:AOTK:entire atmosphere:3 hour fcst:Dust Dry:550 nm:
2:500:d=2026120900:AOTK:entire atmosphere:3 hour fcst:Total Aerosol:340 nm:
3:1000:d=2026120900:AOTK:entire atmosphere:3 hour fcst:Total Aerosol:550 nm:
";
        let entries = parse_noaa_idx(idx);
        let chosen = find_gefs_total_aod_550_entry(&entries).unwrap();
        assert_eq!(chosen.start, 1000);
    }
}
