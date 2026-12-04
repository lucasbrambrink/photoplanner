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
    DwdIcon,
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
            Self::DwdIcon => "DWD ICON",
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
            Self::EcccHrdps => "eccc_gem",
            Self::DwdIcon => "dwd_icon",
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
            Self::EcccHrdps => "ECCC MSC Open Data (Open Government Licence – Canada)",
            Self::DwdIcon => "DWD Open Data (CC BY 4.0)",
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
    /// Horizon corridor (`40..120 km` along solar azimuth) cloud deck estimates (`0..100%`)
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

    let cache_key = format!(
        "prov_nbm_v1_{}_{:.2}_{:.2}_{:.0}_{}",
        region,
        lat,
        lon,
        sun_az_deg,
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
        ("pop", "APCP", "surface"),
        ("vis", "VIS", "surface"),
        ("ceil", "CEIL", "cloud ceiling"),
        ("tmp", "TMP", "2 m above ground"),
        ("dpt", "DPT", "2 m above ground"),
        ("wind", "WIND", "10 m above ground"),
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
    let sky_field = fields.get("sky").or_else(|| fields.get("sky_alt"));
    let total_sky = sample_corridor_avg(sky_field, lat, lon, sun_az_deg, &[0.0], 1.0)?
        .clamp(0.0, 100.0);
    let gate_sky = sample_corridor_avg(sky_field, lat, lon, sun_az_deg, &[35.0, 75.0, 115.0], 1.0)
        .unwrap_or(total_sky)
        .clamp(0.0, 100.0);
    let precip_mm = sample_corridor_avg(fields.get("pop"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .unwrap_or(0.0)
        .max(0.0);
    let vis_m = sample_corridor_avg(fields.get("vis"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .map(|v| v.clamp(100.0, 40_000.0));
    let ceil_m = sample_corridor_avg(fields.get("ceil"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .filter(|&c| c > 10.0 && c < 15_000.0);
    let temp_c = sample_corridor_avg(fields.get("tmp"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .map(|k| k - 273.15);
    let dew_c = sample_corridor_avg(fields.get("dpt"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .map(|k| k - 273.15);
    let wind_kmh = sample_corridor_avg(fields.get("wind"), lat, lon, sun_az_deg, &[0.0], 3.6);

    // Infer low/mid/high partition when ceiling is reported
    let (low_pct, mid_pct, high_pct) = match ceil_m {
        Some(c) if c < 2400.0 => (total_sky, total_sky * 0.45, total_sky * 0.25),
        Some(c) if c < 6000.0 => (total_sky * 0.25, total_sky * 0.85, total_sky * 0.40),
        _ => (total_sky * 0.35, total_sky * 0.45, total_sky * 0.60),
    };

    let member = ModelCorridorMember {
        family: ModelFamily::NoaaNbm,
        model_name: "NOAA NBM 2.5km".to_string(),
        resolution_km: 2.5,
        lead_hours: lead_h,
        cloud_low_pct: low_pct.clamp(0.0, 100.0),
        cloud_mid_pct: mid_pct.clamp(0.0, 100.0),
        cloud_high_pct: high_pct.clamp(0.0, 100.0),
        cloud_total_pct: total_sky,
        gate_low_pct: (gate_sky * (low_pct / total_sky.max(1.0))).clamp(0.0, 100.0),
        gate_mid_pct: (gate_sky * (mid_pct / total_sky.max(1.0))).clamp(0.0, 100.0),
        gate_high_pct: (gate_sky * (high_pct / total_sky.max(1.0))).clamp(0.0, 100.0),
        precip_mm_hr: precip_mm,
        precip_prob_pct: None,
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
    if !in_conus(lat, lon) {
        return None;
    }
    let now_utc = Utc::now();
    let lead_now = ((valid_utc - now_utc).num_minutes() as f64) / 60.0;
    if !(-3.0..=60.0).contains(&lead_now) {
        return None;
    }
    let cache_key = format!(
        "prov_namnest_v1_{:.2}_{:.2}_{:.0}_{}",
        lat,
        lon,
        sun_az_deg,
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
    let low = sample_corridor_avg(fields.get("lcdc"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .unwrap_or(0.0)
        .clamp(0.0, 100.0);
    let mid = sample_corridor_avg(fields.get("mcdc"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .unwrap_or(0.0)
        .clamp(0.0, 100.0);
    let high = sample_corridor_avg(fields.get("hcdc"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .unwrap_or(0.0)
        .clamp(0.0, 100.0);
    let tot = sample_corridor_avg(fields.get("tcdc"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .unwrap_or_else(|| low.max(mid).max(high))
        .clamp(0.0, 100.0);

    let g_dists = [35.0, 75.0, 115.0];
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
    let temp_c = sample_corridor_avg(fields.get("tmp2m"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .map(|k| k - 273.15);
    let dew_c = sample_corridor_avg(fields.get("dpt2m"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .map(|k| k - 273.15);
    let vis_m = sample_corridor_avg(fields.get("vis"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .map(|v| v.clamp(100.0, 40_000.0));

    let inv_k = match (
        sample_corridor_avg(fields.get("t925"), lat, lon, sun_az_deg, &[0.0], 1.0),
        sample_corridor_avg(fields.get("t850"), lat, lon, sun_az_deg, &[0.0], 1.0),
    ) {
        (Some(t925), Some(t850)) if t850 > t925 => Some((t850 - t925).clamp(0.0, 15.0)),
        _ => None,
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

/// Fetches **NOAA GFS 0.25°** (`noaa-gfs-bdp-pds`, global, Public Domain) + optional **GEFS-Aerosols**
/// (`noaa-gefs-pds` `chem/` GOCART 550 nm AOD, Public Domain) for commercial-safe global clouds & smoke!
pub fn fetch_noaa_gfs_member(
    lat: f64,
    lon: f64,
    sun_az_deg: f64,
    valid_utc: DateTime<Utc>,
    cache_dir: &Path,
) -> Option<ModelCorridorMember> {
    let now_utc = Utc::now();
    let lead_now = ((valid_utc - now_utc).num_minutes() as f64) / 60.0;
    if !(-6.0..=240.0).contains(&lead_now) {
        return None;
    }
    let cache_key = format!(
        "prov_gfs_v1_{:.2}_{:.2}_{:.0}_{}",
        lat,
        lon,
        sun_az_deg,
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
    let wanted: &[(&str, &str, &str)] = &[
        ("lcdc", "LCDC", "low cloud layer"),
        ("mcdc", "MCDC", "middle cloud layer"),
        ("hcdc", "HCDC", "high cloud layer"),
        ("tcdc", "TCDC", "entire atmosphere"),
        ("prate", "PRATE", "surface"),
        ("tmp2m", "TMP", "2 m above ground"),
        ("dpt2m", "DPT", "2 m above ground"),
        ("tozne", "TOZNE", "entire atmosphere"),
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
    let low = sample_corridor_avg(fields.get("lcdc"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .unwrap_or(0.0)
        .clamp(0.0, 100.0);
    let mid = sample_corridor_avg(fields.get("mcdc"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .unwrap_or(0.0)
        .clamp(0.0, 100.0);
    let high = sample_corridor_avg(fields.get("hcdc"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .unwrap_or(0.0)
        .clamp(0.0, 100.0);
    let tot = sample_corridor_avg(fields.get("tcdc"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .unwrap_or_else(|| low.max(mid).max(high))
        .clamp(0.0, 100.0);
    let g_dists = [40.0, 85.0, 130.0];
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
    let temp_c = sample_corridor_avg(fields.get("tmp2m"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .map(|k| k - 273.15);
    let dew_c = sample_corridor_avg(fields.get("dpt2m"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .map(|k| k - 273.15);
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

/// Fetches **NOAA GEFS-Aerosols** (`noaa-gefs-pds` `chem/` GOCART 550 nm AOD, Public Domain)
/// — a 100% commercially permitted, zero-API-key global wildfire smoke & dust AOD source!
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
        "prov_gefs_chem_v1_{:.1}_{:.1}_{}",
        lat,
        lon,
        valid_utc.format("%Y%m%d%H")
    );
    if let Some(cached) = cache::get_json::<f32>(cache_dir, &cache_key, 3600) {
        return Some(cached);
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
        let Some(e) = entries
            .iter()
            .find(|e| e.var == "AOTK" && e.level.to_ascii_lowercase().contains("entire atmosphere"))
        else {
            continue;
        };
        let specs = vec![ByteRangeSpec {
            key: "aotk".to_string(),
            start: e.start,
            end: e.end,
            sub_index: e.sub_index,
        }];
        let fields = fetch_grib2_ranges_parallel(&url, &specs);
        if let Some(aod) = fields
            .get("aotk")
            .and_then(|f| f.sample_latlon(lat, lon))
            .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 5.0)
        {
            let aod_f32 = aod as f32;
            cache::put_json(cache_dir, &cache_key, &aod_f32);
            return Some(aod_f32);
        }
    }
    None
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
    let now_utc = Utc::now();
    let lead_now = ((valid_utc - now_utc).num_minutes() as f64) / 60.0;
    if !(-6.0..=240.0).contains(&lead_now) {
        return None;
    }
    let tag = if is_aifs { "aifs" } else { "ifs" };
    let cache_key = format!(
        "prov_ecmwf_{}_v1_{:.2}_{:.2}_{:.0}_{}",
        tag,
        lat,
        lon,
        sun_az_deg,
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
    let step_inc = if is_aifs { 6i64 } else { 3i64 };

    let mut chosen: Option<(String, String, f32)> = None;
    for back in 1i64..=3 {
        let run = base_cyc - Duration::hours(back * 6);
        let raw_f = ((valid_utc - run).num_minutes() as f64 / 60.0).round() as i64;
        if !(0..=240).contains(&raw_f) {
            continue;
        }
        let step_h = ((raw_f + step_inc / 2) / step_inc) * step_inc;
        let stream = if run.hour() == 0 || run.hour() == 12 {
            "oper"
        } else {
            "scda"
        };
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
                        chosen = Some((format!("{}.grib2", base_url), txt, step_h as f32));
                        break;
                    }
                }
            }
        }
    }

    let (grib_url, idx_txt, lead_h) = chosen?;
    let entries = parse_ecmwf_index(&idx_txt);
    let wanted: &[(&str, &str)] = &[
        ("lcc", "lcc"),
        ("mcc", "mcc"),
        ("hcc", "hcc"),
        ("tcc", "tcc"),
        ("t2m", "2t"),
        ("d2m", "2d"),
        ("tp", "tp"),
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
    // ECMWF Open Data `lcc/mcc/hcc/tcc` may be encoded in 0..1 or 0..100 depending on cycle
    let norm_pct = |v: f32| -> f32 {
        if v <= 1.05 {
            (v * 100.0).clamp(0.0, 100.0)
        } else {
            v.clamp(0.0, 100.0)
        }
    };
    let tot = sample_corridor_avg(fields.get("tcc"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .map(norm_pct)?;
    let low = sample_corridor_avg(fields.get("lcc"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .map(norm_pct)
        .unwrap_or(tot * 0.45);
    let mid = sample_corridor_avg(fields.get("mcc"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .map(norm_pct)
        .unwrap_or(tot * 0.45);
    let high = sample_corridor_avg(fields.get("hcc"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .map(norm_pct)
        .unwrap_or(tot * 0.55);

    let g_dists = [40.0, 85.0, 130.0];
    let g_tot = sample_corridor_avg(fields.get("tcc"), lat, lon, sun_az_deg, &g_dists, 1.0)
        .map(norm_pct)
        .unwrap_or(tot);
    let g_low = sample_corridor_avg(fields.get("lcc"), lat, lon, sun_az_deg, &g_dists, 1.0)
        .map(norm_pct)
        .unwrap_or(g_tot * (low / tot.max(1.0)));
    let g_mid = sample_corridor_avg(fields.get("mcc"), lat, lon, sun_az_deg, &g_dists, 1.0)
        .map(norm_pct)
        .unwrap_or(g_tot * (mid / tot.max(1.0)));
    let g_high = sample_corridor_avg(fields.get("hcc"), lat, lon, sun_az_deg, &g_dists, 1.0)
        .map(norm_pct)
        .unwrap_or(g_tot * (high / tot.max(1.0)));

    let temp_c = sample_corridor_avg(fields.get("t2m"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .map(|k| k - 273.15);
    let dew_c = sample_corridor_avg(fields.get("d2m"), lat, lon, sun_az_deg, &[0.0], 1.0)
        .map(|k| k - 273.15);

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
        precip_mm_hr: 0.0,
        precip_prob_pct: None,
        snow_cm_hr: 0.0,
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
    let now_utc = Utc::now();
    let lead_h = ((valid_utc - now_utc).num_minutes() as f64) / 60.0;
    if !(-6.0..=216.0).contains(&lead_h) {
        return None;
    }
    let cache_key = format!("prov_metno_v1_{:.3}_{:.3}", lat, lon);
    let doc: serde_json::Value =
        if let Some(cached) = cache::get_json::<serde_json::Value>(cache_dir, &cache_key, 2400) {
            cached
        } else {
            let url = format!(
                "https://api.met.no/weatherapi/locationforecast/2.0/complete?lat={:.4}&lon={:.4}",
                lat, lon
            );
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
        "prov_hrdps_v1_{:.2}_{:.2}_{:.0}_{}",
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

    for step in 1i64..=2 {
        let run = base_cyc - Duration::hours(step * 6);
        let fhr = ((valid_utc - run).num_minutes() as f64 / 60.0).round() as i64;
        if !(1..=48).contains(&fhr) {
            continue;
        }
        let date_str = run.format("%Y%m%d").to_string();
        let hh = format!("{:02}", run.hour());
        let fff = format!("{:03}", fhr);
        let tcdc_url = format!(
            "https://dd.weather.gc.ca/model_hrdps/continental/2.5km/{}/{}/{}T{}Z_MSC_HRDPS_TCDC_Sfc_RLatLon0.0225_PT{:03}H.grib2",
            hh, fff, date_str, hh, fhr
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
        let tot = sample_corridor_avg(Some(f0), lat, lon, sun_az_deg, &[0.0], 1.0)?
            .clamp(0.0, 100.0);
        let gate_tot = sample_corridor_avg(Some(f0), lat, lon, sun_az_deg, &[35.0, 75.0, 115.0], 1.0)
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
/// concurrently (only when `include_cloud_grids` is true, e.g., Tier-2 or commercial-mode server).
pub fn fetch_commercial_ensemble_members(
    lat: f64,
    lon: f64,
    sun_az_deg: f64,
    valid_utc: DateTime<Utc>,
    include_heavy_grids: bool,
    cache_dir: &Path,
) -> Vec<ModelCorridorMember> {
    let mut members = Vec::new();
    if !include_heavy_grids {
        // Fast Tier-1: MET Norway lightweight global JSON cross-check (commercial CC-BY-4.0)
        if let Some(m) = fetch_met_norway_member(lat, lon, valid_utc, cache_dir) {
            members.push(m);
        }
        return members;
    }

    let (m_nbm, m_nam, m_gfs, m_ifs, m_aifs, m_metno, m_hrdps) = std::thread::scope(|s| {
        let h_nbm = s.spawn(|| fetch_noaa_nbm_member(lat, lon, sun_az_deg, valid_utc, cache_dir));
        let h_nam = s.spawn(|| fetch_noaa_nam_nest_member(lat, lon, sun_az_deg, valid_utc, cache_dir));
        let h_gfs = s.spawn(|| fetch_noaa_gfs_member(lat, lon, sun_az_deg, valid_utc, cache_dir));
        let h_ifs = s.spawn(|| {
            fetch_ecmwf_open_data_member(lat, lon, sun_az_deg, valid_utc, false, cache_dir)
        });
        let h_aifs = s.spawn(|| {
            fetch_ecmwf_open_data_member(lat, lon, sun_az_deg, valid_utc, true, cache_dir)
        });
        let h_metno = s.spawn(|| fetch_met_norway_member(lat, lon, valid_utc, cache_dir));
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
        assert_ne!(ModelFamily::NoaaHrrr.ic_group(), ModelFamily::NoaaNamNest.ic_group());
        assert!(ModelFamily::EcmwfIfs.attribution().contains("CC BY 4.0"));
    }
}
