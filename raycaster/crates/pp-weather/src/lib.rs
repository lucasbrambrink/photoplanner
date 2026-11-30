//! Pure-Rust Two-Tier Native Weather & 380 km Atmospheric Corridor Engine (`pp-weather`).
//!
//! - **Tier 1 (`fetch_tier1_fast`, ~250–450 ms)**: Parallel NOAA NWS (`api.weather.gov`) +
//!   Open-Meteo 13-station backoff corridor & multi-model consensus -> instant actionable
//!   verdict, inclement weather badges (rain/snow/gusts/storms), and 3D weather visual state.
//! - **Tier 2 (`upgrade_to_tier2_hrrr`)**: Native pure-Rust NOAA HRRR 3 km S3 3-hour bracket
//!   (`wrfsfc` + `wrfprs` 9-slab sounding) -> `NestedAtmosphericGrid` evaluated directly
//!   in-process via `pp-raycast::corridor` (`evaluate_corridor_ray`, `evaluate_sky_dome_fire`,
//!   and `compute_corridor_radiative_lut`).

pub mod api_client;
pub mod cache;
pub mod calendar;
pub mod field_card;
pub mod geocode;
pub mod hrrr_grib2;
pub mod hunt;
pub mod nws;
pub mod open_meteo;
pub mod verdict;
pub mod webcams;

use anyhow::Result;
use chrono::{DateTime, NaiveDate, TimeZone, Utc};
use pp_raycast::{
    compute_corridor_radiative_lut, evaluate_corridor_ray, evaluate_sky_dome_fire,
    AtmosphericCorridorState, CorridorRadiativeLut, CorridorRayResult, SkyDomeFireReport,
    DEFAULT_MAX_CORRIDOR_KM,
};
use pp_solar::solar_position;
use pp_terrain::HybridTerrain;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::Instant;

pub use hrrr_grib2::{
    fetch_hrrr_s3_bracket, fetch_hrrr_s3_corridor, HrrrBracketResult, HrrrCorridorResult,
    HrrrSurfaceSample,
};
pub use nws::{fetch_nws_summary, NwsAlert, NwsForecastSummary, NwsPeriod};
pub use open_meteo::{
    fetch_open_meteo_corridor, DailyForecastDay, HourlySurfacePoint, ModelConsensus,
    OpenMeteoCorridorBundle, CORRIDOR_BACKOFF_KM,
};
pub use verdict::{
    synthesize_verdict, ActionableVerdict, ConfidenceTier, HazardBadge, HazardSeverity, PrecipKind,
    WeatherVisualState,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeatherReport {
    pub lat: f64,
    pub lon: f64,
    pub target_elev_m: f64,
    pub date_str: String,
    pub local_hour: usize,
    /// Exact local UTC offset in seconds (from Open-Meteo `timezone=auto`, DST-accurate!)
    pub utc_offset_seconds: i32,
    pub sun_azimuth_deg: f64,
    pub sun_elevation_deg: f64,
    pub tier: u8,
    pub fetch_ms: u64,
    pub used_nested_grid: bool,
    pub hrrr_cycle: Option<String>,
    pub hrrr_bracket_count: usize,
    pub surface: HourlySurfacePoint,
    pub hourly: Vec<HourlySurfacePoint>,
    #[serde(default)]
    pub daily_outlook: Vec<DailyForecastDay>,
    pub consensus: ModelConsensus,
    pub nws: Option<NwsForecastSummary>,
    pub corridor_ray: Option<CorridorRayResult>,
    pub sky_dome_fire: Option<SkyDomeFireReport>,
    pub corridor_lut: Option<CorridorRadiativeLut>,
    pub verdict: ActionableVerdict,
}

impl WeatherReport {
    /// Instant zero-network hour scrub (`<0.1 ms`): updates `surface` and `verdict`
    /// cleanly for any hour `0..23` from the cached 24-hour forecast series!
    pub fn verdict_for_hour(&self, local_hour: usize) -> (HourlySurfacePoint, ActionableVerdict) {
        let idx = local_hour.min(self.hourly.len().saturating_sub(1));
        let pt = self
            .hourly
            .get(idx)
            .cloned()
            .unwrap_or_else(|| self.surface.clone());
        let near_center = (local_hour as isize - self.local_hour as isize).abs() <= 1;
        let v = synthesize_verdict(
            &pt,
            self.target_elev_m,
            if near_center { self.corridor_ray.as_ref() } else { None },
            if near_center { self.sky_dome_fire.as_ref() } else { None },
            &self.consensus,
            self.nws.as_ref(),
            None,
            None,
            None,
            None,
        );
        (pt, v)
    }
}

#[derive(Debug, Clone)]
pub struct WeatherEngine {
    pub cache_dir: PathBuf,
}

impl Default for WeatherEngine {
    fn default() -> Self {
        Self {
            cache_dir: cache::default_cache_dir(),
        }
    }
}

impl WeatherEngine {
    pub fn new(cache_dir: PathBuf) -> Self {
        Self { cache_dir }
    }

    /// **Tier 1 Fast Fetch (~250–450 ms)**: Fetches NOAA NWS + Open-Meteo 13-station backoff corridor
    /// concurrently and evaluates `pp-raycast` in-process (station-backed).
    pub fn fetch_tier1_fast(
        &self,
        lat: f64,
        lon: f64,
        target_elev_m: f64,
        date_str: &str,
        local_hour: usize,
        terrain: Option<&HybridTerrain>,
    ) -> Result<WeatherReport> {
        let t0 = Instant::now();
        let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
            .unwrap_or_else(|_| Utc::now().date_naive());
        let approx_offset_h = (lon / 15.0).round() as i64;
        let approx_utc: DateTime<Utc> = Utc
            .from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
            + chrono::Duration::hours(local_hour as i64 - approx_offset_h);
        let sp = solar_position(lat, lon, approx_utc);

        let (om_res, nws_res) = rayon::join(
            || {
                fetch_open_meteo_corridor(
                    lat,
                    lon,
                    sp.azimuth_deg,
                    date_str,
                    local_hour,
                    &self.cache_dir,
                )
            },
            || fetch_nws_summary(lat, lon, &self.cache_dir),
        );

        let om = match om_res {
            Ok(b) => b,
            Err(om_err) => {
                if let Some(ref nws) = nws_res {
                    let p0 = nws.periods.first();
                    let temp_c = p0.map(|p| (p.temperature_f - 32.0) * 5.0 / 9.0).unwrap_or(10.0);
                    let pop = p0.and_then(|p| p.precip_prob_pct).unwrap_or(10.0);
                    let fc_low = p0
                        .map(|p| p.short_forecast.to_lowercase())
                        .unwrap_or_default();
                    let is_snow = fc_low.contains("snow") || fc_low.contains("flurr");
                    let is_rain = fc_low.contains("rain") || fc_low.contains("shower");
                    let cloud_pct = if fc_low.contains("clear") || fc_low.contains("sunny") {
                        15.0
                    } else if fc_low.contains("partly") {
                        48.0
                    } else if fc_low.contains("mostly cloudy") {
                        78.0
                    } else if fc_low.contains("cloud") || is_rain || is_snow {
                        90.0
                    } else {
                        40.0
                    };
                    let wmo = if is_snow {
                        73
                    } else if is_rain {
                        63
                    } else if cloud_pct > 75.0 {
                        3
                    } else if cloud_pct > 35.0 {
                        2
                    } else {
                        0
                    };
                    let hourly_pts: Vec<HourlySurfacePoint> = (0..24)
                        .map(|h| HourlySurfacePoint {
                            time_iso: format!("{}T{:02}:00", date_str, h),
                            temp_c,
                            dewpoint_c: temp_c - 4.0,
                            rh_pct: if is_rain || is_snow { 86.0 } else { 52.0 },
                            cloud_total_pct: cloud_pct,
                            cloud_low_pct: cloud_pct * 0.5,
                            cloud_mid_pct: cloud_pct * 0.65,
                            cloud_high_pct: cloud_pct * 0.55,
                            precip_prob_pct: pop,
                            precip_mm_hr: if is_rain || is_snow { 1.4 } else { 0.0 },
                            rain_mm_hr: if is_rain && !is_snow { 1.4 } else { 0.0 },
                            snowfall_cm_hr: if is_snow { 1.2 } else { 0.0 },
                            weather_code: wmo,
                            wind_speed_kmh: 12.0,
                            wind_gust_kmh: 20.0,
                            wind_dir_deg: 250.0,
                            visibility_m: if is_snow || is_rain { 7000.0 } else { 24000.0 },
                            freezing_level_m: (target_elev_m + (temp_c / 0.0065)).clamp(0.0, 5500.0),
                            cape_jkg: 0.0,
                            pbl_height_m: 1200.0,
                        })
                        .collect();
                    OpenMeteoCorridorBundle {
                        date_str: date_str.to_string(),
                        origin_lat: lat,
                        origin_lon: lon,
                        sun_azimuth_deg: sp.azimuth_deg,
                        utc_offset_seconds: (approx_offset_h * 3600) as i32,
                        target_hourly: hourly_pts,
                        corridor_stations: Vec::new(),
                        consensus: ModelConsensus {
                            model_names: vec![format!("NOAA NWS ({})", nws.office)],
                            cloud_total_pcts: vec![cloud_pct],
                            precip_mm_vals: vec![if is_rain || is_snow { 1.4 } else { 0.0 }],
                            spread_cloud_pct: 12.0,
                        },
                        daily_outlook: Vec::new(),
                    }
                } else {
                    return Err(om_err);
                }
            }
        };
        let exact_utc = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
            + chrono::Duration::seconds((local_hour as i64) * 3600 - om.utc_offset_seconds as i64);
        let sp_exact = solar_position(lat, lon, exact_utc);
        let h_idx = local_hour.min(om.target_hourly.len().saturating_sub(1));
        let surface = om.target_hourly[h_idx].clone();

        let corridor_state = AtmosphericCorridorState {
            azimuth_center_deg: sp_exact.azimuth_deg,
            max_corridor_km: DEFAULT_MAX_CORRIDOR_KM,
            stations: om.corridor_stations.clone(),
            nested_grid: None,
        };

        let (corridor_ray, sky_dome_fire) = if let Some(terr) = terrain {
            let eval_el = sp_exact.apparent_elevation_deg.max(0.2);
            let cr = evaluate_corridor_ray(
                terr,
                &corridor_state,
                lat,
                lon,
                target_elev_m,
                sp_exact.azimuth_deg,
                eval_el,
            );
            let sdf = evaluate_sky_dome_fire(
                terr,
                &corridor_state,
                lat,
                lon,
                sp_exact.azimuth_deg,
                eval_el,
            );
            (Some(cr), Some(sdf))
        } else {
            (None, None)
        };

        let verdict = synthesize_verdict(
            &surface,
            target_elev_m,
            corridor_ray.as_ref(),
            sky_dome_fire.as_ref(),
            &om.consensus,
            nws_res.as_ref(),
            None,
            None,
            None,
            None,
        );

        Ok(WeatherReport {
            lat,
            lon,
            target_elev_m,
            date_str: date_str.to_string(),
            local_hour,
            utc_offset_seconds: om.utc_offset_seconds,
            sun_azimuth_deg: sp_exact.azimuth_deg,
            sun_elevation_deg: sp_exact.apparent_elevation_deg,
            tier: 1,
            fetch_ms: t0.elapsed().as_millis() as u64,
            used_nested_grid: false,
            hrrr_cycle: None,
            hrrr_bracket_count: 0,
            surface,
            hourly: om.target_hourly,
            daily_outlook: om.daily_outlook,
            consensus: om.consensus,
            nws: nws_res,
            corridor_ray,
            sky_dome_fire,
            corridor_lut: None,
            verdict,
        })
    }

    /// **Tier 2 Upgrade**: Enriches a Tier 1 report with live NOAA HRRR 3 km S3 **3-hour bracket**
    /// (`wrfsfc` + `wrfprs` 9-slab soundings -> `NestedAtmosphericGrid`), re-evaluates `pp-raycast`
    /// (`evaluate_corridor_ray` + `evaluate_sky_dome_fire`), and builds the 360° `CorridorRadiativeLut`
    /// for live GPU alpenglow rendering!
    pub fn upgrade_to_tier2_hrrr(
        &self,
        mut report: WeatherReport,
        terrain: &HybridTerrain,
    ) -> WeatherReport {
        let t0 = Instant::now();
        let naive = NaiveDate::parse_from_str(&report.date_str, "%Y-%m-%d")
            .unwrap_or_else(|_| Utc::now().date_naive());
        let valid_utc = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
            + chrono::Duration::seconds(
                (report.local_hour as i64) * 3600 - report.utc_offset_seconds as i64,
            );

        let Ok(bracket) = fetch_hrrr_s3_bracket(report.lat, report.lon, valid_utc, &self.cache_dir)
        else {
            return report;
        };

        let hrrr = bracket.center;
        let eval_el = report.sun_elevation_deg.max(0.2);
        let mut stations = Vec::new();
        if let Ok(om) = fetch_open_meteo_corridor(
            report.lat,
            report.lon,
            report.sun_azimuth_deg,
            &report.date_str,
            report.local_hour,
            &self.cache_dir,
        ) {
            stations = om.corridor_stations;
        }
        let corridor_state = AtmosphericCorridorState {
            azimuth_center_deg: report.sun_azimuth_deg,
            max_corridor_km: DEFAULT_MAX_CORRIDOR_KM,
            stations,
            nested_grid: Some(hrrr.nested_grid),
        };

        let cr = evaluate_corridor_ray(
            terrain,
            &corridor_state,
            report.lat,
            report.lon,
            report.target_elev_m,
            report.sun_azimuth_deg,
            eval_el,
        );
        let sdf = evaluate_sky_dome_fire(
            terrain,
            &corridor_state,
            report.lat,
            report.lon,
            report.sun_azimuth_deg,
            eval_el,
        );
        let lut = compute_corridor_radiative_lut(
            terrain,
            &corridor_state,
            report.lat,
            report.lon,
            eval_el,
            90,
            24,
        );

        let hs = &hrrr.origin_surface;
        report.verdict = synthesize_verdict(
            &report.surface,
            report.target_elev_m,
            Some(&cr),
            Some(&sdf),
            &report.consensus,
            report.nws.as_ref(),
            Some(hs.precip_rate_mm_hr),
            Some(hs.is_snow),
            Some(hs.wind_gust_kmh),
            Some(hs.aod_550),
        );
        report.used_nested_grid = cr.used_nested_grid;
        report.corridor_ray = Some(cr);
        report.sky_dome_fire = Some(sdf);
        report.corridor_lut = Some(lut);
        report.hrrr_cycle = Some(hrrr.cycle_tag);
        report.hrrr_bracket_count = bracket.bracket_hours_utc.len();
        report.tier = 2;
        report.fetch_ms += t0.elapsed().as_millis() as u64;
        report
    }
}
