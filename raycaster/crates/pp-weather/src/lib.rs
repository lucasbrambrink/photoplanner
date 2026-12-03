//! Pure-Rust Two-Tier Native Weather & 380 km Atmospheric Corridor Engine (`pp-weather`).
//!
//! - **Tier 1 (`fetch_tier1_fast`, ~250–450 ms)**: Parallel NOAA NWS (`api.weather.gov`) +
//!   Open-Meteo 13-station backoff corridor & multi-model consensus -> instant actionable
//!   verdict, inclement weather badges (rain/snow/gusts/storms), and 3D weather visual state.
//! - **Tier 2 (`upgrade_to_tier2_hrrr`)**: Native pure-Rust NOAA HRRR 3 km S3 3-hour bracket
//!   (`wrfsfc` + `wrfprs` 9-slab sounding) -> `NestedAtmosphericGrid` evaluated directly
//!   in-process via `pp-raycast::corridor` (`evaluate_corridor_ray`, `evaluate_sky_dome_fire`,
//!   and `compute_corridor_radiative_lut`).

pub mod air_quality;
pub mod api_client;
pub mod cache;
pub mod calendar;
pub mod field_card;
pub mod geocode;
pub mod goes;
pub mod hrrr_grib2;
pub mod hunt;
pub mod metar;
pub mod nws;
pub mod open_meteo;
pub mod troposphere;
pub mod verdict;
pub mod verify;
pub mod webcams;

use anyhow::Result;
use chrono::{DateTime, NaiveDate, TimeZone, Utc};
use pp_raycast::{
    compute_corridor_radiative_lut, evaluate_corridor_ray, evaluate_sky_dome_fire,
    AtmosphericCorridorState, CorridorRadiativeLut, CorridorRayResult, CorridorStationProfile,
    SkyDomeFireReport, DEFAULT_MAX_CORRIDOR_KM,
};
use pp_solar::solar_position;
use pp_terrain::HybridTerrain;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::{mpsc, Arc};
use std::time::Instant;

pub use air_quality::{fetch_air_quality, AirQualityBundle, HourlyAirQuality, SmokeRegime};
pub use goes::{
    fetch_goes_nowcast, satellite_fusion_weight, GoesCorridorSample, GoesMotionVector,
    GoesNowcastReport, GoesSatellite, GOES_GRID_DIM, GOES_HALF_SPAN_KM,
};
pub use hrrr_grib2::{
    fetch_hrrr_s3_bracket, fetch_hrrr_s3_corridor, HrrrBracketResult, HrrrCorridorResult,
    HrrrSurfaceSample,
};
pub use metar::{fetch_nearest_metar, metar_fusion_weight, MetarCloudLayer, MetarObservation};
pub use nws::{fetch_nws_summary, NwsAlert, NwsForecastSummary, NwsHourlyPeriod, NwsPeriod};
pub use open_meteo::{
    fetch_open_meteo_corridor, DailyForecastDay, HourlySurfacePoint, ModelConsensus,
    OpenMeteoCorridorBundle, TroposphericLevel, CORRIDOR_BACKOFF_KM, TROPOSPHERIC_PRESSURE_HPA,
};
pub use troposphere::{
    compute_five_minute_light_curve, score_day_light_window, CorridorGateSummary, DayLightWindow,
    LightPhase, LightWindowInputs, PeakCurvePoint, PeakMomentKind, TroposphericCorridorSlab,
    CANONICAL_LIGHT_GATES_KM, SLAB_ALT_BINS, SLAB_DIST_BINS, SLAB_MAX_ALT_M, SLAB_MAX_DIST_KM,
};
pub use verdict::{
    synthesize_verdict, synthesize_verdict_full, synthesize_verdict_with_satellite,
    ActionableVerdict, ConfidenceTier, ForecastQuantile, HazardBadge, HazardSeverity,
    MetarFusionDelta, PrecipKind, ProbabilisticForecast, SatelliteFusionDelta, SunsetQualityGrade,
    SynthesisExtras, WeatherVisualState, WhyThisScore,
};
pub use verify::{
    append_verification_sample, summarize_verification_stats, ForecastVerificationEntry,
    VerificationSummary,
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
    /// 7-day Sunrise & Sunset light-tracing windows (`14 windows`) scored with `70 km` horizon gates + NWS fusion!
    #[serde(default)]
    pub seven_day_light_windows: Vec<DayLightWindow>,
    pub consensus: ModelConsensus,
    pub nws: Option<NwsForecastSummary>,
    pub corridor_ray: Option<CorridorRayResult>,
    pub sky_dome_fire: Option<SkyDomeFireReport>,
    pub corridor_lut: Option<CorridorRadiativeLut>,
    /// 16-station (`0, 1, 2, 5, 10 .. 100 .. 365 km`) tropospheric corridor profiles
    #[serde(default)]
    pub corridor_stations: Vec<CorridorStationProfile>,
    /// 8-level tropospheric pressure soundings (`925..250 hPa`) per local hour (`0..23`)
    #[serde(default)]
    pub tropospheric_hourly: Vec<Vec<TroposphericLevel>>,
    /// Pre-integrated `64 × 32` tropospheric cloud & `1..100 km` horizon light-casting slab
    #[serde(default)]
    pub corridor_slab: Option<TroposphericCorridorSlab>,
    /// Live NOAA GOES-18 (West) / GOES-19 (East) satellite nowcast (`0..4.5 hr` offshore corridor fusion)
    #[serde(default)]
    pub goes_nowcast: Option<GoesNowcastReport>,
    /// Live nearest NOAA Aviation Weather METAR/ASOS surface sensor observation
    #[serde(default)]
    pub metar: Option<MetarObservation>,
    /// HRRR 3 km surface sample (`PRATE`, `CSNOW`, `GUST`, `AOTK`, `SNOD`) retained for scrubbing
    #[serde(default)]
    pub hrrr_surface: Option<HrrrSurfaceSample>,
    /// Local hour (`0..23`) at which `hrrr_surface` is valid
    #[serde(default)]
    pub hrrr_valid_hour: Option<usize>,
    /// Per-hour (`0..23`) 1..365 km corridor horizon-gate transmittance (`0..100%`)
    #[serde(default)]
    pub hourly_gate_trans_pct: Vec<f32>,
    /// Per-hour (`0..23`) primary blocking cloud-wall distance (`km`) along solar corridor
    #[serde(default)]
    pub hourly_corridor_blocker_km: Vec<Option<f32>>,
    pub verdict: ActionableVerdict,
}

impl WeatherReport {
    fn valid_utc_for_hour(&self, local_hour: usize) -> DateTime<Utc> {
        let naive = NaiveDate::parse_from_str(&self.date_str, "%Y-%m-%d")
            .unwrap_or_else(|_| Utc::now().date_naive());
        Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
            + chrono::Duration::seconds(
                (local_hour as i64) * 3600 - self.utc_offset_seconds as i64,
            )
    }

    /// Dynamically re-advects the cached live GOES-18 / GOES-19 satellite field (`< 0.05 ms`, zero network)
    /// to any scrubbed `local_hour`, updating `lead_hours`, `fusion_weight`, and offshore cloud edge!
    pub fn goes_for_hour(&self, local_hour: usize) -> Option<GoesNowcastReport> {
        let g = self.goes_nowcast.as_ref()?;
        let valid_utc = self.valid_utc_for_hour(local_hour);
        let sp = solar_position(self.lat, self.lon, valid_utc);
        Some(g.re_advect_for_time(
            valid_utc,
            self.target_elev_m as f32,
            sp.azimuth_deg,
            sp.apparent_elevation_deg.max(0.5),
        ))
    }

    /// Instant zero-network hour scrub (`<0.1 ms`): updates `surface` and `verdict`
    /// cleanly for any hour `0..23` with live GOES/METAR fusion, 24h corridor gates, and real AOD/snowpack!
    pub fn verdict_for_hour(&self, local_hour: usize) -> (HourlySurfacePoint, ActionableVerdict) {
        self.verdict_for_hour_with_sat(local_hour, true)
    }

    /// Instant zero-network hour scrub with explicit `use_satellite` toggle for live Model-vs-GOES A/B comparison!
    pub fn verdict_for_hour_with_sat(
        &self,
        local_hour: usize,
        use_satellite: bool,
    ) -> (HourlySurfacePoint, ActionableVerdict) {
        let idx = local_hour.min(self.hourly.len().saturating_sub(1));
        let pt = self
            .hourly
            .get(idx)
            .cloned()
            .unwrap_or_else(|| self.surface.clone());
        let near_center = (local_hour as isize - self.local_hour as isize).abs() <= 1;
        let near_hrrr = self
            .hrrr_valid_hour
            .is_some_and(|hv| (local_hour as isize - hv as isize).abs() <= 1);
        let hour_consensus = self.consensus.for_hour(idx);
        let advected_goes = if use_satellite {
            self.goes_for_hour(local_hour)
        } else {
            None
        };
        let valid_utc = self.valid_utc_for_hour(local_hour);
        let metar_lead_hours = ((valid_utc - Utc::now()).num_minutes() as f32 / 60.0).abs();

        let (hrrr_precip, hrrr_snow, hrrr_gust, hrrr_aod, hrrr_snod) = if near_hrrr {
            if let Some(ref hs) = self.hrrr_surface {
                (
                    Some(hs.precip_rate_mm_hr),
                    Some(hs.is_snow),
                    Some(hs.wind_gust_kmh),
                    Some(hs.aod_550),
                    Some(hs.snow_depth_m),
                )
            } else {
                (None, None, None, None, None)
            }
        } else {
            (None, None, None, None, None)
        };

        let extras = SynthesisExtras {
            goes: advected_goes.as_ref(),
            metar: self.metar.as_ref(),
            metar_lead_hours,
            hourly_gate_trans_pct: self.hourly_gate_trans_pct.get(idx).copied(),
            corridor_blocker_km: self.hourly_corridor_blocker_km.get(idx).copied().flatten(),
            hrrr_snow_depth_m: hrrr_snod,
        };

        let v = synthesize_verdict_full(
            &pt,
            self.target_elev_m,
            if near_center {
                self.corridor_ray.as_ref()
            } else {
                None
            },
            if near_center {
                self.sky_dome_fire.as_ref()
            } else {
                None
            },
            &hour_consensus,
            self.nws.as_ref(),
            hrrr_precip,
            hrrr_snow,
            hrrr_gust,
            hrrr_aod,
            &extras,
        );
        (pt, v)
    }

    /// Returns the real 8-level tropospheric isobaric sounding (`925..250 hPa`) for `local_hour`.
    pub fn tropospheric_levels_for_hour(&self, local_hour: usize) -> &[TroposphericLevel] {
        if self.tropospheric_hourly.is_empty() {
            return &[];
        }
        let idx = local_hour.min(self.tropospheric_hourly.len().saturating_sub(1));
        &self.tropospheric_hourly[idx]
    }

    /// Returns the top `n` highest-scoring Sunrise/Sunset light windows across the next 7 days.
    pub fn top_light_windows(&self, n: usize) -> Vec<DayLightWindow> {
        let mut sorted = self.seven_day_light_windows.clone();
        sorted.sort_by(|a, b| {
            b.light_score
                .cmp(&a.light_score)
                .then_with(|| a.date_str.cmp(&b.date_str))
        });
        sorted.truncate(n);
        sorted
    }

    /// Returns all 7-day light windows matching `phase` (`Sunrise` or `Sunset`), ranked best-first.
    pub fn best_light_windows_for_phase(&self, phase: LightPhase) -> Vec<DayLightWindow> {
        let mut list: Vec<DayLightWindow> = self
            .seven_day_light_windows
            .iter()
            .filter(|w| w.phase == phase)
            .cloned()
            .collect();
        list.sort_by(|a, b| {
            b.light_score
                .cmp(&a.light_score)
                .then_with(|| a.date_str.cmp(&b.date_str))
        });
        list
    }

    /// Returns the best photographic light window (`Sunrise` or `Sunset`) on a specific `date_str`.
    pub fn best_window_for_date(&self, date_str: &str) -> Option<&DayLightWindow> {
        self.seven_day_light_windows
            .iter()
            .filter(|w| w.date_str == date_str)
            .max_by_key(|w| w.light_score)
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

fn inject_air_quality(hourly: &mut [HourlySurfacePoint], aq: Option<&AirQualityBundle>) {
    let Some(bundle) = aq else {
        return;
    };
    for (i, pt) in hourly.iter_mut().enumerate() {
        if let Some(a) = bundle.hourly.get(i) {
            if a.aod_550 > 0.01 {
                pt.aod_550 = a.aod_550.clamp(0.04, 2.5);
            }
            pt.pm2_5_ugm3 = a.pm2_5_ugm3.max(0.0);
            pt.us_aqi = a.us_aqi;
        }
    }
}

impl WeatherEngine {
    pub fn new(cache_dir: PathBuf) -> Self {
        Self { cache_dir }
    }

    /// **Tier 1 Fast Fetch (~0.5–1.5 s)**: Fetches Open-Meteo 16-station corridor, NOAA NWS,
    /// NOAA METAR/ASOS, Open-Meteo Air Quality, and NOAA GOES-18/19 all concurrently in parallel!
    pub fn fetch_tier1_fast(
        &self,
        lat: f64,
        lon: f64,
        target_elev_m: f64,
        date_str: &str,
        local_hour: usize,
        terrain: Option<&HybridTerrain>,
    ) -> Result<WeatherReport> {
        self.fetch_parallel_internal(lat, lon, target_elev_m, date_str, local_hour, terrain, None, false)
    }

    /// **Unified Single-Pass Full Weather + HRRR 3 km S3 Fetch (~2.5–4.5 s)**:
    /// Launches ALL 6 network data sources in parallel immediately (Open-Meteo 16-station +
    /// NOAA NWS + NOAA METAR + Open-Meteo Air Quality + NOAA GOES-18/19 + single-hour HRRR 3 km S3)
    /// while the caller streams USGS 3DEP Terrain DEM concurrently. Only waits for `terrain_rx`
    /// right before the ~15 ms in-process `pp-raycast` LUT evaluation!
    pub fn fetch_full_parallel_for_terrain(
        &self,
        lat: f64,
        lon: f64,
        target_elev_m: f64,
        date_str: &str,
        local_hour: usize,
        terrain_rx: Option<mpsc::Receiver<Option<Arc<HybridTerrain>>>>,
    ) -> Result<WeatherReport> {
        self.fetch_parallel_internal(
            lat,
            lon,
            target_elev_m,
            date_str,
            local_hour,
            None,
            terrain_rx,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn fetch_parallel_internal(
        &self,
        lat: f64,
        lon: f64,
        target_elev_m: f64,
        date_str: &str,
        local_hour: usize,
        terrain_ref: Option<&HybridTerrain>,
        terrain_rx: Option<mpsc::Receiver<Option<Arc<HybridTerrain>>>>,
        include_hrrr: bool,
    ) -> Result<WeatherReport> {
        let t0 = Instant::now();
        let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
            .unwrap_or_else(|_| Utc::now().date_naive());
        let approx_offset_h = (lon / 15.0).round() as i64;
        let approx_utc: DateTime<Utc> = Utc
            .from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
            + chrono::Duration::hours(local_hour as i64 - approx_offset_h);
        let sp = solar_position(lat, lon, approx_utc);

        // Fan out ALL external weather/sensor/satellite/HRRR fetches on a dedicated 16-worker I/O pool
        // so weather HTTP requests NEVER starve or deadlock against terrain tile downloads!
        static WEATHER_IO_POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
        let io_pool = WEATHER_IO_POOL.get_or_init(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(16)
                .thread_name(|i| format!("pp-wx-io-{}", i))
                .build()
                .expect("weather io thread pool")
        });
        let approx_temp_c = (15.0 - target_elev_m * 0.0065).clamp(-15.0, 22.0) as f32;

        let (((om_res, nws_res), (metar_res, aq_res)), (goes_raw, hrrr_res)) = io_pool.install(|| {
            rayon::join(
                || {
                    rayon::join(
                        || {
                            rayon::join(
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
                            )
                        },
                        || {
                            rayon::join(
                                || fetch_nearest_metar(lat, lon, target_elev_m, &self.cache_dir),
                                || fetch_air_quality(lat, lon, date_str, &self.cache_dir),
                            )
                        },
                    )
                },
                || {
                    rayon::join(
                        || {
                            fetch_goes_nowcast(
                                lat,
                                lon,
                                target_elev_m as f32,
                                approx_utc,
                                sp.azimuth_deg,
                                sp.apparent_elevation_deg.max(0.5),
                                approx_temp_c,
                                14.0,
                                270.0,
                                &[],
                                &self.cache_dir,
                            )
                        },
                        || {
                            if include_hrrr {
                                fetch_hrrr_s3_corridor(lat, lon, approx_utc, &self.cache_dir).ok()
                            } else {
                                None
                            }
                        },
                    )
                },
            )
        });

        let mut om = match om_res {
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
                            ..Default::default()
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
                        tropospheric_hourly: Vec::new(),
                        consensus: ModelConsensus {
                            model_names: vec![format!("NOAA NWS ({})", nws.office)],
                            cloud_total_pcts: vec![cloud_pct],
                            precip_mm_vals: vec![if is_rain || is_snow { 1.4 } else { 0.0 }],
                            spread_cloud_pct: 12.0,
                            ..Default::default()
                        },
                        daily_outlook: Vec::new(),
                        seven_day_light_windows: Vec::new(),
                        hourly_gate_trans_pct: Vec::new(),
                        hourly_corridor_blocker_km: Vec::new(),
                    }
                } else {
                    return Err(om_err);
                }
            }
        };

        // Inject live Open-Meteo Air Quality (AOD 550nm, PM2.5, US AQI) into all 24 hours
        inject_air_quality(&mut om.target_hourly, aq_res.as_ref());

        // Fuse official NOAA NWS hourly + 12h period forecasts into Open-Meteo for US locations
        if let Some(ref nws) = nws_res {
            fuse_nws_into_hourly(&mut om.target_hourly, nws, target_elev_m);
            fuse_nws_into_daily(&mut om.daily_outlook, nws);
            fuse_nws_into_light_windows(&mut om.seven_day_light_windows, nws);
        }

        let exact_utc = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
            + chrono::Duration::seconds((local_hour as i64) * 3600 - om.utc_offset_seconds as i64);
        let sp_exact = solar_position(lat, lon, exact_utc);
        let h_idx = local_hour.min(om.target_hourly.len().saturating_sub(1));
        let surface = om.target_hourly[h_idx].clone();

        // Re-advect the already-downloaded GOES satellite field to DST-exact UTC & solar azimuth (<0.05 ms!)
        let goes_nowcast = goes_raw.map(|g| {
            g.re_advect_for_time(
                exact_utc,
                target_elev_m as f32,
                sp_exact.azimuth_deg,
                sp_exact.apparent_elevation_deg.max(0.5),
            )
        });

        // Receive terrain (bounded to 6s so slow SRTM/3DEP downloads NEVER hang WeatherReady!)
        let terrain_owned: Option<Arc<HybridTerrain>> = terrain_rx.and_then(|rx| {
            rx.recv_timeout(std::time::Duration::from_secs(6))
                .ok()
                .flatten()
        });
        let terrain_opt: Option<&HybridTerrain> =
            terrain_ref.or(terrain_owned.as_deref());

        let (hrrr_grid, hrrr_surface, hrrr_cycle, tier) = if let Some(hrrr) = hrrr_res {
            (
                Some(hrrr.nested_grid),
                Some(hrrr.origin_surface),
                Some(hrrr.cycle_tag),
                2u8,
            )
        } else {
            (None, None, None, 1u8)
        };
        let used_nested_grid = hrrr_grid.is_some();
        let hrrr_valid_hour = if hrrr_surface.is_some() {
            Some(local_hour)
        } else {
            None
        };

        let corridor_state = AtmosphericCorridorState {
            azimuth_center_deg: sp_exact.azimuth_deg,
            max_corridor_km: DEFAULT_MAX_CORRIDOR_KM,
            stations: om.corridor_stations.clone(),
            nested_grid: hrrr_grid,
        };

        let (corridor_ray, sky_dome_fire, corridor_lut) = if let Some(terr) = terrain_opt {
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
            let lut = compute_corridor_radiative_lut(
                terr,
                &corridor_state,
                lat,
                lon,
                eval_el,
                if used_nested_grid { 90 } else { 72 },
                24,
            );
            (Some(cr), Some(sdf), Some(lut))
        } else {
            (None, None, None)
        };

        let tropo_now: &[TroposphericLevel] = om
            .tropospheric_hourly
            .get(h_idx)
            .map(|v| v.as_slice())
            .unwrap_or(&[]);

        let metar_lead_hours = ((exact_utc - Utc::now()).num_minutes() as f32 / 60.0).abs();
        let extras = SynthesisExtras {
            goes: goes_nowcast.as_ref(),
            metar: metar_res.as_ref(),
            metar_lead_hours,
            hourly_gate_trans_pct: om.hourly_gate_trans_pct.get(h_idx).copied(),
            corridor_blocker_km: om
                .hourly_corridor_blocker_km
                .get(h_idx)
                .copied()
                .flatten(),
            hrrr_snow_depth_m: hrrr_surface.as_ref().map(|hs| hs.snow_depth_m),
        };

        let verdict = synthesize_verdict_full(
            &surface,
            target_elev_m,
            corridor_ray.as_ref(),
            sky_dome_fire.as_ref(),
            &om.consensus,
            nws_res.as_ref(),
            hrrr_surface.as_ref().map(|hs| hs.precip_rate_mm_hr),
            hrrr_surface.as_ref().map(|hs| hs.is_snow),
            hrrr_surface.as_ref().map(|hs| hs.wind_gust_kmh),
            hrrr_surface.as_ref().map(|hs| hs.aod_550),
            &extras,
        );

        let corridor_slab = Some(TroposphericCorridorSlab::from_forecast_with_goes(
            &om.corridor_stations,
            tropo_now,
            &verdict.visual_state,
            target_elev_m as f32,
            sp_exact.apparent_elevation_deg as f32,
            goes_nowcast.as_ref(),
        ));

        Ok(WeatherReport {
            lat,
            lon,
            target_elev_m,
            date_str: date_str.to_string(),
            local_hour,
            utc_offset_seconds: om.utc_offset_seconds,
            sun_azimuth_deg: sp_exact.azimuth_deg,
            sun_elevation_deg: sp_exact.apparent_elevation_deg,
            tier,
            fetch_ms: t0.elapsed().as_millis() as u64,
            used_nested_grid: corridor_ray
                .as_ref()
                .map(|c| c.used_nested_grid)
                .unwrap_or(used_nested_grid),
            hrrr_cycle,
            hrrr_bracket_count: if hrrr_surface.is_some() { 1 } else { 0 },
            surface,
            hourly: om.target_hourly,
            daily_outlook: om.daily_outlook,
            seven_day_light_windows: om.seven_day_light_windows,
            consensus: om.consensus,
            nws: nws_res,
            corridor_ray,
            sky_dome_fire,
            corridor_lut,
            corridor_stations: om.corridor_stations,
            tropospheric_hourly: om.tropospheric_hourly,
            corridor_slab,
            goes_nowcast,
            metar: metar_res,
            hrrr_surface,
            hrrr_valid_hour,
            hourly_gate_trans_pct: om.hourly_gate_trans_pct,
            hourly_corridor_blocker_km: om.hourly_corridor_blocker_km,
            verdict,
        })
    }

    /// **Tier 2 Upgrade**: Enriches a Tier 1 report with live NOAA HRRR 3 km S3 single-hour
    /// (`wrfsfc` + `wrfprs` 9-slab sounding -> `NestedAtmosphericGrid`), re-evaluates `pp-raycast`
    /// (`evaluate_corridor_ray` + `evaluate_sky_dome_fire`), and builds the 360° `CorridorRadiativeLut`
    /// for live GPU alpenglow rendering (3× faster than legacy 3-hour bracket!).
    pub fn upgrade_to_tier2_hrrr(
        &self,
        mut report: WeatherReport,
        terrain: &HybridTerrain,
    ) -> WeatherReport {
        let t0 = Instant::now();
        let valid_utc = report.valid_utc_for_hour(report.local_hour);

        let Ok(hrrr) = fetch_hrrr_s3_corridor(report.lat, report.lon, valid_utc, &self.cache_dir)
        else {
            return report;
        };

        let eval_el = report.sun_elevation_deg.max(0.2);
        let mut stations = report.corridor_stations.clone();
        if stations.is_empty() {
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
        }
        let corridor_state = AtmosphericCorridorState {
            azimuth_center_deg: report.sun_azimuth_deg,
            max_corridor_km: DEFAULT_MAX_CORRIDOR_KM,
            stations: stations.clone(),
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

        let hs = hrrr.origin_surface.clone();
        let metar_lead_hours = ((valid_utc - Utc::now()).num_minutes() as f32 / 60.0).abs();
        let h_idx = report.local_hour.min(report.hourly.len().saturating_sub(1));
        let extras = SynthesisExtras {
            goes: report.goes_nowcast.as_ref(),
            metar: report.metar.as_ref(),
            metar_lead_hours,
            hourly_gate_trans_pct: report.hourly_gate_trans_pct.get(h_idx).copied(),
            corridor_blocker_km: report
                .hourly_corridor_blocker_km
                .get(h_idx)
                .copied()
                .flatten(),
            hrrr_snow_depth_m: Some(hs.snow_depth_m),
        };
        report.verdict = synthesize_verdict_full(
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
            &extras,
        );
        let tropo_now = report.tropospheric_levels_for_hour(report.local_hour);
        report.corridor_slab = Some(TroposphericCorridorSlab::from_forecast_with_goes(
            &stations,
            tropo_now,
            &report.verdict.visual_state,
            report.target_elev_m as f32,
            eval_el as f32,
            report.goes_nowcast.as_ref(),
        ));
        report.corridor_stations = stations;
        report.used_nested_grid = cr.used_nested_grid;
        report.corridor_ray = Some(cr);
        report.sky_dome_fire = Some(sdf);
        report.corridor_lut = Some(lut);
        report.hrrr_cycle = Some(hrrr.cycle_tag);
        report.hrrr_bracket_count = 1;
        report.hrrr_surface = Some(hs);
        report.hrrr_valid_hour = Some(report.local_hour);
        report.tier = 2;
        report.fetch_ms += t0.elapsed().as_millis() as u64;
        report
    }
}

/// Fuses official NOAA NWS `forecastHourly` and 12-hour `periods` into Open-Meteo's 24-hour
/// local series so US precipitation probability, weather codes, cloud decks, and wet/snow rates
/// match `weather.gov` accurately (preventing dry global-model misses on active storm days).
pub fn fuse_nws_into_hourly(
    hourly: &mut [HourlySurfacePoint],
    nws: &NwsForecastSummary,
    target_elev_m: f64,
) {
    for pt in hourly.iter_mut() {
        // `pt.time_iso` is `"YYYY-MM-DDTHH:00"` (local time)
        let prefix = pt.time_iso.get(0..13).unwrap_or("");
        let date_part = pt.time_iso.get(0..10).unwrap_or("");
        let hour_u: u32 = pt
            .time_iso
            .get(11..13)
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let is_day = (6..18).contains(&hour_u);

        // 1) Prefer exact hourly match from NWS `forecastHourly`
        let (matched_pop, matched_fc, matched_temp_f, matched_wind_mph) = if let Some(hp) = nws
            .hourly_periods
            .iter()
            .find(|h| !prefix.is_empty() && h.start_time_iso.starts_with(prefix))
        {
            (
                hp.precip_prob_pct,
                Some(hp.short_forecast.as_str()),
                Some(hp.temperature_f),
                Some(hp.wind_speed_mph),
            )
        } else if let Some(p) = nws.periods.iter().find(|p| {
            !date_part.is_empty()
                && p.start_time_iso.starts_with(date_part)
                && p.is_daytime == is_day
        }) {
            // 2) Fallback to matching 12-hour NWS period (covers earlier hours of today & days 4-5)
            (
                p.precip_prob_pct,
                Some(p.short_forecast.as_str()),
                Some(p.temperature_f),
                None,
            )
        } else {
            (None, None, None, None)
        };

        if let Some(pop) = matched_pop {
            pt.precip_prob_pct = pt.precip_prob_pct.max(pop);
        }
        if let Some(tf) = matched_temp_f {
            let nws_c = (tf - 32.0) * 5.0 / 9.0;
            // Blend smoothly toward official NWS elevation-grid temperature
            pt.temp_c = 0.45 * pt.temp_c + 0.55 * nws_c;
        }
        if let Some(wmph) = matched_wind_mph {
            if wmph > 0.5 {
                pt.wind_speed_kmh = pt.wind_speed_kmh.max(wmph * 1.60934);
            }
        }

        let Some(fc) = matched_fc else {
            continue;
        };
        let fc_low = fc.to_lowercase();
        let nws_pop = matched_pop.unwrap_or(pt.precip_prob_pct);
        let nws_storm = fc_low.contains("thunder") || fc_low.contains("t-storm");
        let nws_snow = fc_low.contains("snow")
            || fc_low.contains("flurr")
            || fc_low.contains("sleet")
            || fc_low.contains("wintry");
        let nws_rain = fc_low.contains("rain")
            || fc_low.contains("shower")
            || fc_low.contains("drizzle");
        let nws_fog = fc_low.contains("fog") || fc_low.contains("mist");
        let nws_overcast = fc_low.contains("cloudy") || fc_low.contains("overcast");

        if (nws_storm || nws_snow || nws_rain) && nws_pop >= 40.0 {
            let heavy = fc_low.contains("heavy");
            let likely = nws_pop >= 55.0
                || fc_low.contains("likely")
                || (!fc_low.contains("slight") && !fc_low.contains("chance"));

            pt.cloud_total_pct = pt.cloud_total_pct.max(if likely { 92.0 } else { 80.0 });
            pt.cloud_low_pct = pt.cloud_low_pct.max(if likely { 74.0 } else { 54.0 });
            pt.cloud_mid_pct = pt.cloud_mid_pct.max(if likely { 84.0 } else { 66.0 });

            if nws_storm {
                pt.weather_code = 95;
                pt.precip_mm_hr = pt.precip_mm_hr.max(if heavy { 5.0 } else { 2.2 });
                pt.rain_mm_hr = pt.rain_mm_hr.max(pt.precip_mm_hr);
            } else if nws_snow && (!nws_rain || pt.temp_c <= 1.2 || target_elev_m >= pt.freezing_level_m - 120.0) {
                if pt.weather_code < 71 {
                    pt.weather_code = if heavy { 75 } else { 73 };
                }
                if likely {
                    pt.snowfall_cm_hr = pt.snowfall_cm_hr.max(if heavy { 2.0 } else { 0.7 });
                    pt.precip_mm_hr = pt.precip_mm_hr.max(if heavy { 2.5 } else { 0.9 });
                }
            } else if nws_rain {
                if pt.weather_code < 51 {
                    pt.weather_code = if heavy {
                        65
                    } else if likely {
                        63
                    } else {
                        61
                    };
                }
                if likely {
                    pt.precip_mm_hr = pt.precip_mm_hr.max(if heavy {
                        4.5
                    } else if nws_pop >= 75.0 {
                        1.8
                    } else {
                        0.9
                    });
                    pt.rain_mm_hr = pt.rain_mm_hr.max(pt.precip_mm_hr);
                }
            }
        } else if nws_overcast && !fc_low.contains("partly") {
            pt.cloud_total_pct = pt.cloud_total_pct.max(82.0);
            pt.cloud_mid_pct = pt.cloud_mid_pct.max(68.0);
            if pt.weather_code < 3 {
                pt.weather_code = 3;
            }
        }

        if nws_fog {
            pt.visibility_m = pt.visibility_m.min(2000.0);
        }
    }
}

/// Fuses NWS 12-hour period PoP & rain/snow weather codes into Open-Meteo's 7-day strip.
pub fn fuse_nws_into_daily(daily: &mut [DailyForecastDay], nws: &NwsForecastSummary) {
    for day in daily.iter_mut() {
        for p in &nws.periods {
            if !p.start_time_iso.starts_with(&day.date_str) {
                continue;
            }
            if let Some(pop) = p.precip_prob_pct {
                day.precip_prob_max_pct = day.precip_prob_max_pct.max(pop);
            }
            let fc = p.short_forecast.to_lowercase();
            let pop = p.precip_prob_pct.unwrap_or(0.0);
            if pop >= 50.0 {
                if fc.contains("thunder") {
                    day.weather_code = 95;
                } else if fc.contains("snow") && day.weather_code < 71 {
                    day.weather_code = 73;
                } else if (fc.contains("rain") || fc.contains("shower")) && day.weather_code < 61 {
                    day.weather_code = 63;
                }
            }
        }
    }
}

/// Fuses official NOAA NWS hourly + 12-hour period forecasts into the 7-day Sunrise/Sunset
/// light-tracing windows so active US rain/snow storms are never recommended as prime golden-hour days.
pub fn fuse_nws_into_light_windows(windows: &mut [DayLightWindow], nws: &NwsForecastSummary) {
    for w in windows.iter_mut() {
        let peak_h = (w.peak_hour_local.round() as u32).min(23);
        let prefix = format!("{}T{:02}", w.date_str, peak_h);

        let matched = nws
            .hourly_periods
            .iter()
            .find(|h| h.start_time_iso.starts_with(&prefix))
            .map(|h| (h.precip_prob_pct, h.short_forecast.as_str(), Some(h.temperature_f)))
            .or_else(|| {
                nws.periods
                    .iter()
                    .find(|p| p.start_time_iso.starts_with(&w.date_str) && p.is_daytime)
                    .map(|p| (p.precip_prob_pct, p.short_forecast.as_str(), Some(p.temperature_f)))
            });

        let Some((pop_opt, fc, temp_f_opt)) = matched else {
            continue;
        };
        if let Some(tf) = temp_f_opt {
            w.temp_f = (0.45 * w.temp_f + 0.55 * tf as f32).round();
        }
        let nws_pop = pop_opt.unwrap_or(0.0) as f32;
        w.precip_prob_pct = w.precip_prob_pct.max(nws_pop.round());
        let fc_low = fc.to_lowercase();
        let is_storm = fc_low.contains("thunder") || fc_low.contains("t-storm");
        let is_snow = fc_low.contains("snow") || fc_low.contains("flurr") || fc_low.contains("wintry");
        let is_rain = fc_low.contains("rain") || fc_low.contains("shower") || fc_low.contains("drizzle");

        if (is_storm || is_snow || is_rain) && nws_pop >= 50.0 {
            let cap = if nws_pop >= 70.0 { 22 } else { 32 };
            w.light_score = w.light_score.min(cap);
            w.is_bust = true;
            w.horizon_gate_open_pct = w.horizon_gate_open_pct.min(25.0);
            w.phenomenon = if is_snow {
                "Snowstorm Bust".to_string()
            } else {
                "Rainstorm Bust".to_string()
            };
            w.causal_reason = format!(
                "NOAA NWS: {} ({:.0}% precip) · storm ceiling blocks direct golden light",
                fc, nws_pop
            );
        } else if (fc_low.contains("cloudy") || fc_low.contains("overcast"))
            && !fc_low.contains("partly")
            && !fc_low.contains("mostly sunny")
        {
            w.light_score = w.light_score.min(48);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nws_rain_fuses_over_dry_open_meteo_and_blocks_filtered_golden_light() {
        // Reproduces exact Yosemite 2026-11-30 bug:
        // Open-Meteo showed 100% overcast with 0 mm rain / 11% PoP at 16:00 while NOAA NWS
        // forecastHourly predicted 70% "Light Rain Likely" at 41°F.
        let mut hourly = vec![HourlySurfacePoint {
            time_iso: "2026-11-30T16:00".into(),
            temp_c: 4.5,
            dewpoint_c: 2.0,
            rh_pct: 84.0,
            cloud_total_pct: 100.0,
            cloud_low_pct: 30.0,
            cloud_mid_pct: 80.0,
            cloud_high_pct: 90.0,
            precip_prob_pct: 11.0,
            precip_mm_hr: 0.0,
            rain_mm_hr: 0.0,
            snowfall_cm_hr: 0.0,
            weather_code: 3,
            wind_speed_kmh: 9.0,
            wind_gust_kmh: 16.0,
            wind_dir_deg: 185.0,
            visibility_m: 14000.0,
            freezing_level_m: 2950.0,
            cape_jkg: 0.0,
            pbl_height_m: 1100.0,
            ..Default::default()
        }];
        let nws = NwsForecastSummary {
            office: "HNX".into(),
            periods: vec![NwsPeriod {
                name: "Today".into(),
                start_time_iso: "2026-11-30T10:00:00-08:00".into(),
                is_daytime: true,
                temperature_f: 41.0,
                wind_speed: "5 to 10 mph".into(),
                wind_direction: "S".into(),
                precip_prob_pct: Some(70.0),
                short_forecast: "Light Rain Likely".into(),
                detailed_forecast: "Rain likely. Chance of precipitation is 70%.".into(),
            }],
            hourly_periods: vec![NwsHourlyPeriod {
                start_time_iso: "2026-11-30T16:00:00-08:00".into(),
                is_daytime: true,
                temperature_f: 41.0,
                precip_prob_pct: Some(70.0),
                wind_speed_mph: 7.5,
                wind_direction: "S".into(),
                short_forecast: "Light Rain Likely".into(),
            }],
            alerts: vec![],
        };

        fuse_nws_into_hourly(&mut hourly, &nws, 2690.0);
        let pt = &hourly[0];
        assert!(pt.precip_prob_pct >= 70.0);
        assert!(pt.weather_code >= 61, "Expected rain WMO code, got {}", pt.weather_code);
        assert!(pt.precip_mm_hr >= 0.8);

        let consensus = ModelConsensus {
            model_names: vec!["HRRR".into()],
            cloud_total_pcts: vec![100.0],
            precip_mm_vals: vec![1.0],
            spread_cloud_pct: 10.0,
            ..Default::default()
        };
        let v = synthesize_verdict(pt, 2690.0, None, None, &consensus, Some(&nws), None, None, None, None);
        assert_ne!(v.headline, "Filtered Golden Light");
        assert!(
            v.headline.contains("Rain") || v.headline.contains("Snow"),
            "Expected inclement rain/snow headline, got '{}'",
            v.headline
        );
        assert!(v.visual_state.rain_intensity > 0.25 || v.visual_state.snow_intensity > 0.25);

        // Also verify 7-day light window NWS fusion downgrades falsely optimistic rainy day!
        let mut windows = vec![score_day_light_window(
            "2026-11-30",
            "Today",
            LightPhase::Sunset,
            LightWindowInputs {
                peak_hour_local: 16.25,
                window_start_h: 15.85,
                window_end_h: 16.75,
                local_low_pct: 25.0,
                local_mid_pct: 30.0,
                local_high_pct: 45.0,
                gate_low_pct: 15.0,
                gate_mid_pct: 20.0,
                gate_high_pct: 30.0,
                gate_precip_mm: 0.0,
                precip_prob_pct: 15.0,
                precip_mm_hr: 0.0,
                snowfall_cm_hr: 0.0,
                prior_3h_precip_prob_pct: 10.0,
                prior_3h_precip_mm: 0.0,
                temp_c: 8.0,
                wind_kmh: 10.0,
                visibility_m: 24000.0,
            },
        )];
        assert!(windows[0].light_score >= 70);
        fuse_nws_into_light_windows(&mut windows, &nws);
        assert!(windows[0].is_bust);
        assert!(windows[0].light_score <= 22);
        assert!(windows[0].phenomenon.contains("Rain"));
    }

    #[test]
    fn test_full_24h_scrubbing_preserves_corridor_gates_and_aod() {
        let mut hourly = Vec::with_capacity(24);
        for h in 0..24 {
            hourly.push(HourlySurfacePoint {
                time_iso: format!("2026-12-03T{:02}:00", h),
                cloud_total_pct: 42.0,
                cloud_low_pct: 12.0,
                cloud_mid_pct: 28.0,
                cloud_high_pct: 48.0,
                rh_pct: 55.0,
                visibility_m: 28_000.0,
                aod_550: if h == 17 { 1.10 } else { 0.08 },
                pm2_5_ugm3: if h == 17 { 95.0 } else { 5.0 },
                us_aqi: if h == 17 { 172 } else { 22 },
                ..Default::default()
            });
        }
        let mut gate_pcts = vec![85.0f32; 24];
        gate_pcts[8] = 14.0; // Blocked eastern horizon wall at 08:00 (9 hours away from local_hour=17!)
        let mut blockers = vec![None; 24];
        blockers[8] = Some(46.0);

        let consensus = ModelConsensus {
            model_names: vec!["HRRR/Best".into(), "ECMWF IFS".into()],
            cloud_total_pcts: vec![42.0, 40.0],
            cloud_low_pcts: vec![12.0, 10.0],
            cloud_mid_pcts: vec![28.0, 26.0],
            cloud_high_pcts: vec![48.0, 46.0],
            precip_mm_vals: vec![0.0, 0.0],
            spread_cloud_pct: 4.0,
            ..Default::default()
        };
        let surface = hourly[16].clone();
        let verdict = synthesize_verdict(&surface, 2690.0, None, None, &consensus, None, None, None, None, None);

        let report = WeatherReport {
            lat: 37.7459,
            lon: -119.5332,
            target_elev_m: 2690.0,
            date_str: "2026-12-03".into(),
            local_hour: 16,
            utc_offset_seconds: -28800,
            sun_azimuth_deg: 242.0,
            sun_elevation_deg: 4.5,
            tier: 2,
            fetch_ms: 1200,
            used_nested_grid: true,
            hrrr_cycle: Some("20261203_18z".into()),
            hrrr_bracket_count: 1,
            surface,
            hourly,
            daily_outlook: Vec::new(),
            seven_day_light_windows: Vec::new(),
            consensus,
            nws: None,
            corridor_ray: None,
            sky_dome_fire: None,
            corridor_lut: None,
            corridor_stations: Vec::new(),
            tropospheric_hourly: Vec::new(),
            corridor_slab: None,
            goes_nowcast: None,
            metar: None,
            hrrr_surface: None,
            hrrr_valid_hour: Some(16),
            hourly_gate_trans_pct: gate_pcts,
            hourly_corridor_blocker_km: blockers,
            verdict,
        };

        // Scrubbing far from report.local_hour (08:00 vs 16:00) MUST still see the 14% blocked gate at 46 km!
        let (_, v_blocked) = report.verdict_for_hour_with_sat(8, false);
        let (_, v_open) = report.verdict_for_hour_with_sat(12, false);
        assert!(
            v_blocked.why_score.horizon_gate_pct + 20 < v_open.why_score.horizon_gate_pct,
            "Scrubbing to blocked 08:00 gate should sharply drop transmittance ({}% vs open {}%)",
            v_blocked.why_score.horizon_gate_pct,
            v_open.why_score.horizon_gate_pct
        );
        assert!(
            v_blocked.why_score.primary_driver.contains("46 km"),
            "Expected corridor blocker callout in primary_driver, got '{}'",
            v_blocked.why_score.primary_driver
        );

        // Scrubbing to smoky 17:00 MUST pick up real hourly AOD=1.10 / PM2.5=95 instead of hardcoded 0.09!
        let (_, v_smoke) = report.verdict_for_hour_with_sat(17, false);
        assert!(
            v_smoke.visual_state.aod_550 >= 1.0,
            "Expected real hourly AOD 1.10, got {:.2}",
            v_smoke.visual_state.aod_550
        );
        assert!(v_smoke.light_quality_score + 15 < v_open.light_quality_score);
    }
}
