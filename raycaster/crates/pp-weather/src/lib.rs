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
pub mod archetypes;
pub mod cache;
pub mod calendar;
pub mod calibration;
pub mod consensus;
pub mod field_card;
pub mod geocode;
pub mod goes;
pub mod grib2_common;
pub mod hdf5_mini;
pub mod hrrr_grib2;
pub mod hunt;
pub mod metar;
pub mod nws;
pub mod open_meteo;
pub mod orographic;
pub mod providers;
pub mod raob;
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
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::{mpsc, Arc};
use std::time::Instant;

pub use air_quality::{
    fetch_air_quality, fetch_air_quality_for_target_utc, AirQualityBundle, HourlyAirQuality,
    SmokeRegime,
};
pub use archetypes::{
    compute_light_archetypes, parse_archetype_code, terrain_disk_visibility_from_horizon,
    ArchetypeProbability, FieldGuideRef, LightArchetypeId, LightArchetypeInputs,
    LightArchetypeProfile, ARCHETYPE_ORDER,
};
pub use calibration::{
    calibrate_inversion_clearance_pct, calibrate_transmittance, is_coastal_marine_zone,
    CalibratedTransmittance,
};
pub use consensus::{
    detect_bimodal_regime_split, evaluate_consensus_ensemble, BimodalRegimeSplit,
    ConsensusDiagnostics, ForecastRegime, ModelWeightSummary,
};
pub use goes::{
    fetch_goes_nowcast, satellite_fusion_weight, GoesCorridorSample, GoesMotionVector,
    GoesNowcastReport, GoesSatellite, GOES_GRID_DIM, GOES_HALF_SPAN_KM,
};
pub use hrrr_grib2::{
    fetch_hrrr_s3_bracket, fetch_hrrr_s3_corridor, HrrrBracketResult, HrrrCorridorResult,
    HrrrSurfaceSample,
};
pub use metar::{fetch_nearest_metar, metar_fusion_weight, MetarCloudLayer, MetarObservation};
pub use nws::{
    fetch_nws_active_alerts, fetch_nws_summary, NwsAlert, NwsForecastSummary, NwsGridHour,
    NwsHourlyPeriod, NwsPeriod,
};
pub use open_meteo::{
    fetch_open_meteo_corridor, fetch_open_meteo_corridor_at_elev, DailyForecastDay,
    HourlySurfacePoint, ModelConsensus, OpenMeteoCorridorBundle, TroposphericLevel,
    CORRIDOR_BACKOFF_KM, TROPOSPHERIC_PRESSURE_HPA,
};
pub use orographic::{
    evaluate_orographic_from_profile, evaluate_orographic_terrain, OrographicAdjustment,
    OrographicRegime,
};
pub use providers::{
    fetch_commercial_ensemble_members, fetch_commercial_ensemble_members_at_elev,
    sample_commercial_hunt_batch, ModelCorridorMember, ModelFamily,
};
pub use raob::{fetch_nearest_raob, RaobLevel, RaobSounding};
pub use troposphere::{
    compute_five_minute_light_curve, compute_five_minute_light_curve_for_location,
    compute_five_minute_light_curve_with_optics, score_day_light_window, smooth_high_cloud_canvas,
    smooth_mid_cloud_canvas, CorridorGateSummary, DayLightWindow, LightPhase, LightWindowInputs,
    PeakCurvePoint, PeakMomentKind, TroposphericCorridorSlab, CANONICAL_LIGHT_GATES_KM,
    SLAB_ALT_BINS, SLAB_DIST_BINS, SLAB_MAX_ALT_M, SLAB_MAX_DIST_KM,
};
pub use verdict::{
    score_corridor_window_continuous, synthesize_verdict, synthesize_verdict_full,
    synthesize_verdict_with_satellite, ActionableVerdict, ConfidenceTier, ForecastQuantile,
    HazardBadge, HazardSeverity, LightPhaseMode, MetarFusionDelta, PrecipKind,
    ProbabilisticForecast, SatelliteFusionDelta, SunsetQualityGrade, SynthesisExtras,
    WeatherVisualState, WhyThisScore,
};
pub use verify::{
    append_verification_sample, append_verification_sample_with_lead,
    summarize_verification_stats, ForecastVerificationEntry, VerificationSummary,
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
    /// Per-hour (`0..23`) Eastern (Sunrise) 70 km gate transmittance (`0..100%`)
    #[serde(default)]
    pub hourly_sunrise_gate_trans_pct: Vec<f32>,
    /// Per-hour (`0..23`) Western (Sunset) 70 km gate transmittance (`0..100%`)
    #[serde(default)]
    pub hourly_sunset_gate_trans_pct: Vec<f32>,
    /// Per-hour (`0..23`) primary blocking cloud-wall distance (`km`) along solar corridor
    #[serde(default)]
    pub hourly_corridor_blocker_km: Vec<Option<f32>>,
    /// Nearest operational upper-air RAOB radiosonde sounding & detected inversion lid
    #[serde(default)]
    pub raob: Option<RaobSounding>,
    /// Phase-2 commercial-safe multi-source BMA/EMOS consensus diagnostics & weights
    #[serde(default)]
    pub consensus_diagnostics: Option<ConsensusDiagnostics>,
    /// License-compliant data-source attribution strings (NOAA, ECMWF CC-BY-4.0, MET Norway, etc.)
    #[serde(default)]
    pub source_attributions: Vec<String>,
    /// Optional 360-degree 3D DEM terrain horizon elevation ring (`deg` per 1° azimuth `0..360°`)
    #[serde(default)]
    pub terrain_horizon_ring_deg: Vec<f32>,
    /// 3D Wind × Terrain orographic cap-cloud / Foehn clearing / lenticular wave adjustment
    #[serde(default)]
    pub orographic_adjustment: Option<OrographicAdjustment>,
    pub verdict: ActionableVerdict,
}

/// Linearly samples a 360-bin (`1°` azimuth) terrain horizon elevation ring (`deg`).
pub fn sample_horizon_ring(ring: &[f32], azimuth_deg: f64) -> Option<f32> {
    if ring.len() < 360 {
        return None;
    }
    let az = azimuth_deg.rem_euclid(360.0);
    let i0 = (az.floor() as usize) % 360;
    let i1 = (i0 + 1) % 360;
    let frac = (az - az.floor()) as f32;
    Some(ring[i0] * (1.0 - frac) + ring[i1] * frac)
}

/// Computes lead hours between the forecast valid timestamp and the actual METAR observation time
/// (falls back to `Utc::now()` only when `obs_time_utc` is missing or unparseable).
fn metar_lead_hours_from_obs(valid_utc: DateTime<Utc>, metar: Option<&MetarObservation>) -> f32 {
    let ref_utc = metar
        .and_then(|m| DateTime::parse_from_rfc3339(&m.obs_time_utc).ok())
        .map(|dt| dt.with_timezone(&Utc))
        .unwrap_or_else(Utc::now);
    ((valid_utc - ref_utc).num_minutes() as f32 / 60.0).abs()
}

/// Estimates the physical marine/valley inversion lid ASL (m) from RAOB sounding or surface PBL.
/// Anchors to the moist capping inversion **base** when RAOB confirms stratus below + dry air above!
fn estimate_inversion_top_m(
    raob: Option<&RaobSounding>,
    surface: &HourlySurfacePoint,
    target_elev_m: f64,
    is_coastal: bool,
) -> Option<f64> {
    if let Some(r) = raob {
        // Cloud-sea stratus top sits at the inversion base when a moist capping inversion is present
        let inv_m = if r.is_moist_capping_inversion {
            r.inversion_base_asl_m.or(r.inversion_top_asl_m)
        } else {
            r.inversion_top_asl_m.or(r.inversion_base_asl_m)
        };
        if let Some(top_m) = inv_m {
            if top_m > 60.0 && top_m < 3800.0 {
                return Some(top_m as f64);
            }
        }
    }
    if is_coastal && surface.pbl_height_m > 80.0 && surface.pbl_height_m < 2200.0 {
        // Coastal marine stratus top sits above adjacent sea surface
        let est = (surface.pbl_height_m + target_elev_m.min(180.0)).clamp(150.0, 2200.0);
        return Some(est);
    }
    None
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
            sp.apparent_elevation_deg.max(-4.5),
        ))
    }

    /// Instant zero-network hour scrub (`<0.1 ms`): updates `surface` and `verdict`
    /// cleanly for any hour `0..23` with live GOES/METAR fusion, dual-direction E/W corridor gates,
    /// phase-aware Daylight/Golden/NightAstro semantics, and real AOD/snowpack!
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
        let exact_center = local_hour == self.local_hour;
        let near_center = (local_hour as isize - self.local_hour as isize).abs() <= 1;
        let near_hrrr = self
            .hrrr_valid_hour
            .is_some_and(|hv| (local_hour as isize - hv as isize).abs() <= 1);
        let hour_consensus = if exact_center {
            self.consensus.clone()
        } else {
            self.consensus.for_hour(idx)
        };
        let advected_goes = if use_satellite {
            if exact_center {
                self.goes_nowcast.clone()
            } else {
                self.goes_for_hour(local_hour)
            }
        } else {
            None
        };
        let valid_utc = self.valid_utc_for_hour(local_hour);
        let sp = solar_position(self.lat, self.lon, valid_utc);
        let metar_lead_hours = metar_lead_hours_from_obs(valid_utc, self.metar.as_ref());
        let lead_hours_f32 = ((valid_utc - Utc::now()).num_minutes() as f32 / 60.0).max(0.0);
        let is_coastal = is_coastal_marine_zone(self.lat, self.lon, self.target_elev_m);
        let inversion_top_m =
            estimate_inversion_top_m(self.raob.as_ref(), &pt, self.target_elev_m, is_coastal);

        // Select directional horizon gate so scrubbing between morning (East) & evening (West)
        // never evaluates the anti-solar sky!
        let same_half_day = (local_hour < 12) == (self.local_hour < 12);
        let directional_gate = if same_half_day {
            self.hourly_gate_trans_pct.get(idx).copied()
        } else if local_hour < 12 {
            self.hourly_sunrise_gate_trans_pct
                .get(idx)
                .copied()
                .or_else(|| self.hourly_gate_trans_pct.get(idx).copied())
        } else {
            self.hourly_sunset_gate_trans_pct
                .get(idx)
                .copied()
                .or_else(|| self.hourly_gate_trans_pct.get(idx).copied())
        };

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

        let terrain_horizon_el_deg =
            sample_horizon_ring(&self.terrain_horizon_ring_deg, sp.azimuth_deg);
        let terrain_disk_fraction = terrain_horizon_el_deg.map(|hor_el| {
            terrain_disk_visibility_from_horizon(sp.apparent_elevation_deg as f32, hor_el)
        });

        let extras = SynthesisExtras {
            goes: advected_goes.as_ref(),
            metar: self.metar.as_ref(),
            metar_lead_hours,
            hourly_gate_trans_pct: directional_gate,
            corridor_blocker_km: self.hourly_corridor_blocker_km.get(idx).copied().flatten(),
            hrrr_snow_depth_m: hrrr_snod,
            inversion_top_m,
            is_coastal,
            consensus_diag: if near_center {
                self.consensus_diagnostics.as_ref()
            } else {
                None
            },
            sun_el_deg: Some(sp.apparent_elevation_deg),
            lead_hours: Some(lead_hours_f32),
            has_raob_anchor: self.raob.is_some(),
            is_moist_capping_inversion: self
                .raob
                .as_ref()
                .is_some_and(|r| r.is_moist_capping_inversion),
            terrain_horizon_el_deg,
            terrain_disk_fraction,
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

    /// Attaches a 360-degree 3D DEM terrain horizon elevation ring (`deg` per 1° azimuth) to this
    /// report, immediately re-evaluating `self.verdict` and enriching `self.seven_day_light_windows`
    /// with each day's exact solar-azimuth terrain horizon elevation!
    pub fn attach_terrain_horizon_ring(&mut self, ring_360: Vec<f32>) {
        if ring_360.len() < 360 {
            return;
        }
        self.terrain_horizon_ring_deg = ring_360;
        let (_, updated_verdict) = self.verdict_for_hour(self.local_hour);
        self.verdict = updated_verdict;

        let lat = self.lat;
        let lon = self.lon;
        let utc_off = self.utc_offset_seconds as i64;
        let elev_m = self.target_elev_m as f32;
        for w in &mut self.seven_day_light_windows {
            if let Ok(naive) = NaiveDate::parse_from_str(&w.date_str, "%Y-%m-%d") {
                if let Some(ndt) = naive.and_hms_opt(0, 0, 0) {
                    let dt = Utc.from_utc_datetime(&ndt)
                        + chrono::Duration::seconds(
                            (w.peak_hour_local as f64 * 3600.0).round() as i64 - utc_off,
                        );
                    let sp = solar_position(lat, lon, dt);
                    if let Some(hor_el) =
                        sample_horizon_ring(&self.terrain_horizon_ring_deg, sp.azimuth_deg)
                    {
                        w.apply_terrain_horizon_el(hor_el, elev_m);
                    }
                }
            }
        }
    }

    /// Computes a lightweight 24-hour (`0..23`) dominant photographic light-archetype strip
    /// `(local_hour, dominant_archetype, dominant_prob_pct)` for timeline color ribbons.
    pub fn hourly_archetype_strip(&self, use_satellite: bool) -> Vec<(usize, LightArchetypeId, u8)> {
        let n = self.hourly.len().clamp(1, 24);
        let mut strip = Vec::with_capacity(n);
        for hr in 0..n {
            let (_, v) = self.verdict_for_hour_with_sat(hr, use_satellite);
            if let Some(ref prof) = v.light_archetypes {
                strip.push((hr, prof.dominant, prof.dominant_prob_pct));
            }
        }
        strip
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
        if let Some(a) = bundle.for_time_or_index(Some(pt.time_iso.as_str()), i) {
            if a.aod_550 > 0.01 {
                pt.aod_550 = a.aod_550.clamp(0.04, 2.5);
            }
            pt.pm2_5_ugm3 = a.pm2_5_ugm3.max(0.0);
            pt.us_aqi = a.us_aqi;
            pt.dust_ugm3 = a.dust_ugm3.max(0.0);
        }
    }
}

/// Source-priority AOD injection into corridor stations BEFORE `pp-raycast`:
/// HRRR AOTK / CAMS / GEFS-Aerosols override Koschmieder visibility-inferred AOD cleanly
/// (replacing the previous one-way `.max()` ratchet that kept foggy Koschmieder AOD inflated!).
fn inject_aod_into_corridor_stations(
    stations: &mut [CorridorStationProfile],
    surface_aod: f32,
    hrrr_aod: Option<f64>,
    has_real_aod_model: bool,
) {
    let eff_aod = match hrrr_aod {
        Some(h) if surface_aod > 0.25 => (h as f32).max(surface_aod * 0.90),
        Some(h) => h as f32,
        None => surface_aod,
    }
    .clamp(0.04, 2.5) as f64;
    for st in stations.iter_mut() {
        if has_real_aod_model || hrrr_aod.is_some() {
            st.aod_550nm = eff_aod;
        } else {
            st.aod_550nm = st.aod_550nm.max(eff_aod);
        }
    }
}

/// Injects live advected GOES-18 / GOES-19 satellite cloud observations into near/mid corridor
/// stations (`0..140 km` ONLY, preserving `140..380 km` distant NWP horizon clouds untouched!)
/// BEFORE running `pp-raycast`, so 3D sky rendering and `CorridorRadiativeLut` reflect live
/// offshore cloud clearing/walls!
fn inject_goes_into_corridor_stations(
    stations: &mut [CorridorStationProfile],
    goes: Option<&GoesNowcastReport>,
    surface: &HourlySurfacePoint,
) {
    let Some(g) = goes.filter(|g| g.fusion_weight > 0.05) else {
        return;
    };
    let active_precip = surface.precip_mm_hr >= 0.25 || surface.snowfall_cm_hr >= 0.12;
    let sw = (g.fusion_weight * 0.85).clamp(0.0, 0.72) as f64;
    for st in stations.iter_mut() {
        if st.distance_km > 140.0 {
            continue;
        }
        // Taper smoothly between 110..140 km so there is no step seam at 140 km
        let dist_taper = if st.distance_km <= 110.0 {
            1.0
        } else {
            ((140.0 - st.distance_km) / 30.0).clamp(0.0, 1.0)
        };
        let (s_low, s_mid, s_high) = g.sample_advected_corridor(st.distance_km as f32);
        let upper_occ = ((s_high.max(s_mid * 0.85) - 0.38) / 0.38).clamp(0.0, 1.0) as f64;
        let w_low = if active_precip {
            0.0
        } else {
            sw * dist_taper * (1.0 - upper_occ)
        };
        let w_mid = if active_precip {
            0.0
        } else {
            sw * dist_taper * (1.0 - upper_occ * 0.75)
        };
        let w_high = sw * dist_taper;

        for band in &mut st.cloud_bands {
            if band.label == "low" || band.base_asl_m < 2400.0 {
                band.cloud_fraction =
                    (band.cloud_fraction * (1.0 - w_low) + (s_low as f64) * w_low).clamp(0.0, 1.0);
            } else if band.label == "mid" || band.base_asl_m < 6400.0 {
                band.cloud_fraction =
                    (band.cloud_fraction * (1.0 - w_mid) + (s_mid as f64) * w_mid).clamp(0.0, 1.0);
            } else {
                band.cloud_fraction = (band.cloud_fraction * (1.0 - w_high)
                    + (s_high as f64) * w_high)
                    .clamp(0.0, 1.0);
            }
        }
    }
}

/// Propagates official NOAA NWS storm/overcast upgrades into near-field corridor stations (`<= 35 km`)
/// so `pp-raycast` sees the same precipitating storm ceiling as `surface`!
fn propagate_nws_into_near_corridor(
    stations: &mut [CorridorStationProfile],
    surface: &HourlySurfacePoint,
) {
    let is_storm = surface.precip_mm_hr >= 0.4 || surface.snowfall_cm_hr >= 0.25 || surface.weather_code >= 51;
    if !is_storm && surface.cloud_total_pct < 82.0 {
        return;
    }
    let low_floor = (surface.cloud_low_pct / 100.0).clamp(0.0, 1.0);
    let mid_floor = (surface.cloud_mid_pct / 100.0).clamp(0.0, 1.0);
    for st in stations.iter_mut() {
        if st.distance_km > 35.0 {
            continue;
        }
        let w = (1.0 - st.distance_km / 40.0).clamp(0.15, 1.0);
        for band in &mut st.cloud_bands {
            if band.label == "low" || band.base_asl_m < 2400.0 {
                band.cloud_fraction = band.cloud_fraction.max(low_floor * w);
            } else if band.label == "mid" || band.base_asl_m < 6400.0 {
                band.cloud_fraction = band.cloud_fraction.max(mid_floor * w);
            }
        }
    }
}

/// Converts Open-Meteo's orthogonal model consensus snapshot into `ModelCorridorMember`s
/// (excluding families already directly supplied by native GRIB2/commercial feeds).
fn open_meteo_consensus_to_members(
    consensus: &ModelConsensus,
    gate_trans_pct: f32,
    lead_hours: f32,
    existing_families: &HashSet<ModelFamily>,
) -> Vec<ModelCorridorMember> {
    let mut out = Vec::new();
    for (i, name) in consensus.model_names.iter().enumerate() {
        let family = if name.contains("AIFS") {
            ModelFamily::EcmwfAifs
        } else if name.contains("ECMWF") || name.contains("IFS") {
            ModelFamily::EcmwfIfs
        } else if name.contains("GFS") {
            ModelFamily::NoaaGfs
        } else if name.contains("ICON-D2") {
            ModelFamily::DwdIconD2
        } else if name.contains("ICON") {
            ModelFamily::DwdIcon
        } else if name.contains("AROME") {
            ModelFamily::MeteoFranceArome
        } else if name.contains("JMA") || name.contains("MSM") {
            ModelFamily::JmaMsm
        } else if name.contains("HRDPS") {
            ModelFamily::EcccHrdps
        } else if name.contains("GEM") {
            // Map global ECCC GEM cleanly to `EcccGemGlobal` (fixes collision with 2.5 km HRDPS!)
            ModelFamily::EcccGemGlobal
        } else if name.contains("HRRR") {
            ModelFamily::NoaaHrrr
        } else {
            continue;
        };
        if existing_families.contains(&family) {
            continue;
        }
        let low = consensus.cloud_low_pcts.get(i).copied().unwrap_or(30.0) as f32;
        let mid = consensus.cloud_mid_pcts.get(i).copied().unwrap_or(30.0) as f32;
        let high = consensus.cloud_high_pcts.get(i).copied().unwrap_or(30.0) as f32;
        let prec = consensus.precip_mm_vals.get(i).copied().unwrap_or(0.0) as f32;
        let gate_block = (100.0 - gate_trans_pct).clamp(0.0, 100.0);
        let gate_low = (0.55 * low + 0.45 * gate_block).clamp(0.0, 100.0);
        let gate_mid = (0.60 * mid + 0.40 * gate_block).clamp(0.0, 100.0);
        out.push(ModelCorridorMember {
            family,
            model_name: name.clone(),
            resolution_km: match family {
                ModelFamily::MeteoFranceArome => 1.3,
                ModelFamily::DwdIconD2 => 2.2,
                ModelFamily::EcccHrdps => 2.5,
                ModelFamily::NoaaHrrr => 3.0,
                ModelFamily::JmaMsm => 5.0,
                ModelFamily::DwdIcon => 13.0,
                ModelFamily::EcccGemGlobal => 15.0,
                ModelFamily::EcmwfIfs => 25.0,
                ModelFamily::NoaaGfs => 25.0,
                _ => 25.0,
            },
            lead_hours,
            cloud_low_pct: low,
            cloud_mid_pct: mid,
            cloud_high_pct: high,
            cloud_total_pct: low.max(mid).max(high),
            gate_low_pct: gate_low,
            gate_mid_pct: gate_mid,
            gate_high_pct: high,
            precip_mm_hr: prec,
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
        });
    }
    out
}

fn infer_family_from_name(name: &str) -> Option<ModelFamily> {
    if name.contains("HRRR") {
        Some(ModelFamily::NoaaHrrr)
    } else if name.contains("NBM") {
        Some(ModelFamily::NoaaNbm)
    } else if name.contains("NAM") {
        Some(ModelFamily::NoaaNamNest)
    } else if name.contains("AIFS") {
        Some(ModelFamily::EcmwfAifs)
    } else if name.contains("ECMWF") || name.contains("IFS") {
        Some(ModelFamily::EcmwfIfs)
    } else if name.contains("GEFS") {
        Some(ModelFamily::NoaaGefs)
    } else if name.contains("GFS") {
        Some(ModelFamily::NoaaGfs)
    } else if name.contains("HRDPS") {
        Some(ModelFamily::EcccHrdps)
    } else if name.contains("GEM") {
        Some(ModelFamily::EcccGemGlobal)
    } else if name.contains("ICON-D2") {
        Some(ModelFamily::DwdIconD2)
    } else if name.contains("ICON") {
        Some(ModelFamily::DwdIcon)
    } else if name.contains("AROME") {
        Some(ModelFamily::MeteoFranceArome)
    } else if name.contains("JMA") || name.contains("MSM") {
        Some(ModelFamily::JmaMsm)
    } else if name.contains("MET") {
        Some(ModelFamily::MetNorway)
    } else {
        None
    }
}

/// Merges additional direct commercial-safe NWP members into `ModelConsensus`, deduplicating
/// cleanly by `ModelFamily` so native GRIB2 feeds never duplicate Open-Meteo entries!
fn merge_members_into_consensus(
    consensus: &mut ModelConsensus,
    members: &[ModelCorridorMember],
) {
    let mut existing_families: HashSet<ModelFamily> = consensus
        .model_names
        .iter()
        .filter_map(|n| infer_family_from_name(n))
        .collect();
    let mut existing_names: HashSet<String> = consensus
        .model_names
        .iter()
        .map(|s| s.to_lowercase())
        .collect();
    for m in members {
        let key = m.model_name.to_lowercase();
        if existing_families.contains(&m.family) || existing_names.contains(&key) {
            continue;
        }
        existing_families.insert(m.family);
        existing_names.insert(key);
        consensus.model_names.push(m.model_name.clone());
        consensus.cloud_low_pcts.push(m.cloud_low_pct as f64);
        consensus.cloud_mid_pcts.push(m.cloud_mid_pct as f64);
        consensus.cloud_high_pcts.push(m.cloud_high_pct as f64);
        consensus.cloud_total_pcts.push(m.cloud_total_pct as f64);
        consensus.precip_mm_vals.push(m.precip_mm_hr as f64);
    }
    if consensus.cloud_total_pcts.len() >= 2 {
        let mn = consensus
            .cloud_total_pcts
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let mx = consensus
            .cloud_total_pcts
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        consensus.spread_cloud_pct = (mx - mn).clamp(0.0, 100.0);
    }
}

/// Builds a 6-station physical 3D corridor profile (`0..220 km`) from commercial GRIB2/HRRR members
/// so commercial mode without Open-Meteo still drives full 3D `pp-raycast` and `TroposphericCorridorSlab`!
fn build_commercial_corridor_stations(
    lat: f64,
    lon: f64,
    target_elev_m: f64,
    sun_azimuth_deg: f64,
    base_low: f64,
    base_mid: f64,
    base_high: f64,
    gate_low: f64,
    gate_mid: f64,
    gate_high: f64,
    base_temp_c: f64,
    base_aod: f64,
) -> Vec<CorridorStationProfile> {
    let dists = [0.0_f64, 10.0, 35.0, 75.0, 140.0, 220.0];
    let r_earth = 6371.0_f64;
    let lat1 = lat.to_radians();
    let lon1 = lon.to_radians();
    let brng = sun_azimuth_deg.to_radians();
    let mut stations = Vec::with_capacity(dists.len());
    for &d_km in &dists {
        let ang = d_km / r_earth;
        let lat2 = (lat1.sin() * ang.cos() + lat1.cos() * ang.sin() * brng.cos()).asin();
        let lon2 = lon1
            + (brng.sin() * ang.sin() * lat1.cos())
                .atan2(ang.cos() - lat1.sin() * lat2.sin());
        let far_w = (d_km / 90.0).clamp(0.0, 1.0);
        let lo = ((base_low * (1.0 - far_w) + gate_low * far_w) / 100.0).clamp(0.0, 1.0);
        let mi = ((base_mid * (1.0 - far_w) + gate_mid * far_w) / 100.0).clamp(0.0, 1.0);
        let hi = ((base_high * (1.0 - far_w) + gate_high * far_w) / 100.0).clamp(0.0, 1.0);
        let elev = if d_km < 1.0 {
            target_elev_m
        } else {
            (target_elev_m * (1.0 - (d_km / 260.0).min(0.6))).max(0.0)
        };
        let low_base = (elev + 450.0).min(2600.0);
        let mut bands = Vec::with_capacity(3);
        if lo > 0.02 {
            bands.push(pp_raycast::CloudLayerBand {
                label: "low".into(),
                base_asl_m: low_base,
                top_asl_m: (low_base + 1400.0).min(3800.0),
                cloud_fraction: lo,
                optical_depth_vertical: 4.0 + lo * 18.0,
                aspect_ratio_h_over_d: 0.12,
                characteristic_cell_km: 8.0,
                ice_fraction: if base_temp_c < -2.0 { 0.35 } else { 0.0 },
            });
        }
        if mi > 0.02 {
            bands.push(pp_raycast::CloudLayerBand {
                label: "mid".into(),
                base_asl_m: 3400.0_f64.max(elev + 1000.0),
                top_asl_m: 6200.0,
                cloud_fraction: mi,
                optical_depth_vertical: 2.5 + mi * 10.0,
                aspect_ratio_h_over_d: 0.18,
                characteristic_cell_km: 8.0,
                ice_fraction: 0.45,
            });
        }
        if hi > 0.02 {
            bands.push(pp_raycast::CloudLayerBand {
                label: "high".into(),
                base_asl_m: 7800.0,
                top_asl_m: 11_200.0,
                cloud_fraction: hi,
                optical_depth_vertical: 0.35 + hi * 1.4,
                aspect_ratio_h_over_d: 0.10,
                characteristic_cell_km: 12.0,
                ice_fraction: 1.0,
            });
        }
        stations.push(CorridorStationProfile {
            distance_km: d_km,
            azimuth_deg: Some(sun_azimuth_deg),
            lat: lat2.to_degrees(),
            lon: lon2.to_degrees(),
            surface_elevation_m: elev,
            surface_temp_c: base_temp_c.clamp(-55.0, 52.0),
            surface_pressure_hpa: 1013.25
                * (1.0 - 2.25577e-5 * elev).clamp(0.2, 1.0).powf(5.25588),
            lapse_rate_k_km: 6.5,
            inversion_base_asl_m: 0.0,
            inversion_top_asl_m: 0.0,
            inversion_strength_k: 0.0,
            boundary_layer_top_asl_m: (elev + 1200.0).min(4200.0),
            aod_550nm: base_aod.clamp(0.04, 2.5),
            angstrom_exponent: 1.3,
            aerosol_scale_height_m: 1500.0,
            aerosol_ssa: 0.94,
            ozone_du: 300.0,
            cloud_bands: bands,
        });
    }
    stations
}

/// Synthesizes a clean fallback `OpenMeteoCorridorBundle` from direct commercial-safe NWP members
/// (NOAA NBM/NAM/GFS, ECMWF AWS S3, ECCC HRDPS, MET Norway), HRRR, and/or NWS when Open-Meteo is
/// unavailable or gated in commercial mode without an API key.
#[allow(clippy::too_many_arguments)]
fn synthesize_commercial_fallback_bundle(
    lat: f64,
    lon: f64,
    target_elev_m: f64,
    date_str: &str,
    sun_azimuth_deg: f64,
    approx_offset_h: i64,
    nws: Option<&NwsForecastSummary>,
    members: &[ModelCorridorMember],
    hrrr: Option<&HrrrCorridorResult>,
) -> Option<OpenMeteoCorridorBundle> {
    if members.is_empty() && nws.is_none() && hrrr.is_none() {
        return None;
    }

    let mut low_acc = 0.0f64;
    let mut mid_acc = 0.0f64;
    let mut high_acc = 0.0f64;
    let mut gate_low_acc = 0.0f64;
    let mut gate_mid_acc = 0.0f64;
    let mut gate_high_acc = 0.0f64;
    let mut prec_acc = 0.0f64;
    let mut temp_acc = 0.0f64;
    let mut temp_n = 0usize;
    let mut wind_acc = 0.0f64;
    let mut wind_n = 0usize;
    let mut model_names = Vec::new();
    let mut c_lows = Vec::new();
    let mut c_mids = Vec::new();
    let mut c_highs = Vec::new();
    let mut c_tots = Vec::new();
    let mut p_vals = Vec::new();

    for m in members {
        low_acc += m.cloud_low_pct as f64;
        mid_acc += m.cloud_mid_pct as f64;
        high_acc += m.cloud_high_pct as f64;
        gate_low_acc += m.gate_low_pct as f64;
        gate_mid_acc += m.gate_mid_pct as f64;
        gate_high_acc += m.gate_high_pct as f64;
        prec_acc += m.precip_mm_hr as f64;
        if let Some(t) = m.temp_c {
            temp_acc += t as f64;
            temp_n += 1;
        }
        if let Some(w) = m.wind_kmh {
            wind_acc += w as f64;
            wind_n += 1;
        }
        model_names.push(m.model_name.clone());
        c_lows.push(m.cloud_low_pct as f64);
        c_mids.push(m.cloud_mid_pct as f64);
        c_highs.push(m.cloud_high_pct as f64);
        c_tots.push(m.cloud_total_pct as f64);
        p_vals.push(m.precip_mm_hr as f64);
    }

    let (base_low, base_mid, base_high, g_low, g_mid, g_high, base_prec, base_temp, base_wind) =
        if !members.is_empty() {
            let n = members.len() as f64;
            (
                low_acc / n,
                mid_acc / n,
                high_acc / n,
                gate_low_acc / n,
                gate_mid_acc / n,
                gate_high_acc / n,
                prec_acc / n,
                if temp_n > 0 { temp_acc / temp_n as f64 } else { 10.0 },
                if wind_n > 0 { wind_acc / wind_n as f64 } else { 12.0 },
            )
        } else if let Some(h) = hrrr {
            let s = &h.origin_surface;
            let w = (s.wind_u_east_ms.hypot(s.wind_v_north_ms) * 3.6).max(2.0);
            let hm = h.to_corridor_member_for_azimuth(3.0, sun_azimuth_deg);
            model_names.push("NOAA HRRR 3km".into());
            c_lows.push(s.low_cloud_pct);
            c_mids.push(s.mid_cloud_pct);
            c_highs.push(s.high_cloud_pct);
            c_tots.push(s.low_cloud_pct.max(s.mid_cloud_pct).max(s.high_cloud_pct));
            p_vals.push(s.precip_rate_mm_hr);
            (
                s.low_cloud_pct,
                s.mid_cloud_pct,
                s.high_cloud_pct,
                hm.gate_low_pct as f64,
                hm.gate_mid_pct as f64,
                hm.gate_high_pct as f64,
                s.precip_rate_mm_hr,
                s.temp_c,
                w,
            )
        } else {
            let nws_s = nws?;
            let p0 = nws_s.periods.first();
            let temp_c = p0.map(|p| (p.temperature_f - 32.0) * 5.0 / 9.0).unwrap_or(10.0);
            let fc_low = p0.map(|p| p.short_forecast.to_lowercase()).unwrap_or_default();
            let is_wet = fc_low.contains("rain") || fc_low.contains("snow") || fc_low.contains("shower");
            let cc = if fc_low.contains("clear") || fc_low.contains("sunny") {
                15.0
            } else if fc_low.contains("partly") {
                48.0
            } else if fc_low.contains("mostly cloudy") {
                78.0
            } else if fc_low.contains("cloud") || is_wet {
                90.0
            } else {
                40.0
            };
            model_names.push(format!("NOAA NWS ({})", nws_s.office));
            c_lows.push(cc * 0.5);
            c_mids.push(cc * 0.65);
            c_highs.push(cc * 0.55);
            c_tots.push(cc);
            p_vals.push(if is_wet { 1.4 } else { 0.0 });
            (
                cc * 0.5,
                cc * 0.65,
                cc * 0.55,
                cc * 0.5,
                cc * 0.65,
                cc * 0.55,
                if is_wet { 1.4 } else { 0.0 },
                temp_c,
                12.0,
            )
        };

    let base_tot = base_low.max(base_mid).max(base_high);
    let is_snow = base_prec >= 0.15 && base_temp <= 1.0;
    let wmo = if is_snow {
        73
    } else if base_prec >= 0.2 {
        63
    } else if base_tot > 75.0 {
        3
    } else if base_tot > 35.0 {
        2
    } else {
        0
    };
    let hourly_pts: Vec<HourlySurfacePoint> = (0..24)
        .map(|h| HourlySurfacePoint {
            time_iso: format!("{}T{:02}:00", date_str, h),
            temp_c: base_temp,
            dewpoint_c: base_temp - 4.0,
            rh_pct: if base_prec >= 0.2 { 86.0 } else { 58.0 },
            cloud_total_pct: base_tot,
            cloud_low_pct: base_low,
            cloud_mid_pct: base_mid,
            cloud_high_pct: base_high,
            precip_prob_pct: if base_prec >= 0.2 { 70.0 } else { 10.0 },
            precip_mm_hr: base_prec,
            rain_mm_hr: if is_snow { 0.0 } else { base_prec },
            snowfall_cm_hr: if is_snow { base_prec * 0.9 } else { 0.0 },
            weather_code: wmo,
            wind_speed_kmh: base_wind,
            wind_gust_kmh: base_wind * 1.4,
            wind_dir_deg: 260.0,
            visibility_m: if base_prec >= 0.2 { 7000.0 } else { 24_000.0 },
            freezing_level_m: (target_elev_m + (base_temp / 0.0065)).clamp(0.0, 5500.0),
            cape_jkg: 0.0,
            pbl_height_m: 1100.0,
            ..Default::default()
        })
        .collect();

    let mut consensus = ModelConsensus {
        model_names,
        cloud_total_pcts: c_tots,
        cloud_low_pcts: c_lows,
        cloud_mid_pcts: c_mids,
        cloud_high_pcts: c_highs,
        precip_mm_vals: p_vals,
        spread_cloud_pct: 12.0,
        ..Default::default()
    };
    if consensus.cloud_total_pcts.len() >= 2 {
        let mn = consensus.cloud_total_pcts.iter().copied().fold(f64::INFINITY, f64::min);
        let mx = consensus.cloud_total_pcts.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        consensus.spread_cloud_pct = (mx - mn).clamp(0.0, 100.0);
    }

    let gate_tau = ((g_low / 100.0) * 1.15 + (g_mid / 100.0) * 0.65 + (g_high / 100.0) * 0.12)
        .clamp(0.0, 2.2);
    let gate_trans = (100.0 * (-1.35 * gate_tau).exp()).clamp(2.0, 98.0) as f32;
    let corridor_stations = build_commercial_corridor_stations(
        lat,
        lon,
        target_elev_m,
        sun_azimuth_deg,
        base_low,
        base_mid,
        base_high,
        g_low,
        g_mid,
        g_high,
        base_temp,
        0.09,
    );

    Some(OpenMeteoCorridorBundle {
        date_str: date_str.to_string(),
        origin_lat: lat,
        origin_lon: lon,
        sun_azimuth_deg,
        utc_offset_seconds: (approx_offset_h * 3600) as i32,
        target_hourly: hourly_pts,
        corridor_stations,
        tropospheric_hourly: Vec::new(),
        consensus,
        daily_outlook: Vec::new(),
        seven_day_light_windows: Vec::new(),
        hourly_gate_trans_pct: vec![gate_trans; 24],
        hourly_sunrise_gate_trans_pct: vec![gate_trans; 24],
        hourly_sunset_gate_trans_pct: vec![gate_trans; 24],
        hourly_corridor_blocker_km: vec![None; 24],
    })
}

/// Converts operational RAOB radiosonde vertical levels into `TroposphericLevel`s so commercial mode
/// (without Open-Meteo) still feeds real upper-air winds (`850/700/500/300 hPa`) and moisture into
/// GOES multi-level advection and `TroposphericCorridorSlab`!
fn raob_to_tropospheric_levels(raob: &RaobSounding) -> Vec<TroposphericLevel> {
    let mut out = Vec::new();
    for lv in &raob.levels {
        if lv.pressure_hpa < 200.0 || lv.pressure_hpa > 950.0 {
            continue;
        }
        let dew_dep = lv
            .dewpoint_c
            .map(|td| (lv.temp_c - td).max(0.0))
            .unwrap_or(10.0);
        let rh_pct = (100.0 * (-0.068 * dew_dep).exp()).clamp(5.0, 100.0);
        let cloud_cover_pct = if dew_dep <= 2.0 {
            85.0
        } else if dew_dep <= 4.5 {
            ((4.5 - dew_dep) / 2.5 * 65.0).clamp(0.0, 65.0)
        } else {
            0.0
        };
        out.push(TroposphericLevel {
            pressure_hpa: lv.pressure_hpa.round() as u16,
            altitude_asl_m: lv.alt_asl_m,
            cloud_cover_pct,
            rh_pct,
            temp_c: lv.temp_c,
            wind_east_ms: lv.wind_east_ms.unwrap_or(0.0),
            wind_north_ms: lv.wind_north_ms.unwrap_or(0.0),
        });
    }
    out
}

impl WeatherEngine {
    pub fn new(cache_dir: PathBuf) -> Self {
        Self { cache_dir }
    }

    /// **Tier 1 Fast Fetch (~0.5–1.5 s)**: Fetches Open-Meteo 16-station corridor (when licensed),
    /// NOAA NWS, NOAA METAR/ASOS, Air Quality / GEFS-Aerosols, MET Norway, RAOB sounding, and
    /// NOAA GOES-18/19 all concurrently in parallel!
    pub fn fetch_tier1_fast(
        &self,
        lat: f64,
        lon: f64,
        target_elev_m: f64,
        date_str: &str,
        local_hour: usize,
        terrain: Option<&HybridTerrain>,
    ) -> Result<WeatherReport> {
        self.fetch_parallel_internal(
            lat,
            lon,
            target_elev_m,
            date_str,
            local_hour,
            terrain,
            None,
            false,
        )
    }

    /// **Unified Single-Pass Full Weather + Multi-Source Consensus + HRRR 3 km S3 Fetch (~2.5–4.5 s)**:
    /// Launches ALL weather/sensor/satellite/RAOB/commercial-ensemble/HRRR fetches in parallel
    /// immediately while the caller streams USGS 3DEP Terrain DEM concurrently. Only waits for
    /// `terrain_rx` right before the ~15 ms in-process `pp-raycast` LUT evaluation!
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
        if cache::validate_iso_date(date_str).is_none() {
            return Err(anyhow::anyhow!("Invalid ISO date '{}'", date_str));
        }
        let t0 = Instant::now();
        let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
            .unwrap_or_else(|_| Utc::now().date_naive());
        let approx_offset_h = (lon / 15.0).round() as i64;
        let approx_utc: DateTime<Utc> = Utc
            .from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
            + chrono::Duration::hours(local_hour as i64 - approx_offset_h);
        let sp = solar_position(lat, lon, approx_utc);
        let is_coastal = is_coastal_marine_zone(lat, lon, target_elev_m);
        let raob_ref_utc = Utc::now();

        // Fan out ALL external weather/sensor/satellite/RAOB/commercial-ensemble/HRRR fetches on
        // a dedicated 16-worker I/O pool so weather HTTP requests NEVER starve or deadlock terrain tiles!
        static WEATHER_IO_POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
        let io_pool = WEATHER_IO_POOL.get_or_init(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(16)
                .thread_name(|i| format!("pp-wx-io-{}", i))
                .build()
                .expect("weather io thread pool")
        });
        let approx_temp_c = (15.0 - target_elev_m * 0.0065).clamp(-15.0, 22.0) as f32;
        let fetch_heavy_commercial = include_hrrr || cache::is_commercial_mode();

        let (
            ((om_res, nws_res), (metar_res, aq_res)),
            ((goes_raw, hrrr_res), (raob_res, commercial_members)),
        ) = io_pool.install(|| {
            rayon::join(
                || {
                    rayon::join(
                        || {
                            rayon::join(
                                || {
                                    fetch_open_meteo_corridor_at_elev(
                                        lat,
                                        lon,
                                        Some(target_elev_m),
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
                                || {
                                    fetch_air_quality_for_target_utc(
                                        lat,
                                        lon,
                                        date_str,
                                        Some(approx_utc),
                                        Some(sp.azimuth_deg),
                                        &self.cache_dir,
                                    )
                                },
                            )
                        },
                    )
                },
                || {
                    rayon::join(
                        || {
                            rayon::join(
                                || {
                                    fetch_goes_nowcast(
                                        lat,
                                        lon,
                                        target_elev_m as f32,
                                        approx_utc,
                                        sp.azimuth_deg,
                                        sp.apparent_elevation_deg.max(-4.5),
                                        approx_temp_c,
                                        14.0,
                                        270.0,
                                        &[],
                                        &self.cache_dir,
                                    )
                                },
                                || {
                                    if include_hrrr {
                                        fetch_hrrr_s3_corridor(lat, lon, approx_utc, &self.cache_dir)
                                            .ok()
                                    } else {
                                        None
                                    }
                                },
                            )
                        },
                        || {
                            rayon::join(
                                || {
                                    // Always query latest real operational sounding (`Utc::now()`),
                                    // never a future forecast date (which guarantees 404!).
                                    fetch_nearest_raob(
                                        lat,
                                        lon,
                                        is_coastal,
                                        raob_ref_utc,
                                        &self.cache_dir,
                                    )
                                },
                                || {
                                    fetch_commercial_ensemble_members_at_elev(
                                        lat,
                                        lon,
                                        sp.azimuth_deg,
                                        approx_utc,
                                        Some(target_elev_m),
                                        fetch_heavy_commercial,
                                        &self.cache_dir,
                                    )
                                },
                            )
                        },
                    )
                },
            )
        });

        let mut om = match om_res {
            Ok(b) => b,
            Err(om_err) => {
                if let Some(fb) = synthesize_commercial_fallback_bundle(
                    lat,
                    lon,
                    target_elev_m,
                    date_str,
                    sp.azimuth_deg,
                    approx_offset_h,
                    nws_res.as_ref(),
                    &commercial_members,
                    hrrr_res.as_ref(),
                ) {
                    fb
                } else {
                    return Err(om_err);
                }
            }
        };

        // Inject time-aligned live Air Quality / GEFS-Aerosols (AOD 550nm, PM2.5, dust, US AQI) into all 24 hours
        let has_real_aod_model = aq_res.is_some();
        inject_air_quality(&mut om.target_hourly, aq_res.as_ref());

        // Fuse official NOAA NWS numeric NDFD grid + hourly + 12h period forecasts for US locations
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

        // Wire RAOB vertical sounding levels into `tropo_now` when Open-Meteo sounding is absent!
        let mut tropo_now: Vec<TroposphericLevel> = om
            .tropospheric_hourly
            .get(h_idx)
            .cloned()
            .unwrap_or_default();
        if tropo_now.len() < 2 {
            if let Some(ref r) = raob_res {
                tropo_now = raob_to_tropospheric_levels(r);
            }
        }

        // Refine GOES satellite field with real DST-exact UTC, real surface T, and real 850/700/500/300 hPa winds!
        let goes_nowcast = goes_raw.map(|g| {
            g.refine_with_real_meteorology(
                exact_utc,
                target_elev_m as f32,
                sp_exact.azimuth_deg,
                sp_exact.apparent_elevation_deg.max(-4.5),
                surface.temp_c as f32,
                surface.wind_speed_kmh,
                surface.wind_dir_deg,
                &tropo_now,
            )
        });

        // Receive terrain (bounded to 6s so slow SRTM/3DEP downloads NEVER hang WeatherReady!)
        let terrain_owned: Option<Arc<HybridTerrain>> = terrain_rx.and_then(|rx| {
            rx.recv_timeout(std::time::Duration::from_secs(6))
                .ok()
                .flatten()
        });
        let terrain_opt: Option<&HybridTerrain> = terrain_ref.or(terrain_owned.as_deref());

        let lead_hours_f32 = ((exact_utc - Utc::now()).num_minutes() as f32 / 60.0).max(0.0);
        // Sample HRRR 3 km NestedAtmosphericGrid along exact sun azimuth for true gate clouds & inversion!
        let hrrr_member = hrrr_res
            .as_ref()
            .map(|h| h.to_corridor_member_for_azimuth(lead_hours_f32, sp_exact.azimuth_deg));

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

        // Inject source-priority AOD, NWS near-field storm updates, and advected GOES (`0..140 km` only)
        // into corridor stations BEFORE running `pp-raycast`!
        inject_aod_into_corridor_stations(
            &mut om.corridor_stations,
            surface.aod_550,
            hrrr_surface.as_ref().map(|hs| hs.aod_550),
            has_real_aod_model,
        );
        propagate_nws_into_near_corridor(&mut om.corridor_stations, &surface);
        inject_goes_into_corridor_stations(
            &mut om.corridor_stations,
            goes_nowcast.as_ref(),
            &surface,
        );

        let corridor_state = AtmosphericCorridorState {
            azimuth_center_deg: sp_exact.azimuth_deg,
            max_corridor_km: DEFAULT_MAX_CORRIDOR_KM,
            stations: om.corridor_stations.clone(),
            nested_grid: hrrr_grid,
        };

        // Pass unclamped twilight sun elevation (`>= -4.5°`) to `pp-raycast` so post-sunset / pre-sunrise
        // alpenglow & curved-Earth cirrus illumination trace the true physical twilight angle!
        let (corridor_ray, sky_dome_fire, corridor_lut) = if let Some(terr) = terrain_opt {
            let eval_el = sp_exact.apparent_elevation_deg.max(-4.5);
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

        // Assemble deduplicated multi-source Phase-2 ensemble (direct commercial GRIB2 + HRRR + Open-Meteo orthogonal members)
        let mut all_members: Vec<ModelCorridorMember> = Vec::new();
        let mut seen_families: HashSet<ModelFamily> = HashSet::new();
        if let Some(hm) = hrrr_member {
            seen_families.insert(hm.family);
            all_members.push(hm);
        }
        for m in commercial_members {
            if seen_families.insert(m.family) {
                all_members.push(m);
            }
        }
        let base_gate_pct = corridor_ray
            .as_ref()
            .map(|c| (c.transmittance_p50 * 100.0) as f32)
            .or_else(|| om.hourly_gate_trans_pct.get(h_idx).copied())
            .unwrap_or((100.0 - surface.cloud_total_pct * 0.75) as f32);
        let om_members = open_meteo_consensus_to_members(
            &om.consensus,
            base_gate_pct,
            lead_hours_f32,
            &seen_families,
        );
        for m in om_members {
            if seen_families.insert(m.family) {
                all_members.push(m);
            }
        }
        merge_members_into_consensus(&mut om.consensus, &all_members);

        let metar_lead_hours = metar_lead_hours_from_obs(exact_utc, metar_res.as_ref());
        let metar_w = metar_res
            .as_ref()
            .map(|m| metar_fusion_weight(metar_lead_hours, m.obs_age_minutes, m.fusion_eligible))
            .unwrap_or(0.0);
        let goes_obs_opt = goes_nowcast
            .as_ref()
            .filter(|g| g.fusion_weight > 0.05)
            .map(|g| {
                let sigma = (28.0 * (1.0 - g.fusion_weight as f64 * 0.72)).clamp(8.0, 28.0);
                (g.gate_transmittance_pct as f64, sigma)
            });
        let metar_obs_opt = metar_res
            .as_ref()
            .filter(|_| metar_w > 0.05)
            .map(|m| {
                let sigma = (24.0 * (1.0 - metar_w as f64 * 0.65)).clamp(8.0, 24.0);
                (m.sky_cover_pct as f64, sigma)
            });

        let consensus_diagnostics = evaluate_consensus_ensemble(
            &all_members,
            lat,
            lon,
            target_elev_m,
            lead_hours_f32 as f64,
            goes_obs_opt,
            metar_obs_opt,
            raob_res.is_some(),
        );
        let mut source_attributions = consensus_diagnostics
            .as_ref()
            .map(|d| d.source_attributions.clone())
            .unwrap_or_default();
        if nws_res.is_some() && !source_attributions.iter().any(|s| s.contains("NWS")) {
            source_attributions.push("NOAA/NWS Forecasts (Public Domain)".into());
        }
        if goes_nowcast.is_some() && !source_attributions.iter().any(|s| s.contains("GOES")) {
            source_attributions.push("NOAA GOES-18/19 ABI Satellite".into());
        }
        if metar_res.is_some() && !source_attributions.iter().any(|s| s.contains("METAR")) {
            source_attributions.push("NOAA AWC METAR/ASOS".into());
        }

        let inversion_top_m =
            estimate_inversion_top_m(raob_res.as_ref(), &surface, target_elev_m, is_coastal);

        // 3D Wind × Terrain Orographic Cap-Cloud / Leeward Foehn Clearing / Standing Lenticular Physics
        let orographic_adjustment = terrain_ref.map(|t| {
            // Prefer 700–850 hPa tropospheric ridge-level flow when available, else surface wind
            let ridge_lvl = tropo_now
                .iter()
                .find(|l| (700..=850).contains(&l.pressure_hpa));
            let (w_kmh, w_dir, rh) = if let Some(rl) = ridge_lvl {
                let spd_ms = (rl.wind_east_ms as f64).hypot(rl.wind_north_ms as f64);
                // Meteorological wind direction FROM which wind blows (0° = from North, 270° = from West)
                let from_deg = ((-rl.wind_east_ms as f64).atan2(-rl.wind_north_ms as f64))
                    .to_degrees()
                    .rem_euclid(360.0);
                (spd_ms * 3.6, from_deg, rl.rh_pct as f64)
            } else {
                (surface.wind_speed_kmh, surface.wind_dir_deg, surface.rh_pct)
            };
            orographic::evaluate_orographic_terrain(
                t,
                lat,
                lon,
                target_elev_m,
                w_kmh,
                w_dir,
                rh,
            )
        });
        let mut surface_eff = surface.clone();
        let mut gate_eff = om.hourly_gate_trans_pct.get(h_idx).copied();
        if let Some(ref oro) = orographic_adjustment {
            if oro.regime != orographic::OrographicRegime::Neutral {
                surface_eff.cloud_low_pct =
                    (surface_eff.cloud_low_pct + oro.low_cloud_delta_pct as f64).clamp(0.0, 100.0);
                surface_eff.cloud_mid_pct =
                    (surface_eff.cloud_mid_pct + oro.mid_cloud_delta_pct as f64).clamp(0.0, 100.0);
                surface_eff.cloud_high_pct =
                    (surface_eff.cloud_high_pct + oro.high_cloud_delta_pct as f64).clamp(0.0, 100.0);
                if let Some(ref mut g) = gate_eff {
                    *g = (*g + oro.gate_boost_pct).clamp(0.0, 100.0);
                }
            }
        }

        let extras = SynthesisExtras {
            goes: goes_nowcast.as_ref(),
            metar: metar_res.as_ref(),
            metar_lead_hours,
            hourly_gate_trans_pct: gate_eff,
            corridor_blocker_km: om
                .hourly_corridor_blocker_km
                .get(h_idx)
                .copied()
                .flatten(),
            hrrr_snow_depth_m: hrrr_surface.as_ref().map(|hs| hs.snow_depth_m),
            inversion_top_m,
            is_coastal,
            consensus_diag: consensus_diagnostics.as_ref(),
            sun_el_deg: Some(sp_exact.apparent_elevation_deg),
            lead_hours: Some(lead_hours_f32),
            has_raob_anchor: raob_res.is_some(),
            is_moist_capping_inversion: raob_res
                .as_ref()
                .is_some_and(|r| r.is_moist_capping_inversion),
            ..Default::default()
        };

        let verdict = synthesize_verdict_full(
            &surface_eff,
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
            &tropo_now,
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
            surface: surface_eff,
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
            hourly_sunrise_gate_trans_pct: om.hourly_sunrise_gate_trans_pct,
            hourly_sunset_gate_trans_pct: om.hourly_sunset_gate_trans_pct,
            hourly_corridor_blocker_km: om.hourly_corridor_blocker_km,
            raob: raob_res,
            consensus_diagnostics,
            source_attributions,
            terrain_horizon_ring_deg: Vec::new(),
            orographic_adjustment,
            verdict,
        })
    }

    /// **Tier 2 Upgrade**: Enriches a Tier 1 report with live NOAA HRRR 3 km S3 single-hour
    /// (`wrfsfc` + `wrfprs` 9-slab sounding -> `NestedAtmosphericGrid`), rebuilds Phase-2 BMA
    /// consensus with HRRR's 3 km corridor gate, re-evaluates `pp-raycast` with unclamped twilight
    /// elevation, and builds the 360° `CorridorRadiativeLut` for live GPU alpenglow rendering.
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

        let eval_el = report.sun_elevation_deg.max(-4.5);
        let mut stations = report.corridor_stations.clone();
        if stations.is_empty() {
            if let Ok(om) = fetch_open_meteo_corridor_at_elev(
                report.lat,
                report.lon,
                Some(report.target_elev_m),
                report.sun_azimuth_deg,
                &report.date_str,
                report.local_hour,
                &self.cache_dir,
            ) {
                stations = om.corridor_stations;
            }
        }
        let hs = hrrr.origin_surface.clone();
        let lead_hours_f32 = ((valid_utc - Utc::now()).num_minutes() as f32 / 60.0).max(0.0);
        let hrrr_member = hrrr.to_corridor_member_for_azimuth(lead_hours_f32, report.sun_azimuth_deg);

        inject_aod_into_corridor_stations(
            &mut stations,
            report.surface.aod_550,
            Some(hs.aod_550),
            true,
        );
        propagate_nws_into_near_corridor(&mut stations, &report.surface);
        inject_goes_into_corridor_stations(
            &mut stations,
            report.goes_nowcast.as_ref(),
            &report.surface,
        );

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

        // Rebuild full Phase-2 consensus incorporating the newly arrived 3 km HRRR corridor member!
        let mut all_members = vec![hrrr_member.clone()];
        let mut seen = HashSet::new();
        seen.insert(hrrr_member.family);
        let om_members = open_meteo_consensus_to_members(
            &report.consensus,
            (cr.transmittance_p50 * 100.0) as f32,
            lead_hours_f32,
            &seen,
        );
        all_members.extend(om_members);
        merge_members_into_consensus(&mut report.consensus, &[hrrr_member]);

        let metar_lead_hours = metar_lead_hours_from_obs(valid_utc, report.metar.as_ref());
        let metar_w = report
            .metar
            .as_ref()
            .map(|m| metar_fusion_weight(metar_lead_hours, m.obs_age_minutes, m.fusion_eligible))
            .unwrap_or(0.0);
        let goes_obs_opt = report
            .goes_nowcast
            .as_ref()
            .filter(|g| g.fusion_weight > 0.05)
            .map(|g| {
                let sigma = (28.0 * (1.0 - g.fusion_weight as f64 * 0.72)).clamp(8.0, 28.0);
                (g.gate_transmittance_pct as f64, sigma)
            });
        let metar_obs_opt = report
            .metar
            .as_ref()
            .filter(|_| metar_w > 0.05)
            .map(|m| {
                let sigma = (24.0 * (1.0 - metar_w as f64 * 0.65)).clamp(8.0, 24.0);
                (m.sky_cover_pct as f64, sigma)
            });
        if let Some(new_cd) = evaluate_consensus_ensemble(
            &all_members,
            report.lat,
            report.lon,
            report.target_elev_m,
            lead_hours_f32 as f64,
            goes_obs_opt,
            metar_obs_opt,
            report.raob.is_some(),
        ) {
            report.consensus_diagnostics = Some(new_cd);
        }

        let h_idx = report.local_hour.min(report.hourly.len().saturating_sub(1));
        let is_coastal = is_coastal_marine_zone(report.lat, report.lon, report.target_elev_m);
        let inversion_top_m = estimate_inversion_top_m(
            report.raob.as_ref(),
            &report.surface,
            report.target_elev_m,
            is_coastal,
        );
        let terrain_horizon_el_deg =
            sample_horizon_ring(&report.terrain_horizon_ring_deg, report.sun_azimuth_deg);
        let terrain_disk_fraction = terrain_horizon_el_deg.map(|hor_el| {
            terrain_disk_visibility_from_horizon(report.sun_elevation_deg as f32, hor_el)
        });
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
            inversion_top_m,
            is_coastal,
            consensus_diag: report.consensus_diagnostics.as_ref(),
            sun_el_deg: Some(report.sun_elevation_deg),
            lead_hours: Some(lead_hours_f32),
            has_raob_anchor: report.raob.is_some(),
            is_moist_capping_inversion: report
                .raob
                .as_ref()
                .is_some_and(|r| r.is_moist_capping_inversion),
            terrain_horizon_el_deg,
            terrain_disk_fraction,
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

/// Fuses official NOAA NWS numeric `forecastGridData` (NDFD), `forecastHourly`, and 12-hour
/// `periods` into the 24-hour local series symmetrically (eliminating text wet-ratchet double-fusion
/// when numeric NDFD succeeded, DST offset drift, and overnight period mismatch).
pub fn fuse_nws_into_hourly(
    hourly: &mut [HourlySurfacePoint],
    nws: &NwsForecastSummary,
    target_elev_m: f64,
) {
    let default_offset_sec: Option<i64> = nws
        .hourly_periods
        .first()
        .map(|h| h.start_time_iso.as_str())
        .or_else(|| nws.periods.first().map(|p| p.start_time_iso.as_str()))
        .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
        .map(|dt| dt.offset().local_minus_utc() as i64);

    for pt in hourly.iter_mut() {
        let prefix = pt.time_iso.get(0..13).unwrap_or("");
        let date_part = pt.time_iso.get(0..10).unwrap_or("");
        let hour_u: u32 = pt
            .time_iso
            .get(11..13)
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let is_day = (6..18).contains(&hour_u);

        // DST-accurate per-hour UTC offset: prefer the exact matching NWS hourly period's offset
        // before falling back to the first period (handles spring-forward / fall-back nights!).
        let hour_offset_sec = nws
            .hourly_periods
            .iter()
            .find(|h| !prefix.is_empty() && h.start_time_iso.starts_with(prefix))
            .and_then(|h| DateTime::parse_from_rfc3339(&h.start_time_iso).ok())
            .map(|dt| dt.offset().local_minus_utc() as i64)
            .or_else(|| {
                nws.periods
                    .iter()
                    .find(|p| !date_part.is_empty() && p.start_time_iso.starts_with(date_part))
                    .and_then(|p| DateTime::parse_from_rfc3339(&p.start_time_iso).ok())
                    .map(|dt| dt.offset().local_minus_utc() as i64)
            })
            .or(default_offset_sec);

        let utc_hour_key = hour_offset_sec.and_then(|off_s| {
            let nd = NaiveDate::parse_from_str(date_part, "%Y-%m-%d").ok()?;
            let local_dt = nd.and_hms_opt(hour_u.min(23), 0, 0)?;
            let utc_dt = Utc.from_utc_datetime(&local_dt) - chrono::Duration::seconds(off_s);
            Some(utc_dt.format("%Y-%m-%dT%H").to_string())
        });

        // 0) Apply symmetric numeric NDFD `grid_hourly` first when available
        let mut applied_numeric_grid = false;
        let mut applied_numeric_qpf = false;
        if let Some(ref ukey) = utc_hour_key {
            if let Some(gh) = nws.grid_hourly.iter().find(|g| g.valid_utc_hour == *ukey) {
                applied_numeric_grid = true;
                if let Some(sky) = gh.sky_cover_pct {
                    let sky_f = (sky as f64).clamp(0.0, 100.0);
                    pt.cloud_total_pct = 0.50 * pt.cloud_total_pct + 0.50 * sky_f;
                    if pt.cloud_total_pct < 25.0 && sky_f < 25.0 {
                        pt.cloud_low_pct = pt.cloud_low_pct.min(sky_f + 15.0);
                        pt.cloud_mid_pct = pt.cloud_mid_pct.min(sky_f + 20.0);
                    }
                }
                if let Some(pop) = gh.pop_pct {
                    let pop_f = (pop as f64).clamp(0.0, 100.0);
                    pt.precip_prob_pct = if pop_f >= 50.0 {
                        pt.precip_prob_pct.max(pop_f)
                    } else {
                        0.45 * pt.precip_prob_pct + 0.55 * pop_f
                    };
                }
                if let Some(qpf) = gh.qpf_mm_hr {
                    let qpf_f = (qpf as f64).max(0.0);
                    pt.precip_mm_hr = 0.45 * pt.precip_mm_hr + 0.55 * qpf_f;
                    applied_numeric_qpf = true;
                }
                if let Some(sn) = gh.snow_cm_hr {
                    let sn_f = (sn as f64).max(0.0);
                    pt.snowfall_cm_hr = 0.45 * pt.snowfall_cm_hr + 0.55 * sn_f;
                    applied_numeric_qpf = true;
                }
                if let Some(g_kmh) = gh.wind_gust_kmh {
                    if g_kmh > 1.0 {
                        pt.wind_gust_kmh = 0.50 * pt.wind_gust_kmh + 0.50 * g_kmh as f64;
                    }
                }
                if let Some(vis_m) = gh.visibility_m {
                    if vis_m > 50.0 {
                        pt.visibility_m = 0.50 * pt.visibility_m + 0.50 * vis_m as f64;
                    }
                }
            }
        }

        // 1) Prefer exact hourly match from NWS `forecastHourly`
        let (matched_pop, matched_fc, matched_temp_f, matched_wind_mph, matched_gust_mph, is_hourly_match) =
            if let Some(hp) = nws
                .hourly_periods
                .iter()
                .find(|h| !prefix.is_empty() && h.start_time_iso.starts_with(prefix))
            {
                (
                    hp.precip_prob_pct,
                    Some(hp.short_forecast.as_str()),
                    Some(hp.temperature_f),
                    Some(hp.wind_speed_mph),
                    hp.wind_gust_mph,
                    true,
                )
            } else {
                let period_date = if hour_u < 6 {
                    NaiveDate::parse_from_str(date_part, "%Y-%m-%d")
                        .ok()
                        .and_then(|d| d.pred_opt())
                        .map(|d| d.format("%Y-%m-%d").to_string())
                        .unwrap_or_else(|| date_part.to_string())
                } else {
                    date_part.to_string()
                };
                if let Some(p) = nws.periods.iter().find(|p| {
                    !period_date.is_empty()
                        && p.start_time_iso.starts_with(&period_date)
                        && p.is_daytime == is_day
                }) {
                    let temp_ok = (is_day && (11..=16).contains(&hour_u))
                        || (!is_day && (2..=6).contains(&hour_u));
                    (
                        p.precip_prob_pct,
                        Some(p.short_forecast.as_str()),
                        if temp_ok { Some(p.temperature_f) } else { None },
                        None,
                        None,
                        false,
                    )
                } else {
                    (None, None, None, None, None, false)
                }
            };

        if let Some(pop) = matched_pop {
            if !applied_numeric_grid {
                pt.precip_prob_pct = if pop >= 50.0 {
                    pt.precip_prob_pct.max(pop)
                } else if is_hourly_match {
                    0.45 * pt.precip_prob_pct + 0.55 * pop
                } else {
                    pt.precip_prob_pct.max(pop * 0.75)
                };
            }
        }
        if let Some(tf) = matched_temp_f {
            let nws_c = (tf - 32.0) * 5.0 / 9.0;
            pt.temp_c = 0.45 * pt.temp_c + 0.55 * nws_c;
        }
        if let Some(wmph) = matched_wind_mph {
            if wmph > 0.5 {
                pt.wind_speed_kmh = 0.50 * pt.wind_speed_kmh + 0.50 * (wmph * 1.60934);
            }
        }
        if let Some(gmph) = matched_gust_mph {
            if gmph > 0.5 {
                pt.wind_gust_kmh = pt.wind_gust_kmh.max(gmph * 1.60934);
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
        let nws_clear = (fc_low.contains("sunny") || fc_low.contains("clear"))
            && !fc_low.contains("partly")
            && !fc_low.contains("mostly cloudy");

        if (nws_storm || nws_snow || nws_rain) && nws_pop >= 40.0 {
            let heavy = fc_low.contains("heavy");
            let likely = nws_pop >= 55.0
                || fc_low.contains("likely")
                || (!fc_low.contains("slight") && !fc_low.contains("chance"));

            if !applied_numeric_grid {
                pt.cloud_total_pct = pt.cloud_total_pct.max(if likely { 92.0 } else { 80.0 });
                pt.cloud_low_pct = pt.cloud_low_pct.max(if likely { 74.0 } else { 54.0 });
                pt.cloud_mid_pct = pt.cloud_mid_pct.max(if likely { 84.0 } else { 66.0 });
            }

            if nws_storm {
                pt.weather_code = 95;
                if !applied_numeric_qpf {
                    pt.precip_mm_hr = pt.precip_mm_hr.max(if heavy { 5.0 } else { 2.2 });
                    pt.rain_mm_hr = pt.rain_mm_hr.max(pt.precip_mm_hr);
                }
            } else if nws_snow
                && (!nws_rain || pt.temp_c <= 1.2 || target_elev_m >= pt.freezing_level_m - 120.0)
            {
                if pt.weather_code < 71 {
                    pt.weather_code = if heavy { 75 } else { 73 };
                }
                if likely && !applied_numeric_qpf {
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
                if likely && !applied_numeric_qpf {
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
        } else if !applied_numeric_grid && nws_clear && is_hourly_match && nws_pop <= 15.0 {
            pt.cloud_total_pct = 0.55 * pt.cloud_total_pct + 0.45 * 12.0;
        } else if !applied_numeric_grid && nws_overcast && !fc_low.contains("partly") {
            pt.cloud_total_pct = pt.cloud_total_pct.max(82.0);
            pt.cloud_mid_pct = pt.cloud_mid_pct.max(68.0);
            if pt.weather_code < 3 {
                pt.weather_code = 3;
            }
        }

        if nws_fog && !applied_numeric_grid {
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
                wind_gust_mph: None,
                wind_direction: "S".into(),
                short_forecast: "Light Rain Likely".into(),
            }],
            grid_hourly: vec![],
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
                ..Default::default()
            },
        )];
        assert!(windows[0].light_score >= 70);
        fuse_nws_into_light_windows(&mut windows, &nws);
        assert!(windows[0].is_bust);
        assert!(windows[0].light_score <= 22);
        assert!(windows[0].phenomenon.contains("Rain"));
    }

    #[test]
    fn test_full_24h_scrubbing_preserves_corridor_gates_aod_and_center_parity() {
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
        gate_pcts[8] = 14.0;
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
        let valid_utc = Utc
            .with_ymd_and_hms(2026, 12, 4, 0, 0, 0)
            .unwrap();
        let sp = solar_position(37.7459, -119.5332, valid_utc);
        let lead_h = ((valid_utc - Utc::now()).num_minutes() as f32 / 60.0).max(0.0);
        let verdict = synthesize_verdict_full(
            &surface,
            2690.0,
            None,
            None,
            &consensus,
            None,
            None,
            None,
            None,
            None,
            &SynthesisExtras {
                hourly_gate_trans_pct: Some(gate_pcts[16]),
                sun_el_deg: Some(sp.apparent_elevation_deg),
                lead_hours: Some(lead_h),
                ..Default::default()
            },
        );

        let report = WeatherReport {
            lat: 37.7459,
            lon: -119.5332,
            target_elev_m: 2690.0,
            date_str: "2026-12-03".into(),
            local_hour: 16,
            utc_offset_seconds: -28800,
            sun_azimuth_deg: sp.azimuth_deg,
            sun_elevation_deg: sp.apparent_elevation_deg,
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
            hourly_sunrise_gate_trans_pct: Vec::new(),
            hourly_sunset_gate_trans_pct: Vec::new(),
            hourly_corridor_blocker_km: blockers,
            raob: None,
            consensus_diagnostics: None,
            source_attributions: Vec::new(),
            terrain_horizon_ring_deg: Vec::new(),
            orographic_adjustment: None,
            verdict,
        };

        // Exact parity at center hour!
        let (_, v_center) = report.verdict_for_hour(16);
        assert_eq!(
            v_center.light_quality_score, report.verdict.light_quality_score,
            "verdict_for_hour(local_hour) must match report.verdict exactly!"
        );
        assert!(
            v_center.light_archetypes.is_some(),
            "ActionableVerdict must populate light_archetypes"
        );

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

        let (_, v_smoke) = report.verdict_for_hour_with_sat(17, false);
        assert!(
            v_smoke.visual_state.aod_550 >= 1.0,
            "Expected real hourly AOD 1.10, got {:.2}",
            v_smoke.visual_state.aod_550
        );
        assert!(v_smoke.light_quality_score + 15 < v_open.light_quality_score);

        // Attach a steep 22 deg western mountain wall and confirm 24h scrub reacts dynamically!
        let mut coupled = report.clone();
        let mut ring = vec![0.0_f32; 360];
        for az in 200..280 {
            ring[az] = 22.0;
        }
        coupled.attach_terrain_horizon_ring(ring);
        let (_, v_shadowed) = coupled.verdict_for_hour_with_sat(16, false);
        assert!(
            v_shadowed
                .why_score
                .primary_driver
                .contains("local ridge shadow"),
            "Expected local ridge shadow in primary_driver, got '{}'",
            v_shadowed.why_score.primary_driver
        );
        assert_eq!(coupled.hourly_archetype_strip(false).len(), 24);
    }

    #[test]
    fn test_open_meteo_gem_maps_to_eccc_gem_global_without_hrdps_collision() {
        let cons = ModelConsensus {
            model_names: vec!["ECCC GEM".into(), "ECMWF IFS".into()],
            cloud_low_pcts: vec![20.0, 25.0],
            cloud_mid_pcts: vec![30.0, 35.0],
            cloud_high_pcts: vec![40.0, 45.0],
            cloud_total_pcts: vec![40.0, 45.0],
            precip_mm_vals: vec![0.0, 0.0],
            spread_cloud_pct: 5.0,
            ..Default::default()
        };
        let mut seen = HashSet::new();
        seen.insert(ModelFamily::EcccHrdps);
        let members = open_meteo_consensus_to_members(&cons, 75.0, 48.0, &seen);
        assert!(
            members.iter().any(|m| m.family == ModelFamily::EcccGemGlobal),
            "Open-Meteo ECCC GEM must map to EcccGemGlobal and not collide with EcccHrdps"
        );
    }
}
