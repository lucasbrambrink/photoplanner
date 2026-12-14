//! Actionable photographer forecast synthesizer, inclement weather classifier,
//! compact icon-pill strip builder, and 3D `WeatherVisualState` adapter.
//!
//! Delivers NWS-style clarity ("happy middle ground"):
//! - One decisive headline + High/Medium/Low confidence badge + compact icon strip.
//! - Prominent Rain / Snow / Wind / Thunderstorm / Fog inclement weather badges.
//! - Plain-English "Boom-or-bust" swing warning ONLY when `p90 - p10 >= 32 pp`.
//! - Full `p10 / p50 / p90` & model consensus retained cleanly for the expandable drawer.

use crate::air_quality::SmokeRegime;
use crate::goes::GoesNowcastReport;
use crate::metar::{metar_fusion_weight, MetarObservation};
use crate::nws::NwsForecastSummary;
use crate::open_meteo::{HourlySurfacePoint, ModelConsensus};
use pp_raycast::{CorridorRayResult, SkyDomeFireReport};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConfidenceTier {
    High,
    Medium,
    Low,
}

impl ConfidenceTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::High => "High Confidence",
            Self::Medium => "Med Confidence",
            Self::Low => "Low Confidence",
        }
    }
    pub fn short_label(self) -> &'static str {
        match self {
            Self::High => "High Conf",
            Self::Medium => "Med Conf",
            Self::Low => "Uncertain",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HazardSeverity {
    Info,
    Advisory,
    Warning,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HazardBadge {
    pub icon: String,
    pub short_label: String,
    pub detail: String,
    pub severity: HazardSeverity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrecipKind {
    None,
    Drizzle,
    Rain,
    HeavyRain,
    MixedSnowRain,
    Snow,
    HeavySnow,
    Thunderstorm,
}

/// Real-time atmospheric & precipitation state driving the 3D `wgpu` shaders
/// (rain streaks, falling snow, glossy wet granite, elevation snowpack, fog sea, storm darkening).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WeatherVisualState {
    pub precip_kind: PrecipKind,
    /// `[0.0 ..= 1.0]` 3D rain particle & wet-rock intensity
    pub rain_intensity: f32,
    /// `[0.0 ..= 1.0]` 3D snow particle intensity
    pub snow_intensity: f32,
    /// Freezing / snow elevation in meters ASL
    pub snow_line_m: f32,
    /// `[0.0 ..= 1.0]` ground wetness darkening & specular sheen
    pub surface_wetness: f32,
    /// `[0.0 ..= 1.0]` alpine snow accumulation boost above `snow_line_m`
    pub snow_cover_factor: f32,
    /// `[0.0 ..= 1.0]` low/mid/high cloud coverage
    pub cloud_low: f32,
    pub cloud_mid: f32,
    pub cloud_high: f32,
    /// Physical primary cloud deck base & top altitudes in meters ASL (LCL / nimbostratus ceiling)
    #[serde(default = "default_cloud_base_m")]
    pub cloud_base_m: f32,
    #[serde(default = "default_cloud_top_m")]
    pub cloud_top_m: f32,
    /// Valley/marine fog deck parameters (meters ASL)
    pub fog_base_m: f32,
    pub fog_top_m: f32,
    pub fog_density: f32,
    /// Surface wind vector in ENU m/s (drives rain/snow slant & tree sway)
    pub wind_east_ms: f32,
    pub wind_north_ms: f32,
    /// Aerosol optical depth at 550 nm (controls aerial perspective haze)
    pub aod_550: f32,
    /// Direct solar transmittance `[0.0 ..= 1.0]` from `pp-raycast`
    pub direct_transmittance: f32,
    /// Storm sky darkening `[0.0 ..= 1.0]`
    pub storm_darkening: f32,
    /// Warm alpenglow/reddening RGB tint `[r, g, b]`
    pub sun_beam_rgb: [f32; 3],
    /// Sky-dome overhead/horizon fire glow `[0.0 ..= 1.0]`
    pub sky_fire_intensity: f32,
}

fn default_cloud_base_m() -> f32 {
    2400.0
}

fn default_cloud_top_m() -> f32 {
    5800.0
}

impl Default for WeatherVisualState {
    fn default() -> Self {
        Self {
            precip_kind: PrecipKind::None,
            rain_intensity: 0.0,
            snow_intensity: 0.0,
            snow_line_m: 3100.0,
            surface_wetness: 0.0,
            snow_cover_factor: 0.18,
            cloud_low: 0.15,
            cloud_mid: 0.20,
            cloud_high: 0.30,
            cloud_base_m: 2800.0,
            cloud_top_m: 6200.0,
            fog_base_m: 100.0,
            fog_top_m: 450.0,
            fog_density: 0.0,
            wind_east_ms: 3.5,
            wind_north_ms: 1.0,
            aod_550: 0.08,
            direct_transmittance: 0.78,
            storm_darkening: 0.0,
            sun_beam_rgb: [1.0, 0.72, 0.36],
            sky_fire_intensity: 0.55,
        }
    }
}

/// Five-tier photographic light quality grade answering:
/// "Will it be a Dud, Fair, Good, Great, or Spectacular lighting window?"
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SunsetQualityGrade {
    Dud,
    #[default]
    Fair,
    Good,
    Great,
    Spectacular,
}

impl SunsetQualityGrade {
    pub fn label(self) -> &'static str {
        match self {
            Self::Dud => "Dud / Bust",
            Self::Fair => "Fair",
            Self::Good => "Good",
            Self::Great => "Great",
            Self::Spectacular => "Spectacular",
        }
    }
}

/// Diurnal lighting regime used to select appropriate photographic scoring & headlines
/// (so noon isn't graded as sunset fire and midnight isn't told to "stay 15m past sunset").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum LightPhaseMode {
    SunriseGolden,
    #[default]
    SunsetGolden,
    DaytimeLight,
    NightAstro,
}

impl LightPhaseMode {
    /// Classifies the active photographic lighting regime from solar elevation (`deg`) and local hour.
    pub fn classify(sun_el_deg: f64, local_hour: u32) -> Self {
        if sun_el_deg < -6.0 {
            Self::NightAstro
        } else if sun_el_deg > 14.0 {
            Self::DaytimeLight
        } else if local_hour < 12 {
            Self::SunriseGolden
        } else {
            Self::SunsetGolden
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::SunriseGolden => "Sunrise / Golden Hour",
            Self::SunsetGolden => "Sunset / Golden Hour",
            Self::DaytimeLight => "Daytime Light",
            Self::NightAstro => "Night / Astro",
        }
    }

    pub fn is_golden_hour(self) -> bool {
        matches!(self, Self::SunriseGolden | Self::SunsetGolden)
    }
}

/// Selectable probabilistic forecast quantile for 3D scene rendering (`p50` Best Estimate by default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ForecastQuantile {
    /// 10th-percentile light outcome (pessimistic: heavier stratus/precip, tighter horizon gate)
    P10,
    /// 50th-percentile expected continuous physical blend across all models & uncertainties (Default)
    #[default]
    P50,
    /// 90th-percentile light outcome (optimistic: cleaner horizon gate, elevated cirrus canvas)
    P90,
}

impl ForecastQuantile {
    pub fn short_label(self) -> &'static str {
        match self {
            Self::P10 => "p10",
            Self::P50 => "p50",
            Self::P90 => "p90",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::P10 => "p10 Conservative (heavier clouds/precip)",
            Self::P50 => "p50 Best Estimate (expected joint conditions)",
            Self::P90 => "p90 Optimistic (clearer horizon gate / fire)",
        }
    }
}

/// Diagnostic delta comparing live GOES satellite fusion against the raw 4-model NWP baseline.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SatelliteFusionDelta {
    pub satellite_label: String,
    pub scan_age_minutes: u32,
    pub lead_hours: f32,
    pub fusion_weight: f32,
    pub raw_model_p50_score: u8,
    pub fused_p50_score: u8,
    pub score_delta: i16,
    pub gate_trans_sat_pct: f32,
    pub callout: String,
}

/// Diagnostic delta comparing live NOAA METAR/ASOS surface sensor fusion against NWP baseline.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MetarFusionDelta {
    pub station_id: String,
    pub distance_km: f32,
    pub obs_age_min: u32,
    pub fusion_weight: f32,
    pub measured_summary: String,
    pub score_delta: i16,
    pub callout: String,
}

/// Explainable 3-factor decomposition ("Why This Score?") + per-model vote breakdown.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WhyThisScore {
    /// Horizon light-gate transmittance (`0..=100%`)
    pub horizon_gate_pct: u8,
    /// Overhead high/mid cloud canvas quality (`0..=100%`)
    pub cloud_canvas_pct: u8,
    /// Atmospheric optical clarity (`0..=100%`, from AOD/PM2.5/RH)
    pub clarity_pct: u8,
    /// Single concise causal explanation of the score
    pub primary_driver: String,
    /// Individual NWP model sunset/sunrise quality votes: e.g. `[("HRRR", 78), ("ECMWF", 72), ...]`
    pub model_votes: Vec<(String, u8)>,
    /// Optional smoke/haze regime badge (`"Golden Smoke"`, `"Hazy"`, `"Heavy Smoke"`)
    pub smoke_badge: Option<String>,
}

/// Optional real-time sensor & 24h corridor inputs for `synthesize_verdict_full`.
#[derive(Debug, Clone, Default)]
pub struct SynthesisExtras<'a> {
    pub goes: Option<&'a GoesNowcastReport>,
    pub metar: Option<&'a MetarObservation>,
    /// Absolute hours between now and target forecast hour (`0.0` = live nowcast; `> 3.5` disables METAR fusion)
    pub metar_lead_hours: f32,
    /// Lightweight 24h 1..365 km horizon-gate transmittance (`0..100%`) when full raycast LUT isn't available
    pub hourly_gate_trans_pct: Option<f32>,
    /// Primary blocking cloud-wall distance (`km`) along solar corridor for this hour
    pub corridor_blocker_km: Option<f32>,
    /// Optional HRRR 3 km `SNOD` ground snow depth (meters)
    pub hrrr_snow_depth_m: Option<f64>,
    /// Optional sounding/HRRR/RAOB marine or valley inversion top ASL (meters)
    pub inversion_top_m: Option<f64>,
    /// Whether target sits in a coastal marine-stratus zone (for OOS calibration)
    pub is_coastal: bool,
    /// Optional Phase-2 multi-source consensus diagnostics (single-pass calibrated ensemble + bimodal split)
    pub consensus_diag: Option<&'a crate::consensus::ConsensusDiagnostics>,
    /// Optional true solar elevation angle (`deg`) for phase-aware Daytime / Golden / NightAstro scoring
    pub sun_el_deg: Option<f64>,
    /// Optional true forecast lead time (`hours` from now) for conformal spread & inversion clearance
    pub lead_hours: Option<f32>,
    /// True when a real RAOB radiosonde sounding anchored the inversion top
    pub has_raob_anchor: bool,
    /// True when the detected inversion has verified moist stratus below + dry air above (cloud-sea cap)
    pub is_moist_capping_inversion: bool,
    /// Optional 3D DEM terrain horizon elevation angle (`deg`) at this hour's solar azimuth
    pub terrain_horizon_el_deg: Option<f32>,
    /// Optional smooth visible fraction `[0.0 ..= 1.0]` of the solar disk above local 3D ridges
    pub terrain_disk_fraction: Option<f32>,
}

/// True continuous multi-model `p10 / p50 / p90` joint probabilistic forecast distribution.
/// Rather than snapping to discrete weather archetypes, each quantile synthesizes a physically
/// self-consistent combination of cloud layers, horizon gate transmittance, precip phase, and fog.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProbabilisticForecast {
    /// Sunset / Sunrise quality score distribution `[p10, p50, p90]` (`0..=100`)
    pub quality_p10: u8,
    pub quality_p50: u8,
    pub quality_p90: u8,
    /// Multi-model layer cloud distributions `[p10_optimistic, p50_expected, p90_heavy]` in `%`
    pub cloud_low_p10_50_90: [f32; 3],
    pub cloud_mid_p10_50_90: [f32; 3],
    pub cloud_high_p10_50_90: [f32; 3],
    /// Precip rate distribution `[p10_dry, p50_expected, p90_wet]` in `mm/hr`
    pub precip_mm_p10_50_90: [f32; 3],
    /// Horizon light-gate transmittance `[p10_blocked, p50_expected, p90_open]` in `%`
    pub gate_trans_p10_50_90: [f32; 3],
    /// Consensus agreement (`0..100%`) across NWP ensemble (HRRR/Best, ECMWF IFS, NOAA GFS, DWD ICON)
    pub model_agreement_pct: f32,
    /// Human-readable explanation of the primary driver of uncertainty (or model consensus)
    pub uncertainty_driver: String,
    /// Present when live GOES-18/GOES-19 satellite nowcasting was fused (`0–4.5 hr` lead window)
    #[serde(default)]
    pub satellite_delta: Option<SatelliteFusionDelta>,
    /// Present when live NOAA METAR/ASOS surface observation was fused (`0–3.5 hr` lead window)
    #[serde(default)]
    pub metar_delta: Option<MetarFusionDelta>,
    /// Continuous 3D visual state for each quantile (`p50` is the default best-estimate render!)
    pub visual_p10: WeatherVisualState,
    pub visual_p50: WeatherVisualState,
    pub visual_p90: WeatherVisualState,
}

/// Decisive, scannable photographer forecast summary (NWS clarity + continuous `p10/p50/p90` distribution).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionableVerdict {
    /// Short icon glyph (`🌅`, `🔥`, `☁`, `🌧`, `❄`, `⚡`, `🌫`, `☀`, `✨`)
    pub icon: String,
    /// Decisive 2–4 word call (e.g. `"Golden Alpenglow"`, `"Inclement Rain"`, `"Clearing Storm Fire"`)
    pub headline: String,
    /// One-sentence actionable photographer guidance
    pub brief_line: String,
    /// Compact conditions pill string (e.g. `"☁ 87% · 37°F · 9 mph W"`)
    pub conditions_pill: String,
    /// High / Medium / Low confidence
    pub confidence: ConfidenceTier,
    /// Present ONLY when forecast spread (`p90 - p10`) is wide or models show a bimodal regime split
    pub swing_warning: Option<String>,
    /// Prominent inclement weather & safety badges (rain, snow line, wind gusts, storms, NWS alerts)
    pub hazards: Vec<HazardBadge>,
    /// Underlying quantiles kept cleanly for the expandable "Forecast Spread" drawer
    pub light_p10_pct: f64,
    pub light_p50_pct: f64,
    pub light_p90_pct: f64,
    /// Explicit photographic quality score `0..=100`
    #[serde(default)]
    pub light_quality_score: u8,
    /// Explicit grade (`Dud`, `Fair`, `Good`, `Great`, `Spectacular`)
    #[serde(default)]
    pub light_quality_grade: SunsetQualityGrade,
    /// Plain-English explanation of WHY it will be a Dud / Good / Great / Spectacular window
    #[serde(default)]
    pub light_quality_summary: String,
    /// Active lighting phase (`SunriseGolden`, `SunsetGolden`, `DaytimeLight`, `NightAstro`)
    #[serde(default)]
    pub light_phase_mode: LightPhaseMode,
    /// Structured bimodal regime split when models diverge into two distinct regimes (open burn vs cloud wall)
    #[serde(default)]
    pub bimodal_split: Option<crate::consensus::BimodalRegimeSplit>,
    /// Explainable 3-factor decomposition (Gate · Canvas · Clarity) + per-model votes
    #[serde(default)]
    pub why_score: WhyThisScore,
    /// Physical cloud-scattered diffuse light fraction `[0..100%]` (0% = razor shadows, 98% = shadowless snow/overcast)
    #[serde(default)]
    pub diffuse_fraction_pct: f32,
    /// Sky-dome fire peak summary (if evaluated)
    pub best_sky_fire_label: Option<String>,
    pub best_sky_fire_score: f64,
    /// Plain-English NWS forecast excerpt (if available in US)
    pub nws_excerpt: Option<String>,
    /// Full continuous `p10 / p50 / p90` multi-model probabilistic distribution & visual states
    #[serde(default)]
    pub probabilistic: ProbabilisticForecast,
    /// Probabilistic 7-archetype photographic light distribution (strictly sums to 100%)
    #[serde(default)]
    pub light_archetypes: Option<crate::archetypes::LightArchetypeProfile>,
    /// Default Best-Estimate (`p50`) visual state directly consumed by `pp-render`
    pub visual_state: WeatherVisualState,
}

impl ActionableVerdict {
    /// Returns the continuous physical `WeatherVisualState` for `P10`, `P50` (Best Estimate), or `P90`.
    pub fn visual_state_for_quantile(&self, q: ForecastQuantile) -> WeatherVisualState {
        match q {
            ForecastQuantile::P10 => self.probabilistic.visual_p10,
            ForecastQuantile::P50 => self.visual_state,
            ForecastQuantile::P90 => self.probabilistic.visual_p90,
        }
    }
}

pub fn wmo_weather_label(code: i32) -> (&'static str, &'static str, PrecipKind) {
    match code {
        0 => ("☀", "Clear", PrecipKind::None),
        1 | 2 => ("⛅", "Partly Cloudy", PrecipKind::None),
        3 => ("☁", "Overcast", PrecipKind::None),
        45 | 48 => ("🌫", "Fog", PrecipKind::None),
        51 | 53 | 55 | 56 | 57 => ("🌦", "Drizzle", PrecipKind::Drizzle),
        61 | 63 | 80 | 81 => ("🌧", "Rain", PrecipKind::Rain),
        65 | 66 | 67 | 82 => ("🌧", "Heavy Rain", PrecipKind::HeavyRain),
        71 | 73 | 77 | 85 => ("❄", "Snow", PrecipKind::Snow),
        75 | 86 => ("❄", "Heavy Snow", PrecipKind::HeavySnow),
        95 | 96 | 99 => ("⚡", "Thunderstorm", PrecipKind::Thunderstorm),
        _ => ("☁", "Cloudy", PrecipKind::None),
    }
}

pub fn compass_dir(deg: f64) -> &'static str {
    const DIRS: [&str; 8] = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
    let idx = (((deg.rem_euclid(360.0)) + 22.5) / 45.0).floor() as usize % 8;
    DIRS[idx]
}

#[allow(clippy::too_many_arguments)]
pub fn synthesize_verdict(
    surface: &HourlySurfacePoint,
    target_elev_m: f64,
    corridor: Option<&CorridorRayResult>,
    sky_dome: Option<&SkyDomeFireReport>,
    consensus: &ModelConsensus,
    nws: Option<&NwsForecastSummary>,
    hrrr_precip_mm_hr: Option<f64>,
    hrrr_is_snow: Option<bool>,
    hrrr_gust_kmh: Option<f64>,
    hrrr_aod: Option<f64>,
) -> ActionableVerdict {
    synthesize_verdict_with_satellite(
        surface,
        target_elev_m,
        corridor,
        sky_dome,
        consensus,
        nws,
        hrrr_precip_mm_hr,
        hrrr_is_snow,
        hrrr_gust_kmh,
        hrrr_aod,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn synthesize_verdict_with_satellite(
    surface: &HourlySurfacePoint,
    target_elev_m: f64,
    corridor: Option<&CorridorRayResult>,
    sky_dome: Option<&SkyDomeFireReport>,
    consensus: &ModelConsensus,
    nws: Option<&NwsForecastSummary>,
    hrrr_precip_mm_hr: Option<f64>,
    hrrr_is_snow: Option<bool>,
    hrrr_gust_kmh: Option<f64>,
    hrrr_aod: Option<f64>,
    goes: Option<&GoesNowcastReport>,
) -> ActionableVerdict {
    let extras = SynthesisExtras {
        goes,
        ..Default::default()
    };
    synthesize_verdict_full(
        surface,
        target_elev_m,
        corridor,
        sky_dome,
        consensus,
        nws,
        hrrr_precip_mm_hr,
        hrrr_is_snow,
        hrrr_gust_kmh,
        hrrr_aod,
        &extras,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn synthesize_verdict_full(
    surface: &HourlySurfacePoint,
    target_elev_m: f64,
    corridor: Option<&CorridorRayResult>,
    sky_dome: Option<&SkyDomeFireReport>,
    consensus: &ModelConsensus,
    nws: Option<&NwsForecastSummary>,
    hrrr_precip_mm_hr: Option<f64>,
    hrrr_is_snow: Option<bool>,
    hrrr_gust_kmh: Option<f64>,
    hrrr_aod: Option<f64>,
    extras: &SynthesisExtras<'_>,
) -> ActionableVerdict {
    // Resolve true forecast lead time & active diurnal lighting regime
    let true_lead_h = extras
        .lead_hours
        .unwrap_or_else(|| extras.metar_lead_hours.max(3.0))
        .clamp(0.0, 240.0);
    let target_date_prefix = surface.time_iso.get(0..10).unwrap_or("");
    let target_hour: u32 = surface
        .time_iso
        .get(11..13)
        .and_then(|s| s.parse().ok())
        .unwrap_or(17);
    let resolved_sun_el = extras
        .sun_el_deg
        .or_else(|| corridor.map(|c| c.sun_elevation_deg));
    let light_phase_mode = resolved_sun_el
        .map(|el| LightPhaseMode::classify(el, target_hour))
        .unwrap_or(LightPhaseMode::SunsetGolden);
    let terrain_disk_frac = extras
        .terrain_disk_fraction
        .or_else(|| {
            extras.terrain_horizon_el_deg.and_then(|hor_el| {
                resolved_sun_el.map(|sun_el| {
                    crate::archetypes::terrain_disk_visibility_from_horizon(sun_el as f32, hor_el)
                })
            })
        })
        .unwrap_or(1.0)
        .clamp(0.0, 1.0);

    // Inversion-aware summit cloud-sea breakout: compute ONCE using true lead time & RAOB anchor
    // and propagate consistently across METAR exclusion, fog, quality score, and hazards!
    let above_inversion = extras
        .inversion_top_m
        .map(|inv| {
            crate::calibration::calibrate_inversion_clearance_pct(
                target_elev_m,
                inv,
                true_lead_h as f64,
                extras.has_raob_anchor,
            )
            .0 >= 72.0
        })
        .unwrap_or(false);

    // Exclude valley METAR stations sitting BELOW a verified inversion lid from contaminating
    // a clear summit rising above a marine/valley cloud sea!
    let effective_metar = extras.metar.filter(|m| {
        if above_inversion {
            if let Some(inv) = extras.inversion_top_m {
                if (m.station_elev_m as f64) <= inv + 80.0 && target_elev_m > inv + 120.0 {
                    return false;
                }
            }
        }
        true
    });

    // Active METAR fusion weight (0..0.65)
    let active_metar_w = effective_metar
        .map(|m| metar_fusion_weight(extras.metar_lead_hours, m.obs_age_minutes, m.fusion_eligible))
        .unwrap_or(0.0);

    // Build working surface meteorology fused with live METAR T/Td/sustained wind/gusts/precip/thunder
    let mut eff_surface = surface.clone();
    let mut metar_thunder = false;
    if active_metar_w > 0.05 {
        if let Some(m) = effective_metar {
            let mw = active_metar_w as f64;
            if let Some(mt) = m.temp_c {
                let lapse_adj = -(target_elev_m - m.station_elev_m as f64) * 0.0065;
                let obs_t = mt as f64 + lapse_adj;
                eff_surface.temp_c = eff_surface.temp_c * (1.0 - mw * 0.65) + obs_t * (mw * 0.65);
            }
            if let Some(mtd) = m.dewpoint_c {
                let lapse_adj = -(target_elev_m - m.station_elev_m as f64) * 0.0020;
                let obs_td = (mtd as f64 + lapse_adj).min(eff_surface.temp_c);
                eff_surface.dewpoint_c =
                    eff_surface.dewpoint_c * (1.0 - mw * 0.65) + obs_td * (mw * 0.65);
            }
            if let Some(ws_kt) = m.wind_speed_kt {
                let ws_kmh = ws_kt as f64 * 1.852;
                eff_surface.wind_speed_kmh =
                    eff_surface.wind_speed_kmh * (1.0 - mw * 0.50) + ws_kmh * (mw * 0.50);
            }
            if let Some(mg_kt) = m.wind_gust_kt {
                let mg_kmh = mg_kt as f64 * 1.852;
                eff_surface.wind_gust_kmh =
                    eff_surface.wind_gust_kmh * (1.0 - mw * 0.55) + mg_kmh * (mw * 0.55);
            }
            if m.is_thunderstorm && active_metar_w > 0.15 {
                metar_thunder = true;
            }
            if m.is_active_precip {
                let est_rate = if m.precip_mm_hr_est > 0.05 {
                    m.precip_mm_hr_est as f64
                } else {
                    0.85
                };
                eff_surface.precip_mm_hr =
                    eff_surface.precip_mm_hr.max(est_rate * (0.45 + 0.55 * mw));
                eff_surface.precip_prob_pct = eff_surface.precip_prob_pct.max(75.0 * mw);
            }
        }
    }

    let temp_f = eff_surface.temp_c * 1.8 + 32.0;
    let wind_mph = eff_surface.wind_speed_kmh * 0.621371;
    let gust_kmh = hrrr_gust_kmh
        .map(|g| g.max(eff_surface.wind_gust_kmh))
        .unwrap_or(eff_surface.wind_gust_kmh);
    let gust_mph = gust_kmh * 0.621371;
    let wind_dir = compass_dir(eff_surface.wind_dir_deg);

    let precip_mm = hrrr_precip_mm_hr
        .map(|p| 0.55 * p + 0.45 * eff_surface.precip_mm_hr)
        .unwrap_or(eff_surface.precip_mm_hr);
    let precip_in = precip_mm / 25.4;
    let snow_cm = eff_surface.snowfall_cm_hr;
    let ground_snow_m = eff_surface
        .snow_depth_m
        .max(extras.hrrr_snow_depth_m.unwrap_or(0.0))
        .clamp(0.0, 12.0) as f32;
    let snow_line_m = eff_surface.freezing_level_m.max(0.0);
    let snow_line_ft = snow_line_m * 3.28084;
    let is_snow_here = hrrr_is_snow.unwrap_or(false)
        || snow_cm >= 0.08
        || ((precip_mm >= 0.15 || eff_surface.precip_prob_pct >= 55.0)
            && (eff_surface.temp_c <= 1.0 || target_elev_m >= snow_line_m - 120.0));

    let (wmo_icon, _wmo_name, mut precip_kind) = wmo_weather_label(eff_surface.weather_code);
    if metar_thunder {
        precip_kind = PrecipKind::Thunderstorm;
    } else if precip_kind == PrecipKind::None
        && (precip_mm >= 0.15
            || eff_surface.precip_prob_pct >= 55.0
            || (active_metar_w > 0.15 && effective_metar.is_some_and(|m| m.is_active_precip)))
    {
        precip_kind = if is_snow_here {
            if snow_cm >= 1.5 || precip_mm >= 3.0 {
                PrecipKind::HeavySnow
            } else if eff_surface.temp_c > 0.3 {
                PrecipKind::MixedSnowRain
            } else {
                PrecipKind::Snow
            }
        } else if precip_mm >= 4.0 {
            PrecipKind::HeavyRain
        } else if precip_mm >= 0.5 || eff_surface.precip_prob_pct >= 60.0 {
            PrecipKind::Rain
        } else {
            PrecipKind::Drizzle
        };
    } else if is_snow_here
        && matches!(
            precip_kind,
            PrecipKind::Rain | PrecipKind::HeavyRain | PrecipKind::Drizzle
        )
    {
        precip_kind = if eff_surface.temp_c > 0.3 {
            PrecipKind::MixedSnowRain
        } else {
            PrecipKind::Snow
        };
    }

    // Light transmittance quantiles from `pp-raycast` (using true `transmittance_p50` median!),
    // or full-24h 16-station corridor gate, or local clouds.
    let beam_color_kelvin = corridor.map(|cr| cr.beam_color_kelvin);
    let chappuis_rose_index = corridor.map(|cr| cr.chappuis_rose_index).unwrap_or(0.0);
    let dominant_blocker = corridor.and_then(|cr| cr.dominant_blocker.as_ref());

    let (mut p10, mut p50, mut p90, beam_rgb) = if let Some(cr) = corridor {
        (
            (cr.transmittance_p10 * 100.0).clamp(0.0, 100.0),
            (cr.transmittance_p50 * 100.0).clamp(0.0, 100.0),
            (cr.transmittance_p90 * 100.0).clamp(0.0, 100.0),
            cr.expected_beam_rgb,
        )
    } else {
        let low_eff_for_gate = if above_inversion {
            eff_surface.cloud_low_pct * 0.15
        } else {
            eff_surface.cloud_low_pct
        };
        let layer_cloud = low_eff_for_gate * 0.78
            + eff_surface.cloud_mid_pct * 0.42
            + eff_surface.cloud_high_pct * 0.12;
        let has_layers = eff_surface.cloud_low_pct > 1.0
            || eff_surface.cloud_mid_pct > 1.0
            || eff_surface.cloud_high_pct > 1.0;
        let eff_cloud = if has_layers {
            layer_cloud.clamp(0.0, 100.0)
        } else {
            (eff_surface.cloud_total_pct * 0.85).clamp(0.0, 100.0)
        };
        let local_exp = (100.0 - eff_cloud * 0.90).clamp(4.0, 96.0);
        let exp = if let Some(hg) = extras.hourly_gate_trans_pct {
            (0.68 * (hg as f64) + 0.32 * local_exp).clamp(3.0, 97.0)
        } else {
            local_exp
        };
        let half_spread = (10.0 + consensus.spread_cloud_pct * 0.45).clamp(8.0, 36.0);
        (
            (exp - half_spread).clamp(0.0, 100.0),
            exp,
            (exp + half_spread).clamp(0.0, 100.0),
            [1.0, 0.72, 0.36],
        )
    };
    // Guard against optimistic direct-light scores during solid overcast + active precip risk
    if eff_surface.cloud_total_pct >= 88.0
        && (precip_kind != PrecipKind::None || eff_surface.precip_prob_pct >= 45.0)
        && !above_inversion
    {
        p50 = p50.min(24.0);
        p10 = p10.min(p50);
        p90 = p90.min(48.0);
    }

    // Real Aerosol Optical Depth (HRRR AOTK + CAMS/GEFS Air Quality + METAR smoke observation).
    // Preserve elevated ALOFT smoke plumes (`eff_surface.aod_550 > 0.25`) even when surface PM2.5 is clean!
    let mut aod_val = match hrrr_aod {
        Some(h) if eff_surface.pm2_5_ugm3 > 12.0 || eff_surface.aod_550 > 0.25 => {
            (h as f32).max(eff_surface.aod_550 * 0.90)
        }
        Some(h) => h as f32,
        None => eff_surface.aod_550,
    };
    if active_metar_w > 0.05 {
        if let Some(m) = effective_metar {
            if m.is_smoke_or_haze {
                let explicit_smoke = m.wx_string.contains("FU") || m.raw_metar.contains(" FU");
                let low_vis = m.visibility_mi.is_some_and(|v| v < 5.0);
                if explicit_smoke || low_vis {
                    aod_val = aod_val.max(0.42);
                } else if eff_surface.rh_pct < 75.0 {
                    aod_val = aod_val.max(0.24);
                }
            }
        }
    }
    aod_val = aod_val.clamp(0.04, 2.5);
    let smoke_regime = SmokeRegime::classify(aod_val, eff_surface.pm2_5_ugm3);

    // Build inclement weather & safety hazard badges
    let mut hazards = Vec::new();
    if matches!(precip_kind, PrecipKind::Thunderstorm) || eff_surface.cape_jkg >= 700.0 {
        hazards.push(HazardBadge {
            icon: "⚡".into(),
            short_label: "Storm Risk".into(),
            detail: format!(
                "Convective lightning/squalls (CAPE {:.0} J/kg)",
                eff_surface.cape_jkg
            ),
            severity: HazardSeverity::Warning,
        });
    }
    if is_snow_here || (eff_surface.precip_prob_pct >= 30.0 && target_elev_m >= snow_line_m - 200.0) {
        let rate_str = if snow_cm >= 0.1 {
            format!(" · {:.1}\"/hr", snow_cm / 2.54)
        } else {
            String::new()
        };
        hazards.push(HazardBadge {
            icon: "❄".into(),
            short_label: format!(
                "Snow {:.0}%{}",
                eff_surface
                    .precip_prob_pct
                    .max(if is_snow_here { 70.0 } else { 0.0 }),
                rate_str
            ),
            detail: format!(
                "Snow level ~{:.0} ft — protect lenses & expect traction hazards above treeline",
                snow_line_ft
            ),
            severity: if matches!(precip_kind, PrecipKind::HeavySnow) {
                HazardSeverity::Warning
            } else {
                HazardSeverity::Advisory
            },
        });
    } else if precip_mm >= 0.15 || eff_surface.precip_prob_pct >= 35.0 {
        let rate_str = if precip_in >= 0.01 {
            format!(" · {:.2}\"/hr", precip_in)
        } else {
            String::new()
        };
        hazards.push(HazardBadge {
            icon: "🌧".into(),
            short_label: format!(
                "Rain {:.0}%{}",
                eff_surface
                    .precip_prob_pct
                    .max(if precip_mm >= 0.25 { 75.0 } else { 0.0 }),
                rate_str
            ),
            detail: format!(
                "Wet conditions — bring rain cover; snow level ~{:.0} ft",
                snow_line_ft
            ),
            severity: if matches!(precip_kind, PrecipKind::HeavyRain) || precip_mm >= 4.0 {
                HazardSeverity::Warning
            } else {
                HazardSeverity::Advisory
            },
        });
    }
    if smoke_regime == SmokeRegime::HeavySmoke {
        hazards.push(HazardBadge {
            icon: "🔥".into(),
            short_label: format!("Heavy Smoke · AQI {}", eff_surface.us_aqi.max(150)),
            detail: format!(
                "Dense wildfire smoke (PM2.5 {:.0} µg/m³, AOD {:.2}) — washes out distant ridges & air quality hazard",
                eff_surface.pm2_5_ugm3, aod_val
            ),
            severity: HazardSeverity::Warning,
        });
    } else if smoke_regime == SmokeRegime::ModerateHaze
        && (eff_surface.pm2_5_ugm3 >= 30.0 || aod_val >= 0.45)
    {
        hazards.push(HazardBadge {
            icon: "🌫".into(),
            short_label: format!("Smoke Haze · AQI {}", eff_surface.us_aqi.max(85)),
            detail: format!(
                "Noticeable aerosol haze (PM2.5 {:.0} µg/m³, AOD {:.2}) — expect softer horizon contrast",
                eff_surface.pm2_5_ugm3, aod_val
            ),
            severity: HazardSeverity::Advisory,
        });
    }
    if gust_mph >= 26.0 || wind_mph >= 20.0 {
        hazards.push(HazardBadge {
            icon: "💨".into(),
            short_label: format!("Gusts {:.0} mph {}", gust_mph, wind_dir),
            detail: "Strong ridge gusts — weigh down tripod & watch long-exposure vibration".into(),
            severity: if gust_mph >= 40.0 {
                HazardSeverity::Warning
            } else {
                HazardSeverity::Advisory
            },
        });
    }
    // Do NOT emit dense valley fog hazard when the summit clearly rises above the inversion lid!
    if eff_surface.visibility_m < 2500.0 && !above_inversion {
        hazards.push(HazardBadge {
            icon: "🌫".into(),
            short_label: format!("Fog {:.1} mi vis", eff_surface.visibility_m / 1609.34),
            detail: "Dense fog/low stratus — check if your summit clears the inversion lid".into(),
            severity: HazardSeverity::Advisory,
        });
    }
    if temp_f <= 28.0 {
        hazards.push(HazardBadge {
            icon: "🥶".into(),
            short_label: format!("Freeze {:.0}°F", temp_f),
            detail: "Sub-freezing air — keep spare camera batteries warm in an inner pocket".into(),
            severity: HazardSeverity::Info,
        });
    }
    if let Some(nws_s) = nws {
        for al in nws_s.alerts.iter().take(2) {
            hazards.push(HazardBadge {
                icon: "⚠".into(),
                short_label: al.event.clone(),
                detail: al.headline.clone(),
                severity: HazardSeverity::Warning,
            });
        }
    }

    let (best_fire_label, best_fire_score) = sky_dome
        .map(|d| {
            let best_s = d.alpenglow_best_score.max(d.best_fire_score);
            let dir = if d.alpenglow_best_score >= d.best_fire_score {
                d.alpenglow_best_direction.clone()
            } else {
                d.best_direction.clone()
            };
            (Some(dir), best_s)
        })
        .unwrap_or((None, 0.0));

    // Match NWS narrative excerpt to target forecast date & daytime/nighttime instead of periods[0]
    let target_is_daytime = (6..19).contains(&target_hour);
    let nws_excerpt = nws.and_then(|n| {
        let matched = n
            .periods
            .iter()
            .find(|p| p.start_time_iso.starts_with(target_date_prefix) && p.is_daytime == target_is_daytime)
            .or_else(|| {
                n.periods
                    .iter()
                    .find(|p| p.start_time_iso.starts_with(target_date_prefix))
            })
            .or_else(|| n.periods.first());
        matched.map(|p| {
            format!(
                "NWS {}: {} — {}",
                p.name, p.short_forecast, p.detailed_forecast
            )
        })
    });

    let wind_ms = eff_surface.wind_speed_kmh / 3.6;
    // Meteorological wind direction is FROM deg -> velocity vector goes TO (deg + 180)
    let to_rad = (eff_surface.wind_dir_deg + 180.0).to_radians();
    let wind_east_ms = (wind_ms * to_rad.sin()) as f32;
    let wind_north_ms = (wind_ms * to_rad.cos()) as f32;

    let fog_density = if above_inversion {
        0.0
    } else if eff_surface.visibility_m < 4500.0 {
        ((4500.0 - eff_surface.visibility_m) / 4000.0).clamp(0.15, 0.92) as f32
    } else if eff_surface.cloud_low_pct >= 40.0
        && target_elev_m < 1400.0
        && (eff_surface.temp_c - eff_surface.dewpoint_c) < 3.5
    {
        (eff_surface.cloud_low_pct / 130.0).clamp(0.15, 0.72) as f32
    } else {
        0.0
    };

    let low_frac = (eff_surface.cloud_low_pct / 100.0).clamp(0.0, 1.0) as f32;
    let mid_frac = (eff_surface.cloud_mid_pct / 100.0).clamp(0.0, 1.0) as f32;
    let precip_active = precip_mm > 0.15 || snow_cm > 0.08 || precip_kind != PrecipKind::None;
    let effective_p50 = if precip_active && eff_surface.cloud_total_pct >= 80.0 {
        p50.min(12.0)
    } else if eff_surface.cloud_total_pct >= 92.0
        && (low_frac + mid_frac * 0.8) >= 1.15
        && !above_inversion
    {
        p50.min(18.0)
    } else {
        p50
    };

    // Synthesize continuous multi-model `p10 / p50 / p90` joint physical distribution!
    let probabilistic = build_probabilistic_forecast(
        &eff_surface,
        target_elev_m,
        consensus,
        extras.consensus_diag,
        precip_kind,
        precip_mm,
        snow_cm,
        ground_snow_m,
        snow_line_m,
        wind_east_ms,
        wind_north_ms,
        aod_val,
        p10,
        effective_p50,
        p90,
        best_fire_score as f32,
        beam_rgb,
        beam_color_kelvin,
        chappuis_rose_index,
        fog_density,
        extras.goes,
        effective_metar,
        active_metar_w,
        extras.inversion_top_m,
        above_inversion,
        extras.is_coastal,
        true_lead_h,
        light_phase_mode,
        corridor.is_some(),
    );

    // Default 3D scene visual state = `p50` continuous Best Estimate across the full distribution!
    let visual_state = probabilistic.visual_p50;

    // Continuous Best-Estimate (`p50`) Quality Grade & causal summary — anchored identically to
    // `probabilistic.quality_p50` so score, grade, and summary NEVER drift apart!
    let mut s_fused = eff_surface.clone();
    s_fused.cloud_low_pct = probabilistic.cloud_low_p10_50_90[1] as f64;
    s_fused.cloud_mid_pct = probabilistic.cloud_mid_p10_50_90[1] as f64;
    s_fused.cloud_high_pct = probabilistic.cloud_high_p10_50_90[1] as f64;
    s_fused.cloud_total_pct = s_fused
        .cloud_low_pct
        .max(s_fused.cloud_mid_pct)
        .max(s_fused.cloud_high_pct);
    let fused_precip_kind = visual_state.precip_kind;
    let (_, _, raw_summary) = evaluate_light_quality(
        &s_fused,
        target_elev_m,
        fused_precip_kind,
        visual_state.direct_transmittance,
        (visual_state.sky_fire_intensity * 100.0).max(best_fire_score as f32),
        visual_state.fog_density,
        aod_val,
        above_inversion,
        light_phase_mode,
        beam_color_kelvin,
        chappuis_rose_index,
    );
    let light_quality_score = probabilistic.quality_p50;
    let light_quality_grade = SunsetQualityGrade::from_score(light_quality_score);
    let light_quality_summary = raw_summary;

    // Coherent physical transmittance quantiles on the SAME physical quantity (`direct_transmittance * 100`)
    // ensuring strict `light_p10_pct <= light_p50_pct <= light_p90_pct`!
    let light_p50_pct = (visual_state.direct_transmittance * 100.0).clamp(0.0, 100.0) as f64;
    let light_p10_pct = (probabilistic.visual_p10.direct_transmittance * 100.0)
        .clamp(0.0, 100.0)
        .min(light_p50_pct as f32) as f64;
    let light_p90_pct = (probabilistic.visual_p90.direct_transmittance * 100.0)
        .clamp(0.0, 100.0)
        .max(light_p50_pct as f32) as f64;
    let fused_spread = (light_p90_pct - light_p10_pct).max(0.0);

    // Surface structured bimodal regime split from Phase-2 consensus OR compute from Open-Meteo members
    let bimodal_split = extras
        .consensus_diag
        .and_then(|cd| cd.bimodal_split.clone())
        .or_else(|| detect_bimodal_from_model_consensus(consensus));

    // Post-fusion decisive NWS-style headline & conditions pill (phase-aware: Sunrise/Sunset vs Daytime vs Night/Astro!)
    let (icon, headline, brief_line) = if matches!(fused_precip_kind, PrecipKind::Thunderstorm) {
        (
            "⚡",
            "Active Storm Risk",
            "Thunderstorms and lightning risk in area — prioritize safety; watch clearing edges after passage.",
        )
    } else if matches!(fused_precip_kind, PrecipKind::HeavySnow | PrecipKind::Snow) {
        (
            "❄",
            if matches!(fused_precip_kind, PrecipKind::HeavySnow) {
                "Alpine Snowstorm"
            } else {
                "Snow Showers"
            },
            "Falling snow and muted contrast — great for intimate forested/granite winter textures; low direct sun odds.",
        )
    } else if matches!(fused_precip_kind, PrecipKind::MixedSnowRain) {
        (
            "🌨",
            "Rain & Snow Mix",
            "Wet wintry mix near snow line — weather-seal gear; watch higher ridges for fresh snow dusting and storm mist.",
        )
    } else if matches!(
        fused_precip_kind,
        PrecipKind::HeavyRain | PrecipKind::Rain | PrecipKind::Drizzle
    ) {
        (
            "🌧",
            if matches!(fused_precip_kind, PrecipKind::HeavyRain) {
                "Heavy Rain"
            } else if matches!(fused_precip_kind, PrecipKind::Drizzle) {
                "Light Rain & Mist"
            } else {
                "Inclement Rain"
            },
            "Wet rock and saturated greens — pack weather sealing; watch for brief clearing-storm shafts if gaps open.",
        )
    } else if smoke_regime == SmokeRegime::HeavySmoke {
        (
            "🔥",
            "Heavy Wildfire Smoke",
            "Thick smoke plume dimming distant ridges — expect deep red sun disc but poor visibility and health hazard.",
        )
    } else if (visual_state.fog_density >= 0.55 || (eff_surface.visibility_m < 1800.0 && !above_inversion))
        && light_p50_pct < 28.0
    {
        (
            "🌫",
            "Dense Fog Deck",
            "Low visibility in boundary-layer stratus — climb above the fog lid for sunlit ridges above a cloud sea.",
        )
    } else if light_phase_mode == LightPhaseMode::NightAstro {
        let astro_cloud = if above_inversion {
            s_fused.cloud_mid_pct.max(s_fused.cloud_high_pct * 0.7)
        } else {
            s_fused.cloud_total_pct
        };
        if astro_cloud <= 18.0 && aod_val < 0.25 {
            (
                "✨",
                "Crystal Astro Sky",
                "Clear, transparent dark sky with minimal cloud cover — prime window for Milky Way, star trails, and alpine nightscapes.",
            )
        } else if astro_cloud <= 42.0 {
            (
                "🌌",
                "Broken Starlight",
                "Partly clear night sky with drifting clouds — shoot between passing bands or use subtle clouds for moonlit depth.",
            )
        } else {
            (
                "☁",
                "Overcast Night Sky",
                "Thick cloud blanket obscuring stars — poor astrophotography visibility; check later hours for clearing.",
            )
        }
    } else if light_phase_mode == LightPhaseMode::DaytimeLight {
        if above_inversion && s_fused.cloud_low_pct >= 45.0 && light_p50_pct >= 55.0 {
            (
                "🏔",
                "Sunny Cloud-Sea Summit",
                "Ridge stands clear above a valley/marine inversion deck — bright crisp sunlight over a sea of clouds.",
            )
        } else if light_p50_pct >= 62.0 && (s_fused.cloud_mid_pct + s_fused.cloud_high_pct) >= 22.0 {
            (
                "⛅",
                "Dramatic Cloud Breaks",
                "Moving cloud shadows carving across sunlit ridges — strong mid-day texture and dappled alpine light.",
            )
        } else if light_p50_pct >= 70.0 {
            (
                "☀",
                "Crisp Alpine Sun",
                "High-clarity directional sunshine — use polarizing filters on water/foliage and watch harsh midday contrast.",
            )
        } else if light_p50_pct >= 34.0 {
            (
                "🌤",
                "Filtered Daylight",
                "High/mid veil acting as a giant softbox — forgiving dynamic range for waterfalls, canyons, and forest scenes.",
            )
        } else {
            (
                "☁",
                "Soft Overcast Scrim",
                "Diffuse shadowless light — ideal for forest canopies, streams, and saturated foliage without blown highlights.",
            )
        }
    } else if above_inversion && s_fused.cloud_low_pct >= 45.0 && light_p50_pct >= 55.0 {
        (
            "🌅",
            "Cloud-Sea Breakout",
            "Summit clears the marine/valley inversion lid — prime sunlit ridges rising above a glowing cloud sea.",
        )
    } else if ((visual_state.sky_fire_intensity * 100.0) >= 42.0 || best_fire_score >= 42.0)
        && light_p50_pct >= 30.0
    {
        if light_phase_mode == LightPhaseMode::SunriseGolden {
            (
                "🔥",
                "High Sunrise-Fire Odds",
                "Open eastern horizon feeding warm beam into mid/high clouds — arrive 20 min before sunrise for peak pre-dawn alpenglow.",
            )
        } else {
            (
                "🔥",
                "High Sky-Fire Odds",
                "Open distant horizon feeding warm beam into mid/high clouds — stay 15 min past sunset for peak alpenglow.",
            )
        }
    } else if fused_spread >= 32.0 && light_p90_pct >= 55.0 {
        (
            "🌤",
            "Clearing Storm Drama",
            "Broken deck with raking spotlight potential — expose for sunlit cliff faces and let valley shadows drop deep.",
        )
    } else if light_p50_pct >= 60.0 && (s_fused.cloud_high_pct + s_fused.cloud_mid_pct) >= 20.0 {
        (
            "🌅",
            "Golden Alpenglow",
            "Clean incoming solar corridor with textured upper clouds — prime warm raking light on granite walls.",
        )
    } else if light_p50_pct >= 70.0 {
        (
            "☀",
            "Crisp Clear Light",
            "Clear corridor with sharp, high-contrast directional shadows — lean into side-lit ridges and deep umbra.",
        )
    } else if light_p50_pct >= 32.0 {
        (
            "⛅",
            "Filtered Golden Light",
            "Partly veiled corridor softening highlights — balanced dynamic range for rock texture and foliage.",
        )
    } else {
        (
            "☁",
            "Soft Overcast Scrim",
            "Direct beam mostly blocked — ideal shadowless wrap-around light for waterfalls, canyons, and forest details.",
        )
    };

    let cond_icon = if fused_precip_kind != PrecipKind::None {
        if matches!(fused_precip_kind, PrecipKind::MixedSnowRain) {
            "🌨"
        } else if matches!(fused_precip_kind, PrecipKind::Snow | PrecipKind::HeavySnow) {
            "❄"
        } else if matches!(fused_precip_kind, PrecipKind::Thunderstorm) {
            "⚡"
        } else {
            wmo_icon
        }
    } else if light_phase_mode == LightPhaseMode::NightAstro && s_fused.cloud_total_pct < 25.0 {
        "✨"
    } else if s_fused.cloud_total_pct < 18.0 {
        "☀"
    } else if s_fused.cloud_total_pct < 55.0 {
        "⛅"
    } else {
        "☁"
    };
    let conditions_pill = if fused_precip_kind != PrecipKind::None || s_fused.precip_prob_pct >= 45.0 {
        format!(
            "{} {:.0}% precip · {:.0}°F · {:.0} mph {}",
            cond_icon,
            s_fused
                .precip_prob_pct
                .max(if precip_mm >= 0.3 { 70.0 } else { 0.0 }),
            temp_f,
            wind_mph,
            wind_dir
        )
    } else {
        format!(
            "{} {:.0}% · {:.0}°F · {:.0} mph {}",
            cond_icon, s_fused.cloud_total_pct, temp_f, wind_mph, wind_dir
        )
    };

    // Post-fusion Confidence & Boom-or-Bust check from actual fused p10..p90 spread & consensus!
    let q_spread = probabilistic.quality_p90.saturating_sub(probabilistic.quality_p10);
    let unanimous_storm = fused_precip_kind != PrecipKind::None
        && s_fused.precip_prob_pct >= 70.0
        && probabilistic.quality_p90 <= 28;
    let confidence = if unanimous_storm
        || (q_spread <= 18 && probabilistic.model_agreement_pct >= 70.0 && bimodal_split.is_none())
    {
        ConfidenceTier::High
    } else if q_spread <= 34 && probabilistic.model_agreement_pct >= 45.0 {
        ConfidenceTier::Medium
    } else {
        ConfidenceTier::Low
    };
    let swing_warning = if unanimous_storm {
        None
    } else if let Some(ref bs) = bimodal_split {
        Some(bs.headline.clone())
    } else if q_spread >= 28 && probabilistic.quality_p90 >= 50 {
        Some(
            "Boom-or-bust sky: horizon gaps could ignite dramatic spotlighting or stay socked in."
                .to_string(),
        )
    } else {
        None
    };

    let sun_el_for_arch = resolved_sun_el.unwrap_or(match light_phase_mode {
        LightPhaseMode::SunriseGolden | LightPhaseMode::SunsetGolden => 3.0,
        LightPhaseMode::DaytimeLight => 32.0,
        LightPhaseMode::NightAstro => -12.0,
    }) as f32;
    let in_ridge_shadow = sun_el_for_arch > 0.0 && terrain_disk_frac < 0.35;

    // Build explainable 3-factor "Why This Score?" breakdown + per-model votes
    let why_score = build_why_this_score(
        &s_fused,
        target_elev_m,
        fused_precip_kind,
        &visual_state,
        consensus,
        aod_val,
        smoke_regime,
        extras.corridor_blocker_km,
        dominant_blocker,
        probabilistic.gate_trans_p10_50_90[1],
        above_inversion,
        light_phase_mode,
        beam_color_kelvin,
        chappuis_rose_index,
        extras.terrain_horizon_el_deg,
        terrain_disk_frac,
        sun_el_for_arch,
    );

    // Compute probabilistic 7-archetype photographic light distribution (strict sum == 100%)
    let canvas_glow = ((visual_state.sky_fire_intensity * 100.0)
        .max(best_fire_score as f32)
        .max(why_score.cloud_canvas_pct as f32 * 0.72))
    .clamp(0.0, 100.0);
    let fog_top_for_arch = if extras.is_moist_capping_inversion {
        extras.inversion_top_m.unwrap_or(0.0) as f32
    } else if visual_state.fog_density >= 0.15 {
        visual_state.fog_top_m
    } else {
        0.0
    };
    let fog_pct_for_arch = if visual_state.fog_density > 0.01 {
        Some((visual_state.fog_density * 100.0).clamp(0.0, 100.0))
    } else {
        None
    };
    let light_archetypes = Some(crate::archetypes::compute_light_archetypes(
        &crate::archetypes::LightArchetypeInputs {
            sun_el_deg: sun_el_for_arch,
            p10_pct: light_p10_pct as f32,
            p50_pct: light_p50_pct as f32,
            p90_pct: light_p90_pct as f32,
            cloud_low_pct: s_fused.cloud_low_pct as f32,
            cloud_mid_pct: s_fused.cloud_mid_pct as f32,
            cloud_high_pct: s_fused.cloud_high_pct as f32,
            fog_pct: fog_pct_for_arch,
            fog_top_m: fog_top_for_arch,
            target_elev_m: target_elev_m as f32,
            canvas_glow_score: canvas_glow,
            aod_550: aod_val,
            high_optical_depth: None,
            inversion_delta_t_c: if extras.is_moist_capping_inversion { 2.0 } else { 0.0 },
            visibility_m: s_fused.visibility_m as f32,
            rh_pct: s_fused.rh_pct as f32,
            direct_beam_pct: Some(
                (visual_state.direct_transmittance * 100.0 * (0.15 + 0.85 * terrain_disk_frac))
                    .clamp(0.0, 100.0),
            ),
            terrain_disk_fraction: terrain_disk_frac,
            is_coastal: extras.is_coastal,
        },
    ));

    // When a local 3D ridge blocks the direct solar disk, direct terrain beam drops and diffuse
    // open-shade fraction rises (while overhead sky-fire remains intact in `visual_state`).
    let eff_direct_on_subject = if in_ridge_shadow {
        visual_state.direct_transmittance * (0.12 + 0.88 * terrain_disk_frac)
    } else {
        visual_state.direct_transmittance
    };
    let diffuse_fraction_pct = ((1.0
        - eff_direct_on_subject * (1.0 - visual_state.storm_darkening * 0.75))
        * 100.0)
        .clamp(10.0, 99.0)
        .round();

    ActionableVerdict {
        icon: icon.to_string(),
        headline: headline.to_string(),
        brief_line: brief_line.to_string(),
        conditions_pill,
        confidence,
        swing_warning,
        hazards,
        light_p10_pct,
        light_p50_pct,
        light_p90_pct,
        light_quality_score,
        light_quality_grade,
        light_quality_summary,
        light_phase_mode,
        bimodal_split,
        why_score,
        diffuse_fraction_pct,
        best_sky_fire_label: best_fire_label,
        best_sky_fire_score: best_fire_score,
        nws_excerpt,
        probabilistic,
        light_archetypes,
        visual_state,
    }
}

/// Fallback bimodal regime split detector directly from Open-Meteo `ModelConsensus` when
/// Phase-2 `ConsensusDiagnostics` was not passed.
fn detect_bimodal_from_model_consensus(
    consensus: &ModelConsensus,
) -> Option<crate::consensus::BimodalRegimeSplit> {
    let n = consensus.model_names.len();
    if n < 3 {
        return None;
    }
    let w = 1.0 / n as f64;
    let mut pairs = Vec::with_capacity(n);
    for i in 0..n {
        let low = consensus.cloud_low_pcts.get(i).copied().unwrap_or(0.0);
        let mid = consensus.cloud_mid_pcts.get(i).copied().unwrap_or(0.0);
        let high = consensus.cloud_high_pcts.get(i).copied().unwrap_or(0.0);
        let tot = consensus.cloud_total_pcts.get(i).copied().unwrap_or(0.0);
        let pr = consensus.precip_mm_vals.get(i).copied().unwrap_or(0.0);
        let has_layers = low > 0.5 || mid > 0.5 || high > 0.5;
        let tau = if has_layers {
            (low / 100.0) * 1.9 + (mid / 100.0) * 1.15 + (high / 100.0) * 0.22 + (pr * 0.7).min(1.8)
        } else {
            (tot / 100.0) * 1.6 + (pr * 0.7).min(1.8)
        };
        let trans = (100.0 * (-tau * 0.65).exp()).clamp(2.0, 98.0);
        pairs.push((trans, w));
    }
    crate::consensus::detect_bimodal_regime_split(&pairs)
}

impl SunsetQualityGrade {
    /// Unified thresholds matching `evaluate_sunset_quality` (`86 / 74 / 58 / 35`).
    pub fn from_score(score: u8) -> Self {
        if score >= 86 {
            Self::Spectacular
        } else if score >= 74 {
            Self::Great
        } else if score >= 58 {
            Self::Good
        } else if score >= 35 {
            Self::Fair
        } else {
            Self::Dud
        }
    }
}

/// Computes empirical `[p10, p50, p90]` quantiles from multi-model ensemble values fused with anchor.
fn ensemble_quantiles(samples: &[f64], anchor: f64, min_half_spread: f64, lo: f64, hi: f64) -> [f32; 3] {
    let mut vals: Vec<f64> = samples
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    // Anchor carries NWS + HRRR fusion weight (included twice so NWS/HRRR steers expected median!)
    vals.push(anchor);
    vals.push(anchor);
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    let at = |q: f64| -> f64 {
        let pos = q * (n.saturating_sub(1)) as f64;
        let i0 = (pos.floor() as usize).min(n - 1);
        let i1 = (i0 + 1).min(n - 1);
        let t = pos - i0 as f64;
        vals[i0] * (1.0 - t) + vals[i1] * t
    };
    let q50 = at(0.50).clamp(lo, hi);
    let q10 = at(0.10).min(q50 - min_half_spread * 0.5).clamp(lo, hi);
    let q90 = at(0.90).max(q50 + min_half_spread * 0.5).clamp(lo, hi);
    [q10 as f32, q50 as f32, q90 as f32]
}

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-5 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Continuously synthesizes a physically self-consistent `WeatherVisualState` from raw continuous
/// atmospheric variables (no rigid archetype step jumps!). Smoothly handles partial rain/snow
/// phase transitions across the freezing level, Beer-Lambert cloud optical depth, and open-gate fire.
#[allow(clippy::too_many_arguments)]
fn synthesize_continuous_visual_state(
    surface: &HourlySurfacePoint,
    target_elev_m: f64,
    cloud_low_pct: f32,
    cloud_mid_pct: f32,
    cloud_high_pct: f32,
    precip_mm_hr: f32,
    snow_cm_hr: f32,
    ground_snow_m: f32,
    precip_prob_pct: f32,
    gate_trans_pct: f32,
    snow_line_m: f64,
    wind_east_ms: f32,
    wind_north_ms: f32,
    aod_550: f32,
    sky_fire_score: f32,
    beam_rgb: [f32; 3],
    base_fog_density: f32,
    metar_ceiling_asl_m: Option<f32>,
    inversion_top_m: Option<f64>,
    above_inversion: bool,
    is_thunder: bool,
) -> (WeatherVisualState, PrecipKind) {
    let low_frac = (cloud_low_pct / 100.0).clamp(0.0, 1.0);
    let mid_frac = (cloud_mid_pct / 100.0).clamp(0.0, 1.0);
    let high_frac = (cloud_high_pct / 100.0).clamp(0.0, 1.0);
    let total_frac = low_frac.max(mid_frac).max(high_frac * 0.85);

    // Smooth continuous rain/snow phase partition across freezing transition zone
    let temp_snow_w = ((2.4 - surface.temp_c as f32) / 3.6).clamp(0.0, 1.0);
    let elev_snow_w =
        ((target_elev_m as f32 - (snow_line_m as f32 - 220.0)) / 420.0).clamp(0.0, 1.0);
    let snow_phase = if snow_cm_hr >= 0.12 && precip_mm_hr < 0.8 {
        0.96
    } else {
        (0.55 * temp_snow_w + 0.45 * elev_snow_w).clamp(0.0, 1.0)
    };

    // Continuous total precipitation intensity (smooth Michaelis-Menten saturation curve, 0..1)
    let eff_mm = precip_mm_hr
        .max(snow_cm_hr * 1.1)
        .max(if precip_prob_pct >= 55.0 {
            ((precip_prob_pct - 50.0) / 50.0) * 0.55
        } else {
            0.0
        });
    let total_precip_int = if eff_mm > 0.04 {
        (eff_mm / (eff_mm + 2.2)).clamp(0.0, 0.96)
    } else {
        0.0
    };
    let snow_intensity = (total_precip_int * snow_phase).clamp(0.0, 0.96);
    let rain_intensity = (total_precip_int * (1.0 - snow_phase)).clamp(0.0, 0.96);

    let precip_kind = if is_thunder {
        PrecipKind::Thunderstorm
    } else if total_precip_int < 0.06 {
        PrecipKind::None
    } else if snow_phase >= 0.72 {
        if snow_intensity >= 0.65 {
            PrecipKind::HeavySnow
        } else {
            PrecipKind::Snow
        }
    } else if snow_phase >= 0.30 {
        PrecipKind::MixedSnowRain
    } else if rain_intensity >= 0.62 {
        PrecipKind::HeavyRain
    } else if rain_intensity >= 0.22 {
        PrecipKind::Rain
    } else {
        PrecipKind::Drizzle
    };

    // Physical Precip-Cloud Coupling Law: rain and snow CANNOT fall from a clear blue sky!
    let (low_frac, mid_frac, total_frac) = if total_precip_int > 0.06 {
        let p_floor = (0.68 + total_precip_int * 0.30).clamp(0.68, 0.98);
        let lf = low_frac.max(p_floor * 0.88);
        let mf = mid_frac.max(p_floor * 0.94);
        (lf, mf, lf.max(mf).max(high_frac * 0.85))
    } else {
        (low_frac, mid_frac, total_frac)
    };

    // When the summit rises ABOVE a marine/valley inversion lid (`above_inversion`), low stratus sits
    // below the ridge and does NOT choke direct sunlight arriving at the summit!
    let low_for_optics = if above_inversion {
        low_frac * 0.12
    } else {
        low_frac
    };

    // Continuous Beer-Lambert optical-depth attenuation from multi-layer clouds + precip + horizon gate
    let local_tau =
        low_for_optics * 2.15 + mid_frac * 1.35 + high_frac * 0.28 + total_precip_int * 2.40;
    let local_trans = (-local_tau * 0.58).exp().clamp(0.01, 1.0);
    let gate_trans = (gate_trans_pct / 100.0).clamp(0.01, 1.0);
    let precip_trans_cap = if total_precip_int > 0.06 {
        (0.24 - total_precip_int * 0.18).clamp(0.04, 0.24)
    } else {
        1.0
    };
    let direct_trans = (0.62 * gate_trans + 0.38 * local_trans)
        .min(precip_trans_cap)
        .min(if total_precip_int > 0.25 && total_frac > 0.78 {
            0.14
        } else {
            1.0
        })
        .clamp(0.01, 1.0);

    // Continuous storm/overcast darkening (`1 - exp(-tau_dark)` — smooth, zero abrupt step jumps!)
    let gate_blocked = (1.0 - direct_trans * 1.15).clamp(0.0, 1.0);
    let tau_dark = low_for_optics * (0.55 + 1.05 * gate_blocked)
        + mid_frac * (0.35 + 0.65 * gate_blocked)
        + total_precip_int * 1.95
        + if is_thunder { 0.85 } else { 0.0 };
    let precip_dark_floor = if total_precip_int > 0.06 {
        (0.60 + total_precip_int * 0.34).clamp(0.60, 0.95)
    } else {
        0.0
    };
    let storm_darkening = (1.0 - (-tau_dark).exp()).max(precip_dark_floor).clamp(0.0, 0.95);

    // Continuous LCL cloud base & thickness (refined with real METAR ceiling ASL and inversion top)
    let spread_c = (surface.temp_c - surface.dewpoint_c).max(0.35) as f32;
    let raw_lcl_m = target_elev_m as f32 + 125.0 * spread_c;
    let precip_low_w = (total_precip_int * 2.2).clamp(0.0, 1.0);
    let dry_base = if low_frac >= 0.25 {
        raw_lcl_m.clamp(target_elev_m as f32 + 420.0, target_elev_m as f32 + 1850.0)
    } else {
        (target_elev_m as f32 + 1450.0).clamp(2500.0, 4600.0)
    };
    let storm_base =
        (target_elev_m as f32 + 190.0 + (60.0 * spread_c).min(240.0)).clamp(750.0, 4000.0);
    let fog_density = if above_inversion {
        0.0
    } else {
        (base_fog_density
            + (low_frac - 0.55).max(0.0)
                * if target_elev_m < 1100.0 && spread_c < 3.5 {
                    0.65
                } else {
                    0.0
                })
        .clamp(0.0, 0.92)
    };
    let mut cloud_base_m = if fog_density > 0.35 && precip_low_w < 0.25 {
        (target_elev_m as f32 - 520.0).max(35.0)
    } else {
        dry_base * (1.0 - precip_low_w) + storm_base * precip_low_w
    };
    // Use physical sounding/RAOB inversion top when available instead of hardcoding `target_elev + 220 m`
    let mut fog_top_m = if let Some(inv_m) = inversion_top_m {
        (inv_m as f32).clamp(120.0, 3200.0)
    } else if target_elev_m > 1100.0 {
        (surface.pbl_height_m as f32).clamp(350.0, 1600.0)
    } else {
        (target_elev_m as f32 + 180.0).min(1150.0)
    };
    if let Some(m_ceil) = metar_ceiling_asl_m {
        if m_ceil > 50.0 && m_ceil < 6500.0 && !above_inversion {
            cloud_base_m = cloud_base_m * 0.45 + m_ceil * 0.55;
            if m_ceil < 1500.0 && inversion_top_m.is_none() {
                fog_top_m = fog_top_m * 0.40 + (m_ceil + 90.0) * 0.60;
            }
        }
    }
    let cloud_top_m =
        (cloud_base_m + 1500.0 + mid_frac * 1400.0 + total_precip_int * 1800.0).clamp(3600.0, 8600.0);

    // Continuous sky-fire potential: product of open horizon gate * high/mid fire canvas * low-stratus clearance!
    let canvas_fire = ((high_frac * 0.72 + mid_frac * 0.58)
        * (1.0 - (low_for_optics - 0.35).max(0.0) * 1.15))
        .clamp(0.0, 1.0);
    let inferred_fire = canvas_fire * direct_trans * (1.0 - storm_darkening * 0.90);
    let effective_sky_fire = (((sky_fire_score / 100.0).max(inferred_fire))
        * (0.25 + 0.75 * direct_trans)
        * (1.0 - (storm_darkening - 0.45).max(0.0) * 2.2).clamp(0.0, 1.0))
    .clamp(0.0, 1.0);

    // Continuous beam color interpolation from warm open-gate sunset -> neutral cool winter storm slate
    let cool_blend = ((storm_darkening - 0.35) / 0.45).clamp(0.0, 1.0);
    let sun_beam_rgb = [
        beam_rgb[0] * (1.0 - cool_blend) + 0.72 * cool_blend,
        beam_rgb[1] * (1.0 - cool_blend) + 0.74 * cool_blend,
        beam_rgb[2] * (1.0 - cool_blend) + 0.77 * cool_blend,
    ];

    // Smooth continuous ground snowpack curve (eliminates 0.0 -> 0.30 cliff at 1.5 cm depth)
    let depth_factor = if ground_snow_m > 0.002 {
        (1.0 - (-ground_snow_m / 0.14).exp()).clamp(0.0, 0.96)
    } else {
        0.0
    };
    let active_snow_factor = if snow_intensity >= 0.04 {
        (0.14 + snow_intensity * 0.72 + temp_snow_w * 0.14).clamp(0.0, 0.95)
    } else {
        0.0
    };
    let snow_cover_factor = depth_factor.max(active_snow_factor);

    let vis = WeatherVisualState {
        precip_kind,
        rain_intensity,
        snow_intensity,
        snow_line_m: snow_line_m as f32,
        surface_wetness: (rain_intensity * 0.95
            + (precip_prob_pct - 55.0).max(0.0) * 0.006 * (1.0 - snow_phase))
            .clamp(0.0, 1.0),
        snow_cover_factor,
        cloud_low: low_frac,
        cloud_mid: mid_frac,
        cloud_high: high_frac,
        cloud_base_m,
        cloud_top_m,
        fog_base_m: (target_elev_m as f32 - 600.0).max(20.0),
        fog_top_m,
        fog_density,
        wind_east_ms,
        wind_north_ms,
        aod_550,
        direct_transmittance: direct_trans,
        storm_darkening,
        sun_beam_rgb,
        sky_fire_intensity: effective_sky_fire,
    };
    (vis, precip_kind)
}

/// Innovation-aware robust Kalman update for a `[p10, p50, p90]` quantile triple.
fn fuse_quantile_with_sat(
    q: [f32; 3],
    obs: f32,
    w: f32,
    min_half_spread: f32,
    lo: f32,
    hi: f32,
) -> [f32; 3] {
    let w = w.clamp(0.0, 0.85);
    if w <= 1e-4 {
        return q;
    }
    let prior_half_lo = (q[1] - q[0]).max(min_half_spread);
    let prior_half_hi = (q[2] - q[1]).max(min_half_spread);
    let prior_half = 0.5 * (prior_half_lo + prior_half_hi);
    let sigma_prior = (prior_half / 1.28155).max(1.5);

    let p50 = (q[1] * (1.0 - w) + obs * w).clamp(lo, hi);
    let innov = (obs - q[1]).abs();
    let z = innov / sigma_prior;

    // Standard Kalman variance contraction plus excess-innovation inflation for genuine regime conflict
    let base_var = (1.0 - 0.72 * w) * sigma_prior * sigma_prior;
    let excess_innov = ((z - 2.2).max(0.0)) * sigma_prior;
    let conflict_var = 0.45 * w * (1.0 - w) * excess_innov * excess_innov;
    let sigma_post = (base_var + conflict_var).sqrt();

    let scale = (sigma_post / sigma_prior).clamp(0.38, 2.8);
    let half_lo = (prior_half_lo * scale).max(min_half_spread);
    let half_hi = (prior_half_hi * scale).max(min_half_spread);
    let p10 = (p50 - half_lo).clamp(lo, p50);
    let p90 = (p50 + half_hi).clamp(p50, hi);
    [p10, p50, p90]
}

#[allow(clippy::too_many_arguments)]
fn build_probabilistic_forecast(
    surface: &HourlySurfacePoint,
    target_elev_m: f64,
    consensus: &ModelConsensus,
    consensus_diag: Option<&crate::consensus::ConsensusDiagnostics>,
    precip_kind: PrecipKind,
    precip_mm: f64,
    snow_cm: f64,
    ground_snow_m: f32,
    snow_line_m: f64,
    wind_east_ms: f32,
    wind_north_ms: f32,
    aod_550: f32,
    gate_p10: f64,
    gate_p50: f64,
    gate_p90: f64,
    sky_fire_score: f32,
    beam_rgb: [f32; 3],
    beam_color_kelvin: Option<f64>,
    chappuis_rose_index: f64,
    base_fog_density: f32,
    goes: Option<&GoesNowcastReport>,
    metar: Option<&MetarObservation>,
    metar_w: f32,
    inversion_top_m: Option<f64>,
    above_inversion: bool,
    is_coastal: bool,
    true_lead_h: f32,
    light_phase_mode: LightPhaseMode,
    has_corridor_raycast: bool,
) -> ProbabilisticForecast {
    // When Phase-2 BMA `consensus_diag` is available, use its correlation-budgeted skill-weighted
    // cloud anchors instead of unweighted Open-Meteo averages!
    let anchor_low = consensus_diag
        .filter(|cd| cd.n_independent_families >= 2)
        .map(|cd| cd.consensus_low_pct as f64)
        .unwrap_or(surface.cloud_low_pct);
    let anchor_mid = consensus_diag
        .filter(|cd| cd.n_independent_families >= 2)
        .map(|cd| cd.consensus_mid_pct as f64)
        .unwrap_or(surface.cloud_mid_pct);
    let anchor_high = consensus_diag
        .filter(|cd| cd.n_independent_families >= 2)
        .map(|cd| cd.consensus_high_pct as f64)
        .unwrap_or(surface.cloud_high_pct);
    let anchor_precip = consensus_diag
        .filter(|cd| cd.n_independent_families >= 2)
        .map(|cd| 0.55 * cd.consensus_precip_mm_hr as f64 + 0.45 * precip_mm)
        .unwrap_or(precip_mm);

    let raw_low_q = ensemble_quantiles(&consensus.cloud_low_pcts, anchor_low, 10.0, 0.0, 100.0);
    let raw_mid_q = ensemble_quantiles(&consensus.cloud_mid_pcts, anchor_mid, 10.0, 0.0, 100.0);
    let raw_high_q = ensemble_quantiles(&consensus.cloud_high_pcts, anchor_high, 12.0, 0.0, 100.0);
    let prec_q = ensemble_quantiles(&consensus.precip_mm_vals, anchor_precip, 0.0, 0.0, 25.0);
    let raw_gate_q = [gate_p10 as f32, gate_p50 as f32, gate_p90 as f32];
    let is_thunder = matches!(precip_kind, PrecipKind::Thunderstorm);

    let eval_with =
        |vis: &WeatherVisualState, pk: PrecipKind, low: f32, mid: f32, high: f32, pop: f32| -> u8 {
            let mut s_pt = surface.clone();
            s_pt.cloud_low_pct = low as f64;
            s_pt.cloud_mid_pct = mid as f64;
            s_pt.cloud_high_pct = high as f64;
            s_pt.cloud_total_pct = low.max(mid).max(high) as f64;
            s_pt.precip_prob_pct = pop as f64;
            evaluate_light_quality(
                &s_pt,
                target_elev_m,
                pk,
                vis.direct_transmittance,
                vis.sky_fire_intensity * 100.0,
                vis.fog_density,
                vis.aod_550,
                above_inversion,
                light_phase_mode,
                beam_color_kelvin,
                chappuis_rose_index,
            )
            .0
        };

    // Baseline raw NWP p50 score (before GOES / METAR fusion so we can report exact Δ!)
    let (raw_vis_p50, raw_pk50) = synthesize_continuous_visual_state(
        surface,
        target_elev_m,
        raw_low_q[1],
        raw_mid_q[1],
        raw_high_q[1],
        prec_q[1],
        snow_cm as f32,
        ground_snow_m,
        surface.precip_prob_pct as f32,
        raw_gate_q[1],
        snow_line_m,
        wind_east_ms,
        wind_north_ms,
        aod_550,
        sky_fire_score,
        beam_rgb,
        base_fog_density,
        None,
        inversion_top_m,
        above_inversion,
        is_thunder,
    );
    let raw_model_p50_score = eval_with(
        &raw_vis_p50,
        raw_pk50,
        raw_low_q[1],
        raw_mid_q[1],
        raw_high_q[1],
        surface.precip_prob_pct as f32,
    );

    // 1. Apply time-decaying innovation-aware GOES-18 / GOES-19 satellite fusion when within 0..4.5 hr!
    let active_goes = goes.filter(|g| g.fusion_weight > 0.02);
    let precip_lock = precip_mm >= 0.25
        || snow_cm >= 0.10
        || (precip_kind != PrecipKind::None && surface.precip_prob_pct >= 55.0);
    let (mut low_q, mid_q, high_q, mut gate_q, mut fused_fog_density, sat_w) =
        if let Some(g) = active_goes {
            let w = g.fusion_weight.clamp(0.0, 0.80);
            let upper_occludes = ((g.overhead_high_pct.max(g.overhead_mid_pct * 0.90) - 58.0)
                / 32.0)
                .clamp(0.0, 1.0);
            let w_low = if precip_lock && g.overhead_low_pct < raw_low_q[1] {
                0.0
            } else {
                w * (1.0 - upper_occludes)
            };
            let w_mid = if precip_lock && g.overhead_mid_pct < raw_mid_q[1] {
                0.0
            } else {
                w * (1.0 - upper_occludes * 0.85)
            };
            let w_gate = if precip_lock && g.gate_transmittance_pct > raw_gate_q[1] {
                0.0
            } else {
                w * (1.0 - upper_occludes * 0.75)
            };
            let lq = fuse_quantile_with_sat(raw_low_q, g.overhead_low_pct, w_low, 5.0, 0.0, 100.0);
            let mq = fuse_quantile_with_sat(raw_mid_q, g.overhead_mid_pct, w_mid, 6.0, 0.0, 100.0);
            let hq = fuse_quantile_with_sat(raw_high_q, g.overhead_high_pct, w, 6.0, 0.0, 100.0);
            let gq =
                fuse_quantile_with_sat(raw_gate_q, g.gate_transmittance_pct, w_gate, 5.0, 2.0, 99.0);
            let sat_fog = if !above_inversion
                && target_elev_m < 1400.0
                && g.overhead_low_pct >= 42.0
            {
                ((g.overhead_low_pct - 25.0) / 100.0).clamp(0.12, 0.78)
            } else {
                0.0
            };
            let fg = if above_inversion {
                0.0
            } else {
                (base_fog_density * (1.0 - w_low * 0.72) + sat_fog * (w_low * 0.72)).clamp(0.0, 0.92)
            };
            (lq, mq, hq, gq, fg, w)
        } else {
            (
                raw_low_q,
                raw_mid_q,
                raw_high_q,
                raw_gate_q,
                base_fog_density,
                0.0,
            )
        };

    // Score before METAR fusion (used to measure exact METAR delta)
    let (pre_metar_vis, pre_metar_pk) = synthesize_continuous_visual_state(
        surface,
        target_elev_m,
        low_q[1],
        mid_q[1],
        high_q[1],
        prec_q[1],
        snow_cm as f32,
        ground_snow_m,
        surface.precip_prob_pct as f32,
        gate_q[1],
        snow_line_m,
        wind_east_ms,
        wind_north_ms,
        aod_550,
        sky_fire_score,
        beam_rgb,
        fused_fog_density,
        None,
        inversion_top_m,
        above_inversion,
        is_thunder,
    );
    let pre_metar_score = eval_with(
        &pre_metar_vis,
        pre_metar_pk,
        low_q[1],
        mid_q[1],
        high_q[1],
        surface.precip_prob_pct as f32,
    );

    // 2. Apply live NOAA METAR/ASOS surface sensor fusion (domain-isolated!).
    //    Automated ASOS `CLR` (`ceilometer_max_agl_ft == Some(12_000)`) ONLY informs low clouds,
    //    never contradicts upper cirrus, and never erases distant offshore walls.
    let active_metar = metar.filter(|_| metar_w > 0.02);
    let mut metar_ceiling_asl_m: Option<f32> = None;
    if let Some(m) = active_metar {
        let mw = metar_w.clamp(0.0, 0.65);
        let obs_low_pct = if m.ceiling_agl_ft.is_some_and(|ft| ft <= 6500) {
            m.sky_cover_pct.max(70.0)
        } else if m.sky_cover_pct <= 15.0 {
            m.sky_cover_pct
        } else {
            (m.sky_cover_pct * 0.55).clamp(0.0, 100.0)
        };
        low_q = fuse_quantile_with_sat(low_q, obs_low_pct, mw * 0.85, 5.0, 0.0, 100.0);

        // Domain-isolated gate hint: only tighten gate on local fog/low-ceiling/precip
        if m.is_fog_or_mist || m.visibility_mi.is_some_and(|v| v < 2.0) {
            gate_q = fuse_quantile_with_sat(gate_q, 14.0, mw * 0.55, 5.0, 2.0, 99.0);
        } else if m.ceiling_agl_ft.is_some_and(|ft| ft <= 3500) {
            gate_q = fuse_quantile_with_sat(gate_q, 24.0, mw * 0.45, 5.0, 2.0, 99.0);
        } else if m.is_active_precip {
            gate_q = fuse_quantile_with_sat(gate_q, 20.0, mw * 0.40, 5.0, 2.0, 99.0);
        }

        let metar_fog = if m.is_fog_or_mist {
            m.visibility_mi
                .map(|v| ((3.5 - v) / 3.2).clamp(0.32, 0.90))
                .unwrap_or(0.55)
        } else if let Some(v) = m.visibility_mi {
            if v < 3.0 {
                ((3.0 - v) / 2.8).clamp(0.18, 0.85)
            } else {
                0.0
            }
        } else {
            0.0
        };
        let blended_fog =
            (fused_fog_density * (1.0 - mw * 0.85) + metar_fog * (mw * 0.85)).clamp(0.0, 0.92);
        fused_fog_density = if above_inversion {
            0.0
        } else if m.is_fog_or_mist && metar_fog > 0.25 {
            blended_fog.max(metar_fog * (0.45 + 0.55 * mw)).clamp(0.0, 0.92)
        } else {
            blended_fog
        };
        metar_ceiling_asl_m = m.ceiling_asl_m;
    }

    // 3. Single-pass OOS conformal calibration:
    //    - If Phase-2 `consensus_diag` is present, its `calibrated_transmittance` ALREADY applied
    //      correlation-budgeted BMA, GOES/METAR Kalman assimilation, and OOS conformal spread!
    //      Blend it with physical `pp-raycast` (`has_corridor_raycast`) without running a second
    //      calibration pass.
    //    - Otherwise (legacy/Open-Meteo-only calls), run `calibrate_transmittance` once with TRUE `true_lead_h`!
    if !precip_lock {
        if let Some(cd) = consensus_diag {
            let ct = &cd.calibrated_transmittance;
            let cd_w = if has_corridor_raycast {
                0.42
            } else {
                0.78
            };
            let p50_c = gate_q[1] * (1.0 - cd_w) + ct.p50_pct * cd_w;
            let p10_c = (gate_q[0] * (1.0 - cd_w) + ct.p10_pct * cd_w).min(p50_c);
            let p90_c = (gate_q[2] * (1.0 - cd_w) + ct.p90_pct * cd_w).max(p50_c);
            gate_q = [
                p10_c.clamp(1.0, 99.0),
                p50_c.clamp(1.0, 99.0),
                p90_c.clamp(1.0, 99.0),
            ];
        } else if sat_w < 0.35 {
            let spread_ratio = (1.0 + consensus.spread_cloud_pct / 50.0).clamp(0.65, 2.2);
            let cal = crate::calibration::calibrate_transmittance(
                gate_q[0] as f64,
                gate_q[1] as f64,
                gate_q[2] as f64,
                low_q[1] as f64,
                mid_q[1] as f64,
                high_q[1] as f64,
                is_coastal,
                true_lead_h as f64,
                spread_ratio,
            );
            let cal_w = (1.0 - sat_w / 0.35) * 0.40;
            let p50_c = gate_q[1] * (1.0 - cal_w) + cal.p50_pct * cal_w;
            let p10_c = (gate_q[0] * (1.0 - cal_w) + cal.p10_pct * cal_w).min(p50_c);
            let p90_c = (gate_q[2] * (1.0 - cal_w) + cal.p90_pct * cal_w).max(p50_c);
            gate_q = [
                p10_c.clamp(1.0, 99.0),
                p50_c.clamp(1.0, 99.0),
                p90_c.clamp(1.0, 99.0),
            ];
        }
    }

    // Soften comonotonic worst-tail stacking on P10
    let p10_mid = mid_q[1] + (mid_q[2] - mid_q[1]) * 0.78;
    let p10_high = high_q[1] + (high_q[2] - high_q[1]) * 0.72;
    let p10_prec = prec_q[1] + (prec_q[2] - prec_q[1]) * 0.82;

    // P10 (Pessimistic 10th percentile for photography light)
    let (visual_p10, pk10) = synthesize_continuous_visual_state(
        surface,
        target_elev_m,
        low_q[2],
        p10_mid,
        p10_high,
        p10_prec,
        (snow_cm as f32) * 1.15,
        ground_snow_m,
        (surface.precip_prob_pct as f32 + 10.0 * (1.0 - sat_w * 0.4)).clamp(0.0, 100.0),
        gate_q[0],
        snow_line_m,
        wind_east_ms,
        wind_north_ms,
        (aod_550 * 1.15).min(1.8),
        sky_fire_score * 0.55,
        beam_rgb,
        (fused_fog_density * 1.15).min(0.92),
        metar_ceiling_asl_m,
        inversion_top_m,
        above_inversion,
        is_thunder,
    );

    // P50 (Best Estimate — Continuous Expected Combination of All Physical Conditions)
    let (visual_p50, pk50) = synthesize_continuous_visual_state(
        surface,
        target_elev_m,
        low_q[1],
        mid_q[1],
        high_q[1],
        prec_q[1],
        snow_cm as f32,
        ground_snow_m,
        surface.precip_prob_pct as f32,
        gate_q[1],
        snow_line_m,
        wind_east_ms,
        wind_north_ms,
        aod_550,
        sky_fire_score,
        beam_rgb,
        fused_fog_density,
        metar_ceiling_asl_m,
        inversion_top_m,
        above_inversion,
        is_thunder,
    );

    // P90 (Optimistic 90th percentile for photography light).
    // For NightAstro, clearest sky (`high_q[0]`) is optimistic; for Golden Hour, optimal ~52% cirrus is optimistic.
    let p90_high = if light_phase_mode == LightPhaseMode::NightAstro {
        high_q[0]
    } else if high_q[1] < 52.0 {
        high_q[2].min(64.0).max(high_q[1])
    } else if high_q[1] > 72.0 {
        high_q[0].max(48.0).min(high_q[1])
    } else {
        high_q[1]
    };
    let (visual_p90, pk90) = synthesize_continuous_visual_state(
        surface,
        target_elev_m,
        low_q[0],
        mid_q[0],
        p90_high,
        prec_q[0],
        (snow_cm as f32) * 0.45,
        ground_snow_m,
        (surface.precip_prob_pct as f32 - 15.0 * (1.0 - sat_w * 0.4)).clamp(0.0, 100.0),
        gate_q[2],
        snow_line_m,
        wind_east_ms,
        wind_north_ms,
        (aod_550 * 0.90).max(0.04),
        (sky_fire_score * 1.15).min(100.0),
        beam_rgb,
        (fused_fog_density * 0.65).clamp(0.0, 0.90),
        metar_ceiling_asl_m,
        inversion_top_m,
        above_inversion,
        false,
    );

    let raw_q10 = eval_with(
        &visual_p10,
        pk10,
        low_q[2],
        p10_mid,
        p10_high,
        (surface.precip_prob_pct as f32 + 10.0).min(100.0),
    );
    let raw_q50 = eval_with(
        &visual_p50,
        pk50,
        low_q[1],
        mid_q[1],
        high_q[1],
        surface.precip_prob_pct as f32,
    );
    let raw_q90 = eval_with(
        &visual_p90,
        pk90,
        low_q[0],
        mid_q[0],
        p90_high,
        (surface.precip_prob_pct as f32 - 15.0).max(0.0),
    );

    let quality_p50 = raw_q50;
    let quality_p10 = raw_q10.min(quality_p50);
    let quality_p90 = raw_q90.max(quality_p50);

    // Diagnose model consensus & primary uncertainty driver in plain English
    let low_span = (low_q[2] - low_q[0]).abs();
    let mid_span = (mid_q[2] - mid_q[0]).abs();
    let gate_span = (gate_q[2] - gate_q[0]).abs();
    let prec_span = (prec_q[2] - prec_q[0]).abs();
    let base_agree = 100.0 - consensus.spread_cloud_pct as f32 * 0.72 - gate_span * 0.25;
    let model_agreement_pct = (base_agree + sat_w * 28.0 + metar_w * 18.0)
        .clamp(22.0, 98.0)
        .round();

    let satellite_delta = active_goes.map(|g| {
        let delta = pre_metar_score as i16 - raw_model_p50_score as i16;
        SatelliteFusionDelta {
            satellite_label: g.satellite.short_name().to_string(),
            scan_age_minutes: g.scan_age_minutes,
            lead_hours: g.lead_hours,
            fusion_weight: sat_w,
            raw_model_p50_score,
            fused_p50_score: pre_metar_score,
            score_delta: delta,
            gate_trans_sat_pct: g.gate_transmittance_pct,
            callout: g.summary_line.clone(),
        }
    });

    let metar_delta = active_metar.map(|m| {
        let delta = quality_p50 as i16 - pre_metar_score as i16;
        let callout = if delta >= 5 {
            format!(
                "{} ({}m ago) clearer than NWP ({:+} pts)",
                m.station_id, m.obs_age_minutes, delta
            )
        } else if delta <= -5 {
            format!(
                "{} ({}m ago) lower ceiling/vis than NWP ({:+} pts)",
                m.station_id, m.obs_age_minutes, delta
            )
        } else {
            format!(
                "{} ({}m ago) confirms model sky conditions",
                m.station_id, m.obs_age_minutes
            )
        };
        MetarFusionDelta {
            station_id: m.station_id.clone(),
            distance_km: m.distance_km,
            obs_age_min: m.obs_age_minutes,
            fusion_weight: metar_w,
            measured_summary: m.compact_summary(),
            score_delta: delta,
            callout,
        }
    });

    let n_models = consensus.model_names.len().max(1);
    let uncertainty_driver = if let Some(ref sd) = satellite_delta {
        if sd.score_delta >= 5 {
            format!(
                "{} live nowcast ({:.0}% wt) upgraded light {:+} pts vs {} models",
                sd.satellite_label,
                sd.fusion_weight * 100.0,
                sd.score_delta,
                n_models
            )
        } else if sd.score_delta <= -5 {
            format!(
                "{} live nowcast ({:.0}% wt) downgraded light {:+} pts vs {} models",
                sd.satellite_label,
                sd.fusion_weight * 100.0,
                sd.score_delta,
                n_models
            )
        } else {
            format!(
                "{} live nowcast ({:.0}% wt) confirms {} model consensus",
                sd.satellite_label,
                sd.fusion_weight * 100.0,
                n_models
            )
        }
    } else if let Some(ref md) = metar_delta {
        md.callout.clone()
    } else if quality_p90.saturating_sub(quality_p10) <= 14 {
        format!(
            "High consensus across {} models ({:.0}% agreement) — narrow outcome range",
            n_models, model_agreement_pct
        )
    } else if low_span >= 28.0 && low_span >= mid_span {
        format!(
            "Models split on low stratus/marine deck ({:.0}%–{:.0}%) across {} models",
            low_q[0], low_q[2], n_models
        )
    } else if prec_span >= 0.8 {
        format!(
            "Precip timing uncertainty ({:.1}–{:.1} mm/hr) drives the p10–p90 swing",
            prec_q[0], prec_q[2]
        )
    } else if gate_span >= 28.0 {
        format!(
            "Upwind horizon light-gate opening ({:.0}%–{:.0}%) is the decisive swing factor",
            gate_q[0], gate_q[2]
        )
    } else {
        format!(
            "Mid/high cloud canvas spread (M {:.0}–{:.0}% · H {:.0}–{:.0}%) across {} models",
            mid_q[0], mid_q[2], high_q[0], high_q[2], n_models
        )
    };

    ProbabilisticForecast {
        quality_p10,
        quality_p50,
        quality_p90,
        cloud_low_p10_50_90: low_q,
        cloud_mid_p10_50_90: mid_q,
        cloud_high_p10_50_90: high_q,
        precip_mm_p10_50_90: prec_q,
        gate_trans_p10_50_90: gate_q,
        model_agreement_pct,
        uncertainty_driver,
        satellite_delta,
        metar_delta,
        visual_p10,
        visual_p50,
        visual_p90,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_why_this_score(
    surface: &HourlySurfacePoint,
    target_elev_m: f64,
    precip_kind: PrecipKind,
    visual_state: &WeatherVisualState,
    consensus: &ModelConsensus,
    aod_550: f32,
    smoke_regime: SmokeRegime,
    corridor_blocker_km: Option<f32>,
    dominant_blocker: Option<&pp_raycast::CorridorBlockerAttribution>,
    gate_p50_pct: f32,
    above_inversion: bool,
    light_phase_mode: LightPhaseMode,
    beam_color_kelvin: Option<f64>,
    chappuis_rose_index: f64,
    terrain_horizon_el_deg: Option<f32>,
    terrain_disk_frac: f32,
    sun_el_deg: f32,
) -> WhyThisScore {
    let low = if above_inversion {
        (surface.cloud_low_pct as f32) * 0.15
    } else {
        surface.cloud_low_pct as f32
    };
    let mid = surface.cloud_mid_pct as f32;
    let high = surface.cloud_high_pct as f32;

    let horizon_gate_pct = (visual_state.direct_transmittance * 100.0)
        .round()
        .clamp(0.0, 100.0) as u8;

    let cloud_canvas_pct = if light_phase_mode == LightPhaseMode::NightAstro {
        // For astrophotography, "canvas" represents sky openness for stars (`100 - total_cloud`)
        let eff_tot = low.max(mid).max(high * 0.75);
        (100.0 - eff_tot).round().clamp(0.0, 100.0) as u8
    } else {
        let high_canvas = crate::troposphere::smooth_high_cloud_canvas(high);
        let mid_canvas = crate::troposphere::smooth_mid_cloud_canvas(mid);
        let low_suppress = (1.0 - ((low - 35.0).max(0.0) / 65.0) * 0.72).clamp(0.15, 1.0);
        ((high_canvas * 0.58 + mid_canvas * 0.42) * low_suppress * 100.0)
            .round()
            .clamp(0.0, 100.0) as u8
    };

    let clarity_pct = SmokeRegime::clarity_pct(aod_550, surface.pm2_5_ugm3, surface.visibility_m);
    let smoke_badge = smoke_regime.short_badge(aod_550, surface.pm2_5_ugm3, surface.us_aqi);

    // Individual NWP model quality votes
    let mut model_votes = Vec::with_capacity(consensus.model_names.len());
    for (idx, name) in consensus.model_names.iter().enumerate() {
        let short_name = if name.contains("HRRR") || name.contains("Best") {
            "HRRR"
        } else if name.contains("NBM") {
            "NBM"
        } else if name.contains("NAM") {
            "NAM"
        } else if name.contains("AIFS") {
            "AIFS"
        } else if name.contains("ECMWF") || name.contains("IFS") {
            "ECMWF"
        } else if name.contains("GFS") {
            "GFS"
        } else if name.contains("HRDPS") {
            "HRDPS"
        } else if name.contains("GEM") {
            "GEM"
        } else if name.contains("MET") {
            "MET"
        } else if name.contains("ICON") {
            "ICON"
        } else {
            name.as_str()
        };
        let ml = consensus
            .cloud_low_pcts
            .get(idx)
            .copied()
            .unwrap_or(surface.cloud_low_pct);
        let mm = consensus
            .cloud_mid_pcts
            .get(idx)
            .copied()
            .unwrap_or(surface.cloud_mid_pct);
        let mh = consensus
            .cloud_high_pcts
            .get(idx)
            .copied()
            .unwrap_or(surface.cloud_high_pct);
        let mt = consensus
            .cloud_total_pcts
            .get(idx)
            .copied()
            .unwrap_or(ml.max(mm).max(mh));
        let mp = consensus.precip_mm_vals.get(idx).copied().unwrap_or(0.0);

        let mut m_surf = surface.clone();
        m_surf.cloud_low_pct = ml;
        m_surf.cloud_mid_pct = mm;
        m_surf.cloud_high_pct = mh;
        m_surf.cloud_total_pct = mt;
        m_surf.precip_mm_hr = mp;

        let ml_opt = if above_inversion { ml * 0.15 } else { ml };
        let local_tau = (ml_opt / 100.0) * 2.15
            + (mm / 100.0) * 1.35
            + (mh / 100.0) * 0.28
            + (mp * 0.7).min(2.0);
        let local_trans = (-local_tau * 0.58).exp().clamp(0.02, 1.0) as f32;
        let model_trans = (0.55 * (gate_p50_pct / 100.0).clamp(0.02, 1.0) + 0.45 * local_trans)
            .clamp(0.02, 1.0);
        let m_pk = if mp >= 0.4 {
            if matches!(
                precip_kind,
                PrecipKind::Snow | PrecipKind::HeavySnow | PrecipKind::MixedSnowRain
            ) {
                PrecipKind::Snow
            } else {
                PrecipKind::Rain
            }
        } else {
            PrecipKind::None
        };
        let (vote_sc, _, _) = evaluate_light_quality(
            &m_surf,
            target_elev_m,
            m_pk,
            model_trans,
            visual_state.sky_fire_intensity * 100.0,
            visual_state.fog_density,
            aod_550,
            above_inversion,
            light_phase_mode,
            beam_color_kelvin,
            chappuis_rose_index,
        );
        model_votes.push((short_name.to_string(), vote_sc));
    }

    let primary_driver = if smoke_regime == SmokeRegime::HeavySmoke {
        format!(
            "Heavy smoke plume (PM2.5 {:.0} µg/m³ · AOD {:.2}) washes out horizon contrast",
            surface.pm2_5_ugm3, aod_550
        )
    } else if precip_kind != PrecipKind::None && visual_state.direct_transmittance < 0.28 {
        format!(
            "Active precip deck blocks {}% of direct sun beam",
            100u8.saturating_sub(horizon_gate_pct)
        )
    } else if light_phase_mode == LightPhaseMode::NightAstro {
        format!(
            "{}% clear star sky · {}% atmospheric transparency (AOD {:.2})",
            cloud_canvas_pct, clarity_pct, aod_550
        )
    } else if sun_el_deg > 0.0 && terrain_disk_frac < 0.35 {
        let hor_deg = terrain_horizon_el_deg.unwrap_or(sun_el_deg + 1.0);
        if cloud_canvas_pct >= 50 && horizon_gate_pct >= 50 {
            format!(
                "In local ridge shadow (horizon {:.1}°) — direct beam blocked, {}% overhead cloud canvas still catches alpenglow",
                hor_deg, cloud_canvas_pct
            )
        } else {
            format!(
                "In local ridge shadow (horizon {:.1}°) — direct sun blocked behind terrain ridge",
                hor_deg
            )
        }
    } else if let Some(bl) = dominant_blocker.filter(|_| horizon_gate_pct < 55) {
        format!("{} ({}% gate survival)", bl.summary, horizon_gate_pct)
    } else if let Some(km) = corridor_blocker_km.filter(|_| horizon_gate_pct < 52) {
        format!(
            "Cloud wall ~{:.0} km along solar corridor dims horizon gate ({}%)",
            km, horizon_gate_pct
        )
    } else if above_inversion && surface.cloud_low_pct >= 45.0 {
        format!(
            "Summit clears inversion lid above valley stratus ({}% direct sun)",
            horizon_gate_pct
        )
    } else if smoke_regime == SmokeRegime::LightCrimsonBoost && horizon_gate_pct >= 45 {
        format!(
            "Light aerosol haze boosts crimson Mie scatter through {}% open gate",
            horizon_gate_pct
        )
    } else if light_phase_mode.is_golden_hour() && horizon_gate_pct >= 62 && cloud_canvas_pct >= 52 {
        if let Some(k) = beam_color_kelvin.filter(|&k| k <= 3200.0) {
            format!(
                "Open {}% gate ({:.0}K warm beam) lighting {}% upper cloud canvas",
                horizon_gate_pct, k, cloud_canvas_pct
            )
        } else {
            format!(
                "Open {}% horizon gate lighting {}% upper cloud canvas",
                horizon_gate_pct, cloud_canvas_pct
            )
        }
    } else if horizon_gate_pct >= 68 && cloud_canvas_pct < 24 {
        format!(
            "Open {}% horizon gate — crisp terrain lighting, sparse sky clouds",
            horizon_gate_pct
        )
    } else if horizon_gate_pct < 38 {
        format!(
            "Closed {}% horizon gate — low/mid deck limits direct beam",
            horizon_gate_pct
        )
    } else {
        format!(
            "Balanced {}% horizon gate · {}% cloud canvas · {}% air clarity",
            horizon_gate_pct, cloud_canvas_pct, clarity_pct
        )
    };

    WhyThisScore {
        horizon_gate_pct,
        cloud_canvas_pct,
        clarity_pct,
        primary_driver,
        model_votes,
        smoke_badge,
    }
}

/// Phase-aware photographic lighting quality scorer supporting Sunrise/Sunset Golden Hour,
/// Daytime Dramatic Light, and Night/Astro clarity, with smooth C1 cloud-canvas & clear-sky
/// transitions, cloud-sea breakout support, and Chappuis/Kelvin spectral warmth.
#[allow(clippy::too_many_arguments)]
fn evaluate_light_quality(
    surface: &HourlySurfacePoint,
    _target_elev_m: f64,
    precip_kind: PrecipKind,
    direct_trans: f32,
    sky_fire_score: f32,
    fog_density: f32,
    aod_550: f32,
    above_inversion: bool,
    phase_mode: LightPhaseMode,
    beam_color_kelvin: Option<f64>,
    chappuis_rose_index: f64,
) -> (u8, SunsetQualityGrade, String) {
    let raw_low = surface.cloud_low_pct as f32;
    let low = if above_inversion {
        raw_low * 0.12
    } else {
        raw_low
    };
    let mid = surface.cloud_mid_pct as f32;
    let high = surface.cloud_high_pct as f32;
    let total = if above_inversion {
        low.max(mid).max(high)
    } else {
        surface.cloud_total_pct as f32
    };
    let gate_pct = (direct_trans * 100.0).clamp(0.0, 100.0);

    // 1. Active storm / snow / heavy rain -> guaranteed Dud
    if matches!(
        precip_kind,
        PrecipKind::HeavyRain | PrecipKind::HeavySnow | PrecipKind::Thunderstorm
    ) {
        return (
            10,
            SunsetQualityGrade::Dud,
            format!(
                "Storm ceiling blocks {:.0}% of direct sunlight — dark, shadowless diffuse storm conditions",
                100.0 - gate_pct
            ),
        );
    }
    if precip_kind != PrecipKind::None && total >= 80.0 {
        let sc = (8.0 + direct_trans * 28.0).clamp(8.0, 26.0).round() as u8;
        return (
            sc,
            SunsetQualityGrade::Dud,
            format!(
                "{:.0}% overcast with active precip ({:.0}% beam survival) — muted dim conditions",
                total, gate_pct
            ),
        );
    }
    if !above_inversion && fog_density >= 0.60 && direct_trans < 0.25 {
        return (
            16,
            SunsetQualityGrade::Dud,
            "Socked inside marine/valley fog layer — climb above the inversion top for clear views"
                .to_string(),
        );
    }

    let smoke_regime = SmokeRegime::classify(aod_550, surface.pm2_5_ugm3);

    // --- NIGHT / ASTROPHOTOGRAPHY MODE ---
    if phase_mode == LightPhaseMode::NightAstro {
        let astro_block = (low * 0.95 + mid * 0.85 + high * 0.45).clamp(0.0, 100.0);
        let sky_open = (100.0 - astro_block) / 100.0;
        let mut score = 8.0 + sky_open * 82.0;
        if aod_550 <= 0.14 && surface.rh_pct < 75.0 {
            score += 6.0;
        } else if aod_550 > 0.25 {
            score -= (smoothstep_f32(0.25, 1.20, aod_550) * 40.0).clamp(0.0, 40.0);
        }
        if surface.precip_prob_pct >= 40.0 {
            score -= ((surface.precip_prob_pct as f32) - 35.0) * 0.55;
        }
        let final_sc = score.clamp(6.0, 98.0).round() as u8;
        let grade = SunsetQualityGrade::from_score(final_sc);
        let summary = match grade {
            SunsetQualityGrade::Spectacular | SunsetQualityGrade::Great => format!(
                "Transparent dark sky ({:.0}% open, AOD {:.2}) — prime Milky Way & starlight clarity",
                sky_open * 100.0,
                aod_550
            ),
            SunsetQualityGrade::Good => format!(
                "Mostly clear night ({:.0}% open) — solid stargazing between light cloud wisps",
                sky_open * 100.0
            ),
            SunsetQualityGrade::Fair => format!(
                "Broken night clouds ({:.0}% open) — intermittent star breaks",
                sky_open * 100.0
            ),
            SunsetQualityGrade::Dud => format!(
                "Overcast night deck ({:.0}% cloud cover) — stars obscured",
                astro_block
            ),
        };
        return (final_sc, grade, summary);
    }

    // --- DAYTIME DRAMATIC LIGHT MODE ---
    if phase_mode == LightPhaseMode::DaytimeLight {
        let mid_drama = crate::troposphere::smooth_mid_cloud_canvas(mid);
        let high_drama = crate::troposphere::smooth_high_cloud_canvas(high);
        let low_penalty = smoothstep_f32(22.0, 95.0, low) * 34.0;
        let mut score = 18.0 + direct_trans * 54.0;
        score += (mid_drama * 14.0 + high_drama * 8.0) * (0.25 + 0.75 * direct_trans);
        if aod_550 <= 0.14 && surface.rh_pct < 75.0 {
            score += 7.0;
        } else if aod_550 > 0.35 {
            score -= (smoothstep_f32(0.35, 1.40, aod_550) * 42.0).clamp(0.0, 42.0);
        }
        if above_inversion && raw_low >= 45.0 {
            score += 6.0;
        }
        score -= low_penalty;
        if surface.precip_prob_pct >= 50.0 {
            score -= ((surface.precip_prob_pct as f32) - 40.0) * 0.55;
        }
        if total >= 88.0 && direct_trans < 0.25 {
            score = score.min(28.0);
        }
        let final_sc = score.clamp(6.0, 96.0).round() as u8;
        let grade = SunsetQualityGrade::from_score(final_sc);
        let summary = match grade {
            SunsetQualityGrade::Spectacular | SunsetQualityGrade::Great => format!(
                "Crisp sculpted daylight ({:.0}% sun) with dramatic cloud texture (M {:.0}% · H {:.0}%)",
                gate_pct, mid, high
            ),
            SunsetQualityGrade::Good => format!(
                "Clean daytime light ({:.0}% sun) — dependable contrast and visibility",
                gate_pct
            ),
            SunsetQualityGrade::Fair => format!(
                "Filtered softbox daylight ({:.0}% sun) — even shadows for forests and waterfalls",
                gate_pct
            ),
            SunsetQualityGrade::Dud => format!(
                "Heavy overcast blocks {:.0}% of direct sunlight — flat, muted midday contrast",
                100.0 - gate_pct
            ),
        };
        return (final_sc, grade, summary);
    }

    // --- SUNRISE / SUNSET GOLDEN HOUR MODE ---
    // Smooth, C1-continuous overhead cloud canvas (no inverted cliffs!)
    let high_canvas = crate::troposphere::smooth_high_cloud_canvas(high);
    let mid_canvas = crate::troposphere::smooth_mid_cloud_canvas(mid);
    let low_penalty = smoothstep_f32(22.0, 96.0, low) * 38.0;

    // Base score: horizon light gate (46 pts) + overhead cloud canvas (42 pts) + clarity/smoke + sky-fire (8 pts)
    let mut score = 10.0 + direct_trans * 46.0;
    score += (high_canvas * 24.0 + mid_canvas * 18.0) * (0.20 + 0.80 * direct_trans);
    score += (sky_fire_score / 100.0).clamp(0.0, 1.0) * 8.0 * direct_trans;

    // Spectral warmth & Chappuis ozone alpenglow bonus from `pp-raycast` when direct beam survives!
    if direct_trans >= 0.30 {
        let kelvin_bonus = beam_color_kelvin
            .map(|k| ((3800.0 - k) / 1600.0).clamp(0.0, 1.0) as f32 * 2.5)
            .unwrap_or(0.0);
        let rose_bonus = (chappuis_rose_index as f32 * 2.0).clamp(0.0, 2.0);
        score += (kelvin_bonus + rose_bonus) * direct_trans;
    }

    // Cloud-sea breakout bonus: clear summit overlooking a glowing marine/valley stratus deck!
    if above_inversion && raw_low >= 45.0 && direct_trans >= 0.50 {
        score += 7.0;
    }

    // Smooth dust-aware aerosol / wildfire smoke physics
    match smoke_regime {
        SmokeRegime::Clean => {
            if aod_550 <= 0.14 && surface.rh_pct < 78.0 {
                score += 7.0;
            }
        }
        SmokeRegime::LightCrimsonBoost => {
            let delta = SmokeRegime::burn_score_delta_with_dust(
                aod_550,
                surface.pm2_5_ugm3,
                surface.dust_ugm3,
            ) as f32;
            score += delta * (0.35 + 0.65 * direct_trans);
        }
        SmokeRegime::ModerateHaze | SmokeRegime::HeavySmoke => {
            score += SmokeRegime::burn_score_delta_with_dust(
                aod_550,
                surface.pm2_5_ugm3,
                surface.dust_ugm3,
            ) as f32;
        }
    }

    // Smooth bluebird clear-sky blend (eliminates the 17-point jump at high=15% / low=12%!).
    // 0% bluebird with open horizon settles cleanly into Good (66..73) — crisp terrain alpenglow
    // without falsely claiming Spectacular sky fire.
    let bluebird_w = (1.0 - smoothstep_f32(6.0, 22.0, low))
        * (1.0 - smoothstep_f32(6.0, 22.0, mid))
        * (1.0 - smoothstep_f32(8.0, 24.0, high))
        * smoothstep_f32(0.55, 0.78, direct_trans);
    let bluebird = bluebird_w >= 0.55;
    if bluebird_w > 0.01
        && matches!(
            smoke_regime,
            SmokeRegime::Clean | SmokeRegime::LightCrimsonBoost
        )
        && !above_inversion
    {
        let bluebird_target = (65.0 + direct_trans * 8.0).clamp(64.0, 73.0);
        score = score * (1.0 - bluebird_w) + bluebird_target * bluebird_w;
    }

    score -= low_penalty;
    if surface.precip_prob_pct >= 50.0 {
        score -= ((surface.precip_prob_pct as f32) - 40.0) * 0.55;
    }
    if total >= 88.0 && direct_trans < 0.25 {
        score = score.min(26.0);
    }

    let final_sc = score.clamp(6.0, 98.0).round() as u8;
    let grade = SunsetQualityGrade::from_score(final_sc);
    let phase_word = if phase_mode == LightPhaseMode::SunriseGolden {
        "sunrise"
    } else {
        "sunset"
    };

    let summary = match grade {
        SunsetQualityGrade::Spectacular => format!(
            "All-time sky-fire setup: {:.0}% open horizon gate under {:.0}% high / {:.0}% mid cloud canvas",
            gate_pct, high, mid
        ),
        SunsetQualityGrade::Great => {
            if above_inversion && raw_low >= 45.0 {
                format!(
                    "Cloud-sea breakout: clear summit ({:.0}% beam) above {:.0}% valley stratus",
                    gate_pct, raw_low
                )
            } else {
                format!(
                    "Rich golden/crimson color: {:.0}% horizon beam lighting {:.0}% mid/{:.0}% high clouds",
                    gate_pct, mid, high
                )
            }
        }
        SunsetQualityGrade::Good => {
            if bluebird {
                format!(
                    "Clean bluebird {} ({:.0}% direct sun) — crisp warm alpenglow on terrain, minimal sky clouds",
                    phase_word, gate_pct
                )
            } else {
                format!(
                    "Pleasant golden breaks ({:.0}% direct beam) with L/M/H {:.0}/{:.0}/{:.0}% clouds",
                    gate_pct, low, mid, high
                )
            }
        }
        SunsetQualityGrade::Fair => format!(
            "Partly veiled sky ({:.0}% beam survival) — muted pastel glow & softer shadows",
            gate_pct
        ),
        SunsetQualityGrade::Dud => format!(
            "Thick cloud deck blocks {:.0}% of direct sunlight — flat, dim diffuse grey twilight",
            100.0 - gate_pct
        ),
    };

    (final_sc, grade, summary)
}

/// Shared continuous golden-hour scorer used by `hunt.rs` regional light hunting so regional
/// rankings share the EXACT same smooth cloud-canvas, horizon-gate, smoke AOD, and precip
/// physics as `verdict.rs` (zero 24.7-pt `cloud_low = 74%` cliffs or bluebird precip bypasses!).
#[allow(clippy::too_many_arguments)]
pub fn score_corridor_window_continuous(
    local_low_pct: f32,
    local_mid_pct: f32,
    local_high_pct: f32,
    corridor_gate_trans_pct: f32,
    precip_mm_hr: f32,
    precip_prob_pct: f32,
    wmo_code: i32,
    aod_550: f32,
    visibility_m: f32,
    target_elev_m: f64,
    phase_mode: LightPhaseMode,
) -> (u8, SunsetQualityGrade, String) {
    let mut surf = HourlySurfacePoint {
        cloud_low_pct: local_low_pct.clamp(0.0, 100.0) as f64,
        cloud_mid_pct: local_mid_pct.clamp(0.0, 100.0) as f64,
        cloud_high_pct: local_high_pct.clamp(0.0, 100.0) as f64,
        cloud_total_pct: local_low_pct
            .max(local_mid_pct)
            .max(local_high_pct)
            .clamp(0.0, 100.0) as f64,
        precip_mm_hr: precip_mm_hr.max(0.0) as f64,
        precip_prob_pct: precip_prob_pct.clamp(0.0, 100.0) as f64,
        weather_code: wmo_code,
        visibility_m: visibility_m.max(100.0) as f64,
        aod_550: aod_550.clamp(0.04, 2.5),
        rh_pct: 62.0,
        ..Default::default()
    };
    let (_, _, mut pk) = wmo_weather_label(wmo_code);
    if pk == PrecipKind::None && precip_mm_hr >= 0.25 {
        pk = if precip_mm_hr >= 3.5 {
            PrecipKind::HeavyRain
        } else {
            PrecipKind::Rain
        };
    } else if pk == PrecipKind::None && precip_mm_hr >= 0.08 {
        pk = PrecipKind::Drizzle;
    }
    if matches!(pk, PrecipKind::Thunderstorm) {
        surf.cloud_total_pct = surf.cloud_total_pct.max(75.0);
    }
    let gate_t = (corridor_gate_trans_pct / 100.0).clamp(0.02, 1.0);
    let local_tau = (local_low_pct / 100.0) * 1.9
        + (local_mid_pct / 100.0) * 1.15
        + (local_high_pct / 100.0) * 0.22
        + (precip_mm_hr * 0.7).min(2.0);
    let local_t = (-local_tau * 0.58).exp().clamp(0.02, 1.0);
    let direct_trans = (0.65 * gate_t + 0.35 * local_t).clamp(0.02, 1.0);
    let fog_density = if visibility_m < 2500.0 {
        ((2500.0 - visibility_m) / 2200.0).clamp(0.25, 0.90)
    } else {
        0.0
    };
    let canvas_fire = (crate::troposphere::smooth_high_cloud_canvas(local_high_pct) * 0.65
        + crate::troposphere::smooth_mid_cloud_canvas(local_mid_pct) * 0.45)
        * direct_trans
        * 100.0;

    evaluate_light_quality(
        &surf,
        target_elev_m,
        pk,
        direct_trans,
        canvas_fire.clamp(0.0, 100.0),
        fog_density,
        aod_550.clamp(0.04, 2.5),
        false,
        phase_mode,
        None,
        0.0,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_point(code: i32, precip: f64, temp_c: f64) -> HourlySurfacePoint {
        HourlySurfacePoint {
            time_iso: "2026-11-30T17:00".into(),
            temp_c,
            dewpoint_c: temp_c - 1.5,
            rh_pct: 88.0,
            cloud_total_pct: 85.0,
            cloud_low_pct: 70.0,
            cloud_mid_pct: 60.0,
            cloud_high_pct: 40.0,
            precip_prob_pct: 75.0,
            precip_mm_hr: precip,
            rain_mm_hr: if temp_c > 1.0 { precip } else { 0.0 },
            snowfall_cm_hr: if temp_c <= 1.0 { precip * 0.8 } else { 0.0 },
            weather_code: code,
            wind_speed_kmh: 22.0,
            wind_gust_kmh: 48.0,
            wind_dir_deg: 270.0,
            visibility_m: 6000.0,
            freezing_level_m: 2200.0,
            cape_jkg: 0.0,
            pbl_height_m: 900.0,
            ..Default::default()
        }
    }

    #[test]
    fn test_inclement_rain_and_snow_verdicts() {
        let cons = ModelConsensus {
            model_names: vec!["HRRR".into(), "IFS".into()],
            cloud_total_pcts: vec![85.0, 80.0],
            precip_mm_vals: vec![3.0, 2.5],
            spread_cloud_pct: 5.0,
            ..Default::default()
        };
        let rain_pt = sample_point(63, 3.2, 8.0);
        let rv = synthesize_verdict(&rain_pt, 1200.0, None, None, &cons, None, None, None, None, None);
        assert_eq!(rv.visual_state.precip_kind, PrecipKind::Rain);
        assert!(rv.visual_state.rain_intensity > 0.45);
        assert!(rv.visual_state.surface_wetness > 0.45);
        assert!(rv.hazards.iter().any(|h| h.short_label.contains("Rain")));
        assert!(rv.hazards.iter().any(|h| h.short_label.contains("Gusts")));

        let snow_pt = sample_point(73, 2.4, -2.5);
        let sv = synthesize_verdict(&snow_pt, 2600.0, None, None, &cons, None, None, None, None, None);
        assert_eq!(sv.visual_state.precip_kind, PrecipKind::Snow);
        assert!(sv.visual_state.snow_intensity > 0.4);
        assert!(sv.hazards.iter().any(|h| h.short_label.contains("Snow")));
    }

    #[test]
    fn test_snow_showers_sunset_is_dark_diffuse_dud_not_golden_sunset() {
        // Reproduces Half Dome screenshot: 35°F, 100% cloud cover, light snow showers!
        let mut pt = sample_point(71, 0.3, 1.5);
        pt.cloud_total_pct = 100.0;
        pt.cloud_low_pct = 85.0;
        pt.cloud_mid_pct = 95.0;
        pt.cloud_high_pct = 90.0;
        pt.precip_prob_pct = 15.0;
        pt.snowfall_cm_hr = 0.25;
        let cons = ModelConsensus {
            model_names: vec!["HRRR".into()],
            cloud_total_pcts: vec![100.0],
            precip_mm_vals: vec![0.3],
            spread_cloud_pct: 5.0,
            ..Default::default()
        };
        let v = synthesize_verdict(&pt, 2690.0, None, None, &cons, None, None, None, None, None);
        assert_eq!(v.light_quality_grade, SunsetQualityGrade::Dud);
        assert!(v.light_quality_score <= 26, "Snow overcast sunset must be a Dud, got {}", v.light_quality_score);
        assert!(v.visual_state.storm_darkening >= 0.70, "Snow overcast must darken scene strongly, got {}", v.visual_state.storm_darkening);
        assert!(v.visual_state.direct_transmittance <= 0.14);
        assert!(v.visual_state.sky_fire_intensity <= 0.01);
        assert!(v.diffuse_fraction_pct >= 88.0, "Snow overcast must be mostly diffuse scattered light, got {}%", v.diffuse_fraction_pct);
    }

    #[test]
    fn test_sf_sunset_burner_scores_spectacular_above_bluebird_clear() {
        let cons = ModelConsensus {
            model_names: vec!["HRRR".into()],
            cloud_total_pcts: vec![45.0],
            precip_mm_vals: vec![0.0],
            spread_cloud_pct: 5.0,
            ..Default::default()
        };
        // Classic SF burner: open Pacific horizon gate + 48% high cirrus + 30% broken mid altocumulus, clean air
        let mut burner = sample_point(2, 0.0, 15.0);
        burner.cloud_total_pct = 45.0;
        burner.cloud_low_pct = 8.0;
        burner.cloud_mid_pct = 32.0;
        burner.cloud_high_pct = 50.0;
        burner.precip_prob_pct = 5.0;
        burner.rh_pct = 62.0;
        burner.visibility_m = 32000.0;

        // Bluebird 0% clouds
        let mut bluebird = burner.clone();
        bluebird.weather_code = 0;
        bluebird.cloud_total_pct = 2.0;
        bluebird.cloud_low_pct = 0.0;
        bluebird.cloud_mid_pct = 0.0;
        bluebird.cloud_high_pct = 2.0;

        let vb = synthesize_verdict(&burner, 280.0, None, None, &cons, None, None, None, None, Some(0.08));
        let vc = synthesize_verdict(&bluebird, 280.0, None, None, &cons, None, None, None, None, Some(0.08));

        assert!(
            matches!(vb.light_quality_grade, SunsetQualityGrade::Great | SunsetQualityGrade::Spectacular),
            "Open horizon + cirrus/alto canvas should be Great/Spectacular, got {:?} ({})",
            vb.light_quality_grade,
            vb.light_quality_score
        );
        assert_eq!(vc.light_quality_grade, SunsetQualityGrade::Good);
        assert!(vb.light_quality_score > vc.light_quality_score + 8);
    }

    #[test]
    fn test_probabilistic_p10_p50_p90_distribution_is_continuous_and_ordered() {
        // 4-model disagreement on SF marine stratus: HRRR & ICON clear, GFS & ECMWF socked in!
        let mut pt = sample_point(2, 0.0, 14.0);
        pt.cloud_total_pct = 52.0;
        pt.cloud_low_pct = 42.0;
        pt.cloud_mid_pct = 26.0;
        pt.cloud_high_pct = 45.0;
        pt.precip_prob_pct = 12.0;
        pt.rh_pct = 72.0;
        pt.visibility_m = 20_000.0;

        let split_cons = ModelConsensus {
            model_names: vec!["HRRR/Best".into(), "ECMWF IFS".into(), "NOAA GFS".into(), "DWD ICON".into()],
            cloud_total_pcts: vec![22.0, 86.0, 74.0, 28.0],
            cloud_low_pcts: vec![10.0, 82.0, 68.0, 14.0],
            cloud_mid_pcts: vec![25.0, 40.0, 35.0, 20.0],
            cloud_high_pcts: vec![45.0, 50.0, 48.0, 40.0],
            precip_mm_vals: vec![0.0, 0.4, 0.1, 0.0],
            spread_cloud_pct: 64.0,
            ..Default::default()
        };
        let v = synthesize_verdict(&pt, 250.0, None, None, &split_cons, None, None, None, None, Some(0.10));
        let p = &v.probabilistic;
        assert!(
            p.quality_p10 < p.quality_p50 && p.quality_p50 < p.quality_p90,
            "Expected strict ordering p10 ({}) < p50 ({}) < p90 ({}) under split models",
            p.quality_p10,
            p.quality_p50,
            p.quality_p90
        );
        assert!(
            p.visual_p10.cloud_low > p.visual_p50.cloud_low && p.visual_p50.cloud_low > p.visual_p90.cloud_low,
            "Expected continuous low-stratus progression across p10/p50/p90"
        );
        assert!(
            p.visual_p90.direct_transmittance > p.visual_p50.direct_transmittance
                && p.visual_p50.direct_transmittance > p.visual_p10.direct_transmittance
        );
        assert!(p.uncertainty_driver.contains("low stratus") || p.uncertainty_driver.contains("models"));
    }

    #[test]
    fn test_goes_nowcast_fusion_shifts_p50_and_narrows_spread() {
        use crate::goes::{GoesMotionVector, GoesSatellite};

        // Split 4-model forecast where models think SF is heavily overcast with marine stratus
        let mut pt = sample_point(3, 0.0, 14.0);
        pt.cloud_total_pct = 86.0;
        pt.cloud_low_pct = 78.0;
        pt.cloud_mid_pct = 45.0;
        pt.cloud_high_pct = 48.0;
        pt.precip_prob_pct = 15.0;
        pt.rh_pct = 78.0;
        pt.visibility_m = 14_000.0;

        let split_cons = ModelConsensus {
            model_names: vec![
                "HRRR/Best".into(),
                "ECMWF IFS".into(),
                "NOAA GFS".into(),
                "DWD ICON".into(),
            ],
            cloud_total_pcts: vec![42.0, 96.0, 90.0, 50.0],
            cloud_low_pcts: vec![28.0, 94.0, 88.0, 36.0],
            cloud_mid_pcts: vec![30.0, 62.0, 55.0, 32.0],
            cloud_high_pcts: vec![50.0, 55.0, 48.0, 45.0],
            precip_mm_vals: vec![0.0, 0.2, 0.1, 0.0],
            spread_cloud_pct: 54.0,
            ..Default::default()
        };

        let v_model = synthesize_verdict(
            &pt,
            120.0,
            None,
            None,
            &split_cons,
            None,
            None,
            None,
            None,
            Some(0.10),
        );

        // Live GOES-18 confirms the offshore Pacific horizon gate actually CLEARED with high cirrus canvas!
        let goes = GoesNowcastReport {
            satellite: GoesSatellite::Goes18West,
            data_source: "GOES-18 ABI L2".into(),
            scan_utc_iso: "2026-12-01T23:45Z".into(),
            scan_unix_secs: 1_796_168_700,
            scan_age_minutes: 4,
            origin_lat: 37.82,
            origin_lon: -122.48,
            solar_azimuth_deg: 242.0,
            solar_elevation_deg: 5.5,
            overhead_low_pct: 6.0,
            overhead_mid_pct: 22.0,
            overhead_high_pct: 52.0,
            corridor_now: Vec::new(),
            corridor_advected: Vec::new(),
            gate_transmittance_pct: 88.0,
            cloud_edge_distance_km: Some(45.0),
            clearing_approaching: Some(true),
            edge_eta_minutes: Some(35),
            motion: GoesMotionVector {
                east_ms: 8.0,
                north_ms: 1.0,
                speed_mph: 18.0,
                direction_from_deg: 263.0,
                used_optical_flow: true,
                low_wind_ms: None,
                mid_wind_ms: None,
                high_wind_ms: None,
            },
            lead_hours: 0.5,
            fusion_weight: 0.74,
            summary_line: "GOES-18 (4m ago): Clearing edge 45 km W · arriving in ~35m".into(),
            radar_rgba: Vec::new(),
            radar_dim: 0,
            decoded_field: None,
        };

        let v_sat = synthesize_verdict_with_satellite(
            &pt,
            120.0,
            None,
            None,
            &split_cons,
            None,
            None,
            None,
            None,
            Some(0.10),
            Some(&goes),
        );

        let pm = &v_model.probabilistic;
        let ps = &v_sat.probabilistic;
        assert!(
            ps.quality_p10 <= ps.quality_p50 && ps.quality_p50 <= ps.quality_p90,
            "Monotonicity broken: {}/{}/{}",
            ps.quality_p10,
            ps.quality_p50,
            ps.quality_p90
        );
        assert!(
            ps.quality_p50 > pm.quality_p50 + 12,
            "Expected GOES clear gate to significantly upgrade p50 ({} -> {})",
            pm.quality_p50,
            ps.quality_p50
        );
        let low_spread_m = pm.cloud_low_p10_50_90[2] - pm.cloud_low_p10_50_90[0];
        let low_spread_s = ps.cloud_low_p10_50_90[2] - ps.cloud_low_p10_50_90[0];
        assert!(
            low_spread_s < low_spread_m,
            "Expected GOES observation to narrow low-cloud spread ({:.1} -> {:.1})",
            low_spread_m,
            low_spread_s
        );
        assert!(ps.model_agreement_pct > pm.model_agreement_pct);
        let sd = ps
            .satellite_delta
            .as_ref()
            .expect("Expected satellite_delta to be populated");
        assert_eq!(sd.satellite_label, "GOES-18");
        assert!(sd.score_delta >= 12);
    }

    #[test]
    fn test_real_snow_depth_drives_snowpack_without_false_summer_snow() {
        let cons = ModelConsensus {
            model_names: vec!["HRRR/Best".into(), "ECMWF IFS".into()],
            cloud_total_pcts: vec![15.0, 18.0],
            cloud_low_pcts: vec![5.0, 6.0],
            cloud_mid_pcts: vec![10.0, 12.0],
            cloud_high_pcts: vec![15.0, 15.0],
            precip_mm_vals: vec![0.0, 0.0],
            spread_cloud_pct: 3.0,
            ..Default::default()
        };
        // Cold dry autumn morning (0 cm snow on ground, 0 cm falling) -> NO phantom snow!
        let mut dry_cold = sample_point(0, 0.0, -1.0);
        dry_cold.cloud_total_pct = 12.0;
        dry_cold.cloud_low_pct = 5.0;
        dry_cold.cloud_mid_pct = 8.0;
        dry_cold.cloud_high_pct = 12.0;
        dry_cold.precip_prob_pct = 0.0;
        dry_cold.snowfall_cm_hr = 0.0;
        dry_cold.snow_depth_m = 0.0;
        let v_dry = synthesize_verdict(&dry_cold, 2690.0, None, None, &cons, None, None, None, None, None);
        assert!(
            v_dry.visual_state.snow_cover_factor <= 0.01,
            "Dry cold ground with 0 snow_depth_m should not render phantom snow, got {:.2}",
            v_dry.visual_state.snow_cover_factor
        );

        // Sunny winter bluebird day with 0.55 m real Sierra snowpack on ground -> rich snowpack immediately!
        let mut winter_pack = dry_cold.clone();
        winter_pack.temp_c = 4.0;
        winter_pack.snow_depth_m = 0.55;
        let v_pack = synthesize_verdict(&winter_pack, 2690.0, None, None, &cons, None, None, None, None, None);
        assert!(
            v_pack.visual_state.snow_cover_factor >= 0.85,
            "Real 0.55 m ground snowpack should drive snow_cover_factor >= 0.85 even on clear sunny day, got {:.2}",
            v_pack.visual_state.snow_cover_factor
        );
    }

    #[test]
    fn test_metar_and_smoke_fusion_adjusts_verdict() {
        use crate::metar::{MetarCloudLayer, MetarObservation};

        let cons = ModelConsensus {
            model_names: vec!["HRRR/Best".into(), "ECMWF IFS".into(), "NOAA GFS".into(), "DWD ICON".into()],
            cloud_total_pcts: vec![40.0, 42.0, 38.0, 45.0],
            cloud_low_pcts: vec![10.0, 12.0, 10.0, 14.0],
            cloud_mid_pcts: vec![30.0, 32.0, 28.0, 35.0],
            cloud_high_pcts: vec![45.0, 48.0, 42.0, 50.0],
            precip_mm_vals: vec![0.0, 0.0, 0.0, 0.0],
            spread_cloud_pct: 7.0,
            ..Default::default()
        };

        let mut pt = sample_point(2, 0.0, 15.0);
        pt.cloud_total_pct = 42.0;
        pt.cloud_low_pct = 10.0;
        pt.cloud_mid_pct = 30.0;
        pt.cloud_high_pct = 48.0;
        pt.precip_prob_pct = 5.0;
        pt.rh_pct = 58.0;
        pt.visibility_m = 28_000.0;
        pt.aod_550 = 0.08;
        pt.pm2_5_ugm3 = 5.0;

        let v_clean = synthesize_verdict_full(
            &pt,
            120.0,
            None,
            None,
            &cons,
            None,
            None,
            None,
            None,
            None,
            &SynthesisExtras::default(),
        );
        assert_eq!(v_clean.why_score.model_votes.len(), 4);
        assert!(v_clean.why_score.clarity_pct >= 85);

        // Heavy wildfire smoke degrades quality and raises Heavy Smoke hazard badge
        let mut smoky = pt.clone();
        smoky.aod_550 = 1.15;
        smoky.pm2_5_ugm3 = 110.0;
        smoky.us_aqi = 182;
        smoky.visibility_m = 4500.0;
        let v_smoke = synthesize_verdict_full(
            &smoky,
            120.0,
            None,
            None,
            &cons,
            None,
            None,
            None,
            None,
            None,
            &SynthesisExtras::default(),
        );
        assert!(
            v_smoke.light_quality_score + 15 < v_clean.light_quality_score,
            "Heavy smoke should strongly cut sunset score ({} vs clean {})",
            v_smoke.light_quality_score,
            v_clean.light_quality_score
        );
        assert!(v_smoke.hazards.iter().any(|h| h.short_label.contains("Heavy Smoke")));
        assert!(v_smoke.why_score.smoke_badge.is_some());

        // Live METAR reporting OVC 600 ft + 1.0 mi fog downgrades optimistic clear NWP nowcast
        let metar_fog = MetarObservation {
            station_id: "KSFO".into(),
            station_name: "San Francisco Intl".into(),
            distance_km: 12.0,
            station_elev_m: 4.0,
            elev_diff_m: 116.0,
            obs_time_utc: "2026-12-03T23:56Z".into(),
            obs_age_minutes: 8,
            clouds: vec![MetarCloudLayer {
                cover: "OVC".into(),
                base_agl_ft: Some(600),
                base_asl_m: Some(187.0),
            }],
            ceiling_agl_ft: Some(600),
            ceiling_asl_m: Some(187.0),
            ceilometer_max_agl_ft: None,
            sky_cover_pct: 98.0,
            visibility_mi: Some(1.0),
            temp_c: Some(12.0),
            dewpoint_c: Some(11.5),
            wind_speed_kt: Some(10.0),
            wind_gust_kt: None,
            wx_string: "BR FG".into(),
            is_fog_or_mist: true,
            is_smoke_or_haze: false,
            is_active_precip: false,
            is_thunderstorm: false,
            precip_mm_hr_est: 0.0,
            raw_metar: "KSFO 032356Z 28010KT 1SM BR FG OVC006 12/12 A3005".into(),
            fusion_eligible: true,
        };
        let v_metar = synthesize_verdict_full(
            &pt,
            120.0,
            None,
            None,
            &cons,
            None,
            None,
            None,
            None,
            None,
            &SynthesisExtras {
                metar: Some(&metar_fog),
                metar_lead_hours: 0.25,
                ..Default::default()
            },
        );
        let md = v_metar
            .probabilistic
            .metar_delta
            .as_ref()
            .expect("Expected metar_delta when eligible METAR is fused");
        assert_eq!(md.station_id, "KSFO");
        assert!(
            md.score_delta <= -8,
            "Live METAR OVC006 + FG should significantly downgrade clear NWP forecast, got delta {}",
            md.score_delta
        );
        assert!(v_metar.visual_state.fog_density > 0.35);
    }

    #[test]
    fn test_snowstorm_never_shows_blue_sky_or_uncertain_boom_or_bust_under_goes_ir() {
        use crate::goes::{GoesMotionVector, GoesSatellite};

        let mut pt = sample_point(73, 1.1, -1.2);
        pt.cloud_total_pct = 100.0;
        pt.cloud_low_pct = 100.0;
        pt.cloud_mid_pct = 100.0;
        pt.cloud_high_pct = 100.0;
        pt.precip_prob_pct = 100.0;
        pt.snowfall_cm_hr = 0.77;
        pt.snow_depth_m = 0.14;

        let cons = ModelConsensus {
            model_names: vec![
                "HRRR/Best".into(),
                "ECMWF IFS".into(),
                "NOAA GFS".into(),
                "DWD ICON".into(),
            ],
            cloud_total_pcts: vec![100.0, 100.0, 100.0, 100.0],
            cloud_low_pcts: vec![100.0, 100.0, 100.0, 100.0],
            cloud_mid_pcts: vec![100.0, 84.0, 100.0, 100.0],
            cloud_high_pcts: vec![100.0, 90.0, 100.0, 100.0],
            precip_mm_vals: vec![1.1, 1.5, 1.1, 0.8],
            spread_cloud_pct: 0.0,
            ..Default::default()
        };

        let goes_cold_anvil = GoesNowcastReport {
            satellite: GoesSatellite::Goes18West,
            data_source: "GOES-18 ABI L2".into(),
            scan_utc_iso: "2026-12-03T19:15Z".into(),
            scan_unix_secs: 1_796_325_300,
            scan_age_minutes: 2,
            origin_lat: 37.75,
            origin_lon: -119.53,
            solar_azimuth_deg: 178.0,
            solar_elevation_deg: 29.0,
            overhead_low_pct: 0.0,
            overhead_mid_pct: 0.0,
            overhead_high_pct: 100.0,
            corridor_now: Vec::new(),
            corridor_advected: Vec::new(),
            gate_transmittance_pct: 59.0,
            cloud_edge_distance_km: None,
            clearing_approaching: None,
            edge_eta_minutes: None,
            motion: GoesMotionVector {
                east_ms: 5.0,
                north_ms: 1.0,
                speed_mph: 12.0,
                direction_from_deg: 260.0,
                used_optical_flow: false,
                low_wind_ms: None,
                mid_wind_ms: None,
                high_wind_ms: None,
            },
            lead_hours: 0.1,
            fusion_weight: 0.78,
            summary_line: "GOES-18 (2m ago): Uniform overcast deck".into(),
            radar_rgba: Vec::new(),
            radar_dim: 0,
            decoded_field: None,
        };

        let v = synthesize_verdict_full(
            &pt,
            2690.0,
            None,
            None,
            &cons,
            None,
            Some(1.1),
            Some(true),
            None,
            Some(0.08),
            &SynthesisExtras {
                goes: Some(&goes_cold_anvil),
                hourly_gate_trans_pct: Some(7.0),
                ..Default::default()
            },
        );
        assert!(
            v.visual_state.cloud_low >= 0.80 && v.visual_state.cloud_mid >= 0.85,
            "GOES cold anvil MUST NOT erase low/mid snowstorm deck (got L={:.2} M={:.2})",
            v.visual_state.cloud_low,
            v.visual_state.cloud_mid
        );
        assert!(
            v.visual_state.storm_darkening >= 0.72,
            "Active snowstorm must strongly darken sky, got {:.2}",
            v.visual_state.storm_darkening
        );
        assert!(
            v.visual_state.direct_transmittance <= 0.16,
            "Active snowstorm must block direct sun, got {:.2}",
            v.visual_state.direct_transmittance
        );
        assert_eq!(
            v.confidence,
            ConfidenceTier::High,
            "Unanimous 4-model 100% snowstorm must be High Confidence, not {:?}",
            v.confidence
        );
        assert!(
            v.swing_warning.is_none(),
            "Unanimous 100% snowstorm must NEVER emit Boom-or-bust warning, got {:?}",
            v.swing_warning
        );
    }

    #[test]
    fn test_kalman_conflict_widening_pure_snow_and_quantile_order() {
        let tight_prior = [84.0_f32, 90.0, 96.0];
        let fused = fuse_quantile_with_sat(tight_prior, 12.0, 0.55, 5.0, 0.0, 100.0);
        let prior_span = tight_prior[2] - tight_prior[0];
        let post_span = fused[2] - fused[0];
        assert!(
            post_span > prior_span * 1.5,
            "Violent model-vs-obs conflict must widen spread ({:.1} -> {:.1})",
            prior_span,
            post_span
        );

        let cons = ModelConsensus {
            model_names: vec!["HRRR".into(), "IFS".into()],
            cloud_total_pcts: vec![95.0, 90.0],
            cloud_low_pcts: vec![90.0, 85.0],
            cloud_mid_pcts: vec![90.0, 85.0],
            cloud_high_pcts: vec![60.0, 65.0],
            precip_mm_vals: vec![2.5, 2.0],
            spread_cloud_pct: 5.0,
            ..Default::default()
        };
        let cold_snow = sample_point(73, 2.4, -6.0);
        let v = synthesize_verdict(&cold_snow, 3100.0, None, None, &cons, None, None, Some(true), None, None);
        assert!(
            v.visual_state.rain_intensity < 1e-4,
            "Pure -6°C alpine snow must not render liquid rain, got {}",
            v.visual_state.rain_intensity
        );
        assert!(
            v.light_p10_pct <= v.light_p50_pct && v.light_p50_pct <= v.light_p90_pct,
            "Light quantiles must be strictly ordered: {:.1}/{:.1}/{:.1}",
            v.light_p10_pct,
            v.light_p50_pct,
            v.light_p90_pct
        );
    }

    #[test]
    fn test_phase_aware_night_astro_daytime_and_cloud_sea_breakout() {
        let cons = ModelConsensus {
            model_names: vec!["HRRR".into(), "IFS".into()],
            cloud_total_pcts: vec![4.0, 6.0],
            cloud_low_pcts: vec![0.0, 2.0],
            cloud_mid_pcts: vec![2.0, 4.0],
            cloud_high_pcts: vec![4.0, 4.0],
            precip_mm_vals: vec![0.0, 0.0],
            spread_cloud_pct: 2.0,
            ..Default::default()
        };

        // 1. Clear midnight -> NightAstro scores Spectacular for stargazing, never "Golden Alpenglow"!
        let mut night_pt = sample_point(0, 0.0, 4.0);
        night_pt.time_iso = "2026-08-15T23:00".into();
        night_pt.cloud_total_pct = 4.0;
        night_pt.cloud_low_pct = 0.0;
        night_pt.cloud_mid_pct = 2.0;
        night_pt.cloud_high_pct = 4.0;
        night_pt.precip_prob_pct = 0.0;
        night_pt.rh_pct = 42.0;
        night_pt.visibility_m = 40_000.0;
        let v_night = synthesize_verdict_full(
            &night_pt,
            2400.0,
            None,
            None,
            &cons,
            None,
            None,
            None,
            None,
            Some(0.07),
            &SynthesisExtras {
                sun_el_deg: Some(-28.0),
                ..Default::default()
            },
        );
        assert_eq!(v_night.light_phase_mode, LightPhaseMode::NightAstro);
        assert_eq!(v_night.light_quality_grade, SunsetQualityGrade::Spectacular);
        assert!(
            v_night.headline.contains("Astro"),
            "Clear midnight should headline Astro, got '{}'",
            v_night.headline
        );

        // 2. Noon sun (el=52°) -> DaytimeLight never says "stay 15 min past sunset"
        let mut noon_pt = night_pt.clone();
        noon_pt.time_iso = "2026-08-15T12:00".into();
        noon_pt.cloud_mid_pct = 30.0;
        noon_pt.cloud_high_pct = 35.0;
        noon_pt.cloud_total_pct = 40.0;
        let v_noon = synthesize_verdict_full(
            &noon_pt,
            2400.0,
            None,
            None,
            &cons,
            None,
            None,
            None,
            None,
            Some(0.07),
            &SynthesisExtras {
                sun_el_deg: Some(52.0),
                ..Default::default()
            },
        );
        assert_eq!(v_noon.light_phase_mode, LightPhaseMode::DaytimeLight);
        assert!(!v_noon.brief_line.contains("past sunset"));

        // 3. Summit at 760 m (Mt Tamalpais) clearing a 420 m marine inversion lid with 85% low stratus below:
        //    no fog hazard, no -38pt low-stratus penalty -> Cloud-Sea Breakout!
        let mut tam_pt = sample_point(3, 0.0, 14.0);
        tam_pt.cloud_total_pct = 85.0;
        tam_pt.cloud_low_pct = 85.0;
        tam_pt.cloud_mid_pct = 15.0;
        tam_pt.cloud_high_pct = 30.0;
        tam_pt.precip_prob_pct = 5.0;
        tam_pt.visibility_m = 1200.0; // Valley model grid cell reports fog
        let tam_cons = ModelConsensus {
            model_names: vec!["HRRR".into(), "IFS".into()],
            cloud_total_pcts: vec![85.0, 82.0],
            cloud_low_pcts: vec![85.0, 82.0],
            cloud_mid_pcts: vec![15.0, 15.0],
            cloud_high_pcts: vec![30.0, 32.0],
            precip_mm_vals: vec![0.0, 0.0],
            spread_cloud_pct: 3.0,
            ..Default::default()
        };
        let v_tam = synthesize_verdict_full(
            &tam_pt,
            760.0,
            None,
            None,
            &tam_cons,
            None,
            None,
            None,
            None,
            Some(0.08),
            &SynthesisExtras {
                inversion_top_m: Some(420.0),
                has_raob_anchor: true,
                is_moist_capping_inversion: true,
                lead_hours: Some(2.0),
                sun_el_deg: Some(3.0),
                ..Default::default()
            },
        );
        assert!(
            v_tam.visual_state.fog_density <= 0.01,
            "Summit above inversion must have zero fog density"
        );
        assert!(
            !v_tam.hazards.iter().any(|h| h.short_label.contains("Fog")),
            "Summit above inversion must not emit valley Fog hazard"
        );
        assert!(
            v_tam.light_quality_score >= 72,
            "Cloud-sea breakout summit should score >= 72, got {} ({})",
            v_tam.light_quality_score,
            v_tam.headline
        );
    }

    #[test]
    fn test_bimodal_regime_split_surfaced_on_verdict() {
        let mut pt = sample_point(2, 0.0, 14.0);
        pt.cloud_low_pct = 45.0;
        pt.cloud_mid_pct = 20.0;
        pt.cloud_high_pct = 35.0;
        pt.precip_prob_pct = 10.0;
        let split_cons = ModelConsensus {
            model_names: vec!["HRRR".into(), "NAM".into(), "ECMWF IFS".into(), "NOAA GFS".into()],
            cloud_total_pcts: vec![10.0, 14.0, 92.0, 88.0],
            cloud_low_pcts: vec![5.0, 10.0, 90.0, 86.0],
            cloud_mid_pcts: vec![10.0, 12.0, 50.0, 45.0],
            cloud_high_pcts: vec![35.0, 40.0, 35.0, 30.0],
            precip_mm_vals: vec![0.0, 0.0, 0.1, 0.1],
            spread_cloud_pct: 82.0,
            ..Default::default()
        };
        let v = synthesize_verdict(&pt, 250.0, None, None, &split_cons, None, None, None, None, Some(0.08));
        assert!(
            v.bimodal_split.is_some(),
            "2 open vs 2 socked-in models must surface bimodal_split on ActionableVerdict"
        );
        assert!(v.swing_warning.as_deref().unwrap_or("").contains("Split forecast"));
    }
}
