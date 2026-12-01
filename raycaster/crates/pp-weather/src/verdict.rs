//! Actionable photographer forecast synthesizer, inclement weather classifier,
//! compact icon-pill strip builder, and 3D `WeatherVisualState` adapter.
//!
//! Delivers NWS-style clarity ("happy middle ground"):
//! - One decisive headline + High/Medium/Low confidence badge + compact icon strip.
//! - Prominent Rain / Snow / Wind / Thunderstorm / Fog inclement weather badges.
//! - Plain-English "Boom-or-bust" swing warning ONLY when `p90 - p10 >= 32 pp`.
//! - Full `p10 / p50 / p90` & model consensus retained cleanly for the expandable drawer.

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

/// Five-tier photographic sunset/sunrise quality grade answering:
/// "Will it be a Dud, Fair, Good, Great, or Spectacular sunset/sunrise?"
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

/// Decisive, scannable photographer forecast summary (NWS clarity + optional expandable spread).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionableVerdict {
    /// Short icon glyph (`🌅`, `🔥`, `☁`, `🌧`, `❄`, `⚡`, `🌫`, `☀`)
    pub icon: String,
    /// Decisive 2–4 word call (e.g. `"Golden Alpenglow"`, `"Inclement Rain"`, `"Clearing Storm Fire"`)
    pub headline: String,
    /// One-sentence actionable photographer guidance
    pub brief_line: String,
    /// Compact conditions pill string (e.g. `"☁ 87% · 37°F · 9 mph W"`)
    pub conditions_pill: String,
    /// High / Medium / Low confidence
    pub confidence: ConfidenceTier,
    /// Present ONLY when forecast spread (`p90 - p10`) is wide (`>= 32 pp`)
    pub swing_warning: Option<String>,
    /// Prominent inclement weather & safety badges (rain, snow line, wind gusts, storms, NWS alerts)
    pub hazards: Vec<HazardBadge>,
    /// Underlying quantiles kept cleanly for the expandable "Forecast Spread" drawer
    pub light_p10_pct: f64,
    pub light_p50_pct: f64,
    pub light_p90_pct: f64,
    /// Explicit sunset/sunrise photographic quality score `0..=100`
    #[serde(default)]
    pub light_quality_score: u8,
    /// Explicit grade (`Dud`, `Fair`, `Good`, `Great`, `Spectacular`)
    #[serde(default)]
    pub light_quality_grade: SunsetQualityGrade,
    /// Plain-English explanation of WHY it will be a Dud / Good / Great / Spectacular sunset
    #[serde(default)]
    pub light_quality_summary: String,
    /// Physical cloud-scattered diffuse light fraction `[0..100%]` (0% = razor shadows, 98% = shadowless snow/overcast)
    #[serde(default)]
    pub diffuse_fraction_pct: f32,
    /// Sky-dome fire peak summary (if evaluated)
    pub best_sky_fire_label: Option<String>,
    pub best_sky_fire_score: f64,
    /// Plain-English NWS forecast excerpt (if available in US)
    pub nws_excerpt: Option<String>,
    /// Visual state directly consumed by `pp-render`
    pub visual_state: WeatherVisualState,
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
    let temp_f = surface.temp_c * 1.8 + 32.0;
    let wind_mph = surface.wind_speed_kmh * 0.621371;
    let gust_kmh = hrrr_gust_kmh
        .map(|g| g.max(surface.wind_gust_kmh))
        .unwrap_or(surface.wind_gust_kmh);
    let gust_mph = gust_kmh * 0.621371;
    let wind_dir = compass_dir(surface.wind_dir_deg);

    let precip_mm = hrrr_precip_mm_hr
        .map(|p| 0.55 * p + 0.45 * surface.precip_mm_hr)
        .unwrap_or(surface.precip_mm_hr);
    let precip_in = precip_mm / 25.4;
    let snow_cm = surface.snowfall_cm_hr;
    let snow_line_m = surface.freezing_level_m.max(0.0);
    let snow_line_ft = snow_line_m * 3.28084;
    let is_snow_here = hrrr_is_snow.unwrap_or(false)
        || snow_cm >= 0.08
        || ((precip_mm >= 0.15 || surface.precip_prob_pct >= 55.0)
            && (surface.temp_c <= 1.0 || target_elev_m >= snow_line_m - 120.0));

    let (wmo_icon, _wmo_name, mut precip_kind) = wmo_weather_label(surface.weather_code);
    if precip_kind == PrecipKind::None && (precip_mm >= 0.15 || surface.precip_prob_pct >= 55.0) {
        precip_kind = if is_snow_here {
            if snow_cm >= 1.5 || precip_mm >= 3.0 {
                PrecipKind::HeavySnow
            } else if surface.temp_c > 0.3 {
                PrecipKind::MixedSnowRain
            } else {
                PrecipKind::Snow
            }
        } else if precip_mm >= 4.0 {
            PrecipKind::HeavyRain
        } else if precip_mm >= 0.5 || surface.precip_prob_pct >= 60.0 {
            PrecipKind::Rain
        } else {
            PrecipKind::Drizzle
        };
    } else if is_snow_here && matches!(precip_kind, PrecipKind::Rain | PrecipKind::HeavyRain | PrecipKind::Drizzle) {
        precip_kind = if surface.temp_c > 0.3 {
            PrecipKind::MixedSnowRain
        } else {
            PrecipKind::Snow
        };
    }

    // Light transmittance quantiles from `pp-raycast` (or fast cloud-derived estimate in Tier 1)
    let (mut p10, mut p50, mut p90, beam_rgb) = if let Some(cr) = corridor {
        (
            (cr.transmittance_p10 * 100.0).clamp(0.0, 100.0),
            (cr.transmittance_expected * 100.0).clamp(0.0, 100.0),
            (cr.transmittance_p90 * 100.0).clamp(0.0, 100.0),
            cr.expected_beam_rgb,
        )
    } else {
        let layer_cloud = surface.cloud_low_pct * 0.78
            + surface.cloud_mid_pct * 0.42
            + surface.cloud_high_pct * 0.12;
        let has_layers = surface.cloud_low_pct > 1.0
            || surface.cloud_mid_pct > 1.0
            || surface.cloud_high_pct > 1.0;
        let eff_cloud = if has_layers {
            layer_cloud.clamp(0.0, 100.0)
        } else {
            (surface.cloud_total_pct * 0.85).clamp(0.0, 100.0)
        };
        let exp = (100.0 - eff_cloud * 0.90).clamp(4.0, 96.0);
        let half_spread = (10.0 + consensus.spread_cloud_pct * 0.45).clamp(8.0, 36.0);
        (
            (exp - half_spread).clamp(0.0, 100.0),
            exp,
            (exp + half_spread).clamp(0.0, 100.0),
            [1.0, 0.72, 0.36],
        )
    };
    // Guard against optimistic direct-light scores during solid overcast + active precip risk
    if surface.cloud_total_pct >= 88.0 && (precip_kind != PrecipKind::None || surface.precip_prob_pct >= 45.0) {
        p50 = p50.min(24.0);
        p10 = p10.min(p50);
        p90 = p90.min(48.0);
    }
    let spread = (p90 - p10).max(0.0);

    // Build inclement weather & safety hazard badges
    let mut hazards = Vec::new();
    if matches!(precip_kind, PrecipKind::Thunderstorm) || surface.cape_jkg >= 700.0 {
        hazards.push(HazardBadge {
            icon: "⚡".into(),
            short_label: "Storm Risk".into(),
            detail: format!("Convective lightning/squalls (CAPE {:.0} J/kg)", surface.cape_jkg),
            severity: HazardSeverity::Warning,
        });
    }
    if is_snow_here || (surface.precip_prob_pct >= 30.0 && target_elev_m >= snow_line_m - 200.0) {
        let rate_str = if snow_cm >= 0.1 {
            format!(" · {:.1}\"/hr", snow_cm / 2.54)
        } else {
            String::new()
        };
        hazards.push(HazardBadge {
            icon: "❄".into(),
            short_label: format!("Snow {:.0}%{}", surface.precip_prob_pct.max(if is_snow_here { 70.0 } else { 0.0 }), rate_str),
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
    } else if precip_mm >= 0.15 || surface.precip_prob_pct >= 35.0 {
        let rate_str = if precip_in >= 0.01 {
            format!(" · {:.2}\"/hr", precip_in)
        } else {
            String::new()
        };
        hazards.push(HazardBadge {
            icon: "🌧".into(),
            short_label: format!("Rain {:.0}%{}", surface.precip_prob_pct.max(if precip_mm >= 0.25 { 75.0 } else { 0.0 }), rate_str),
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
    if surface.visibility_m < 2500.0 {
        hazards.push(HazardBadge {
            icon: "🌫".into(),
            short_label: format!("Fog {:.1} mi vis", surface.visibility_m / 1609.34),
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

    // Confidence tier from quantile spread + multi-model consensus
    let confidence = if spread <= 22.0 && consensus.spread_cloud_pct <= 25.0 {
        ConfidenceTier::High
    } else if spread <= 40.0 && consensus.spread_cloud_pct <= 45.0 {
        ConfidenceTier::Medium
    } else {
        ConfidenceTier::Low
    };

    // Plain-English boom-or-bust callout ONLY when spread is genuinely wide
    let swing_warning = if spread >= 32.0 {
        Some(
            "Boom-or-bust sky: horizon gaps could ignite dramatic spotlighting or stay socked in."
                .to_string(),
        )
    } else {
        None
    };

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

    // Decisive NWS-style headline
    let (icon, headline, brief_line) = if matches!(precip_kind, PrecipKind::Thunderstorm) {
        (
            "⚡",
            "Active Storm Risk",
            "Thunderstorms and lightning risk in area — prioritize safety; watch clearing edges after passage.",
        )
    } else if matches!(precip_kind, PrecipKind::HeavySnow | PrecipKind::Snow) {
        (
            "❄",
            if matches!(precip_kind, PrecipKind::HeavySnow) {
                "Alpine Snowstorm"
            } else {
                "Snow Showers"
            },
            "Falling snow and muted contrast — great for intimate forested/granite winter textures; low direct sun odds.",
        )
    } else if matches!(precip_kind, PrecipKind::MixedSnowRain) {
        (
            "🌨",
            "Rain & Snow Mix",
            "Wet wintry mix near snow line — weather-seal gear; watch higher ridges for fresh snow dusting and storm mist.",
        )
    } else if matches!(precip_kind, PrecipKind::HeavyRain | PrecipKind::Rain | PrecipKind::Drizzle) {
        (
            "🌧",
            if matches!(precip_kind, PrecipKind::HeavyRain) {
                "Heavy Rain"
            } else if matches!(precip_kind, PrecipKind::Drizzle) {
                "Light Rain & Mist"
            } else {
                "Inclement Rain"
            },
            "Wet rock and saturated greens — pack weather sealing; watch for brief clearing-storm shafts if gaps open.",
        )
    } else if surface.visibility_m < 1800.0 && p50 < 25.0 {
        (
            "🌫",
            "Dense Fog Deck",
            "Low visibility in boundary-layer stratus — climb above the fog lid for sunlit ridges above a cloud sea.",
        )
    } else if best_fire_score >= 42.0 && p50 >= 25.0 {
        (
            "🔥",
            "High Sky-Fire Odds",
            "Open distant horizon feeding warm beam into mid/high clouds — stay 15 min past sunset for peak alpenglow.",
        )
    } else if spread >= 32.0 && p90 >= 55.0 {
        (
            "🌤",
            "Clearing Storm Drama",
            "Broken deck with raking spotlight potential — expose for sunlit cliff faces and let valley shadows drop deep.",
        )
    } else if p50 >= 62.0 && (surface.cloud_high_pct + surface.cloud_mid_pct) >= 20.0 {
        (
            "🌅",
            "Golden Alpenglow",
            "Clean incoming solar corridor with textured upper clouds — prime warm raking light on granite walls.",
        )
    } else if p50 >= 72.0 {
        (
            "☀",
            "Crisp Clear Light",
            "Clear corridor with sharp, high-contrast directional shadows — lean into side-lit ridges and deep umbra.",
        )
    } else if p50 >= 32.0 {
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

    let cond_icon = if precip_kind != PrecipKind::None {
        if matches!(precip_kind, PrecipKind::MixedSnowRain) {
            "🌨"
        } else if matches!(precip_kind, PrecipKind::Snow | PrecipKind::HeavySnow) {
            "❄"
        } else if matches!(precip_kind, PrecipKind::Thunderstorm) {
            "⚡"
        } else {
            wmo_icon
        }
    } else if surface.cloud_total_pct < 18.0 {
        "☀"
    } else if surface.cloud_total_pct < 55.0 {
        "⛅"
    } else {
        "☁"
    };
    let conditions_pill = if precip_kind != PrecipKind::None || surface.precip_prob_pct >= 45.0 {
        format!(
            "{} {:.0}% precip · {:.0}°F · {:.0} mph {}",
            cond_icon,
            surface.precip_prob_pct.max(if precip_mm >= 0.3 { 70.0 } else { 0.0 }),
            temp_f,
            wind_mph,
            wind_dir
        )
    } else {
        format!(
            "{} {:.0}% · {:.0}°F · {:.0} mph {}",
            cond_icon, surface.cloud_total_pct, temp_f, wind_mph, wind_dir
        )
    };

    let nws_excerpt = nws.and_then(|n| {
        n.periods.first().map(|p| {
            format!(
                "NWS {}: {} — {}",
                p.name, p.short_forecast, p.detailed_forecast
            )
        })
    });

    // Derive 3D visual state for `pp-render`
    let rain_intensity = match precip_kind {
        PrecipKind::HeavyRain | PrecipKind::Thunderstorm => (0.72 + (precip_mm / 12.0).min(0.28)) as f32,
        PrecipKind::Rain => (0.35 + (precip_mm / 6.0).min(0.45)) as f32,
        PrecipKind::Drizzle | PrecipKind::MixedSnowRain => 0.22,
        _ => 0.0,
    };
    let snow_intensity = match precip_kind {
        PrecipKind::HeavySnow => 0.92,
        PrecipKind::Snow => (0.45 + (snow_cm / 2.0).min(0.45)) as f32,
        PrecipKind::MixedSnowRain => 0.35,
        _ => 0.0,
    };
    let wind_ms = surface.wind_speed_kmh / 3.6;
    // Meteorological wind direction is FROM deg -> velocity vector goes TO (deg + 180)
    let to_rad = (surface.wind_dir_deg + 180.0).to_radians();
    let wind_east_ms = (wind_ms * to_rad.sin()) as f32;
    let wind_north_ms = (wind_ms * to_rad.cos()) as f32;

    let fog_density = if surface.visibility_m < 4500.0 {
        ((4500.0 - surface.visibility_m) / 4000.0).clamp(0.15, 0.92) as f32
    } else if surface.cloud_low_pct >= 40.0 && target_elev_m < 1400.0 && (surface.temp_c - surface.dewpoint_c) < 3.5 {
        (surface.cloud_low_pct / 130.0).clamp(0.15, 0.72) as f32
    } else {
        0.0
    };

    let low_frac = (surface.cloud_low_pct / 100.0).clamp(0.0, 1.0) as f32;
    let mid_frac = (surface.cloud_mid_pct / 100.0).clamp(0.0, 1.0) as f32;
    let high_frac = (surface.cloud_high_pct / 100.0).clamp(0.0, 1.0) as f32;
    let total_frac = (surface.cloud_total_pct / 100.0).clamp(0.0, 1.0) as f32;

    // Effective low/mid overcast optical opacity + closed-corridor transmittance:
    // Thick clouds & active snow/rain dramatically darken the sky and scatter collimated sunbeams
    // into soft omnidirectional diffuse light (NOT sharp golden shadows!).
    let precip_active = rain_intensity > 0.08 || snow_intensity > 0.08 || precip_kind != PrecipKind::None;
    let effective_p50 = if precip_active && surface.cloud_total_pct >= 80.0 {
        p50.min(12.0)
    } else if surface.cloud_total_pct >= 92.0 && (low_frac + mid_frac * 0.8) >= 1.15 {
        p50.min(18.0)
    } else {
        p50
    };
    let direct_trans = (effective_p50 / 100.0).clamp(0.01, 1.0) as f32;

    let overcast_blanket = ((low_frac * 0.78 + mid_frac * 0.62 + high_frac * 0.16)
        .max(total_frac * 0.82))
    .clamp(0.0, 1.0);
    let gate_blocked = (1.0 - direct_trans * 1.15).clamp(0.0, 1.0);
    let overcast_dark = overcast_blanket * (0.38 + 0.62 * gate_blocked);
    let precip_dark = rain_intensity * 0.78
        + snow_intensity * 0.76
        + if matches!(precip_kind, PrecipKind::Thunderstorm) { 0.30 } else { 0.0 }
        + if precip_active && total_frac >= 0.85 { 0.25 } else { 0.0 };
    let storm_darkening = precip_dark
        .max(overcast_dark * 0.82)
        .clamp(0.0, 0.94);

    // Physical direct vs cloud-scattered diffuse irradiance partition:
    // Clear sky -> ~12% diffuse (crisp shadows); 100% overcast snow -> ~98% diffuse (shadowless dim winter light!)
    let diffuse_fraction_pct = ((1.0 - direct_trans * (1.0 - storm_darkening * 0.75)) * 100.0)
        .clamp(10.0, 99.0)
        .round();

    // Physical Espy LCL cloud base (`z_base = sfc + 125 * (T - Td)`), hugging upper mountain ridges
    // during active rain/snow nimbostratus rather than floating artificially high at 12,000+ ft!
    let spread_c = (surface.temp_c - surface.dewpoint_c).max(0.35);
    let raw_lcl_m = target_elev_m + 125.0 * spread_c;
    let cloud_base_m = if precip_active {
        let low_ceiling = (target_elev_m + 340.0 + (80.0 * spread_c).min(380.0))
            .clamp(950.0, 4200.0);
        low_ceiling as f32
    } else if fog_density > 0.25 {
        (target_elev_m - 600.0).max(40.0) as f32
    } else if surface.cloud_low_pct >= 25.0 {
        raw_lcl_m.clamp(target_elev_m + 380.0, target_elev_m + 1900.0) as f32
    } else {
        (target_elev_m + 1500.0).clamp(2600.0, 4600.0) as f32
    };
    let cloud_top_m = if precip_active {
        (cloud_base_m + 2900.0 + (rain_intensity.max(snow_intensity)) * 1200.0).clamp(4800.0, 8600.0)
    } else if surface.cloud_mid_pct >= 20.0 {
        (cloud_base_m + 2400.0).clamp(4400.0, 7400.0)
    } else {
        (cloud_base_m + 1350.0).clamp(3600.0, 6200.0)
    };

    // Sky-fire is strictly suppressed when the horizon gate is closed or storming!
    let effective_sky_fire = if precip_active || direct_trans < 0.14 || storm_darkening > 0.65 {
        0.0_f32
    } else {
        ((best_fire_score / 100.0) as f32 * (0.35 + 0.65 * direct_trans)).clamp(0.0, 1.0)
    };

    // Explicit Sunset / Sunrise Quality Grade ("Will it be a Dud, Fair, Good, Great, or Spectacular sunset?")
    let (light_quality_score, light_quality_grade, light_quality_summary) =
        evaluate_sunset_quality(
            surface,
            target_elev_m,
            precip_kind,
            direct_trans,
            best_fire_score as f32,
            fog_density,
            hrrr_aod.unwrap_or(0.09) as f32,
        );

    let visual_state = WeatherVisualState {
        precip_kind,
        rain_intensity,
        snow_intensity,
        snow_line_m: snow_line_m as f32,
        surface_wetness: (rain_intensity * 0.95 + if surface.precip_prob_pct > 60.0 && !is_snow_here { 0.25 } else { 0.0 }).clamp(0.0, 1.0),
        snow_cover_factor: (0.14 + snow_intensity * 0.65 + if surface.temp_c < 0.0 { 0.25 } else { 0.0 }).clamp(0.0, 1.0),
        cloud_low: low_frac,
        cloud_mid: mid_frac,
        cloud_high: high_frac,
        cloud_base_m,
        cloud_top_m,
        fog_base_m: (target_elev_m - 600.0).max(20.0) as f32,
        fog_top_m: (target_elev_m.min(950.0) + 220.0) as f32,
        fog_density,
        wind_east_ms,
        wind_north_ms,
        aod_550: hrrr_aod.unwrap_or(0.09).clamp(0.04, 1.0) as f32,
        direct_transmittance: direct_trans,
        storm_darkening,
        sun_beam_rgb: if storm_darkening > 0.60 {
            [0.64, 0.70, 0.78]
        } else {
            beam_rgb
        },
        sky_fire_intensity: effective_sky_fire,
    };

    ActionableVerdict {
        icon: icon.to_string(),
        headline: headline.to_string(),
        brief_line: brief_line.to_string(),
        conditions_pill,
        confidence,
        swing_warning,
        hazards,
        light_p10_pct: p10,
        light_p50_pct: effective_p50,
        light_p90_pct: p90,
        light_quality_score,
        light_quality_grade,
        light_quality_summary,
        diffuse_fraction_pct,
        best_sky_fire_label: best_fire_label,
        best_sky_fire_score: best_fire_score,
        nws_excerpt,
        visual_state,
    }
}

/// Scientifically answers "Will it be a Dud, Fair, Good, Great, or Spectacular sunset/sunrise?"
/// by combining the 4 decisive atmospheric variables:
/// 1. Horizon light-gate transmittance (`direct_trans`) — does sunlight pass under clouds from 50–150 km away?
/// 2. Multi-layer overhead cloud canvas (`low / mid / high`) — high cirrus + broken altocumulus = fire canvas;
///    0% bluebird = clean golden light only (Good, never Spectacular sky fire); 100% low/mid = overcast dud!
/// 3. Active precipitation / fog deck blocking vs cloud-sea breakout.
/// 4. Atmospheric clarity (`AOD 550nm` & `RH%`).
fn evaluate_sunset_quality(
    surface: &HourlySurfacePoint,
    _target_elev_m: f64,
    precip_kind: PrecipKind,
    direct_trans: f32,
    sky_fire_score: f32,
    fog_density: f32,
    aod_550: f32,
) -> (u8, SunsetQualityGrade, String) {
    let low = surface.cloud_low_pct as f32;
    let mid = surface.cloud_mid_pct as f32;
    let high = surface.cloud_high_pct as f32;
    let total = surface.cloud_total_pct as f32;
    let gate_pct = (direct_trans * 100.0).clamp(0.0, 100.0);

    // 1. Active storm / snow / heavy rain -> guaranteed Dud (dim diffuse light, zero golden sunset)
    if matches!(
        precip_kind,
        PrecipKind::HeavyRain | PrecipKind::HeavySnow | PrecipKind::Thunderstorm
    ) {
        return (
            10,
            SunsetQualityGrade::Dud,
            format!(
                "Storm ceiling blocks {:.0}% of direct sunlight — dark, shadowless diffuse winter/storm light",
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
                "{:.0}% overcast with active precip ({:.0}% beam survival) — muted dim grey dusk, no golden light",
                total, gate_pct
            ),
        );
    }
    if fog_density >= 0.60 && direct_trans < 0.25 {
        return (
            16,
            SunsetQualityGrade::Dud,
            "Socked inside marine/valley fog layer — climb above the inversion top for sunset color".to_string(),
        );
    }

    // 2. Score the overhead cloud canvas (high cirrus 25–75% & broken mid altocumulus 15–55% ignite!)
    let high_canvas = if (22.0..=78.0).contains(&high) {
        1.0 - ((high - 48.0).abs() / 36.0).clamp(0.0, 0.72)
    } else if high > 78.0 {
        0.52
    } else {
        (high / 22.0) * 0.42
    };
    let mid_canvas = if (15.0..=58.0).contains(&mid) {
        1.0 - ((mid - 34.0).abs() / 32.0).clamp(0.0, 0.75)
    } else if mid > 58.0 {
        (1.0 - (mid - 58.0) / 52.0).clamp(0.08, 0.55)
    } else {
        (mid / 15.0) * 0.30
    };
    let low_penalty = if low <= 22.0 {
        0.0
    } else {
        ((low - 22.0) / 78.0) * 38.0
    };

    // Base score: horizon light gate (46 pts) + overhead cloud canvas (42 pts) + clarity (7 pts) + sky-fire confirm (8 pts)
    let mut score = 10.0 + direct_trans * 46.0;
    score += (high_canvas * 24.0 + mid_canvas * 18.0) * (0.20 + 0.80 * direct_trans);
    score += (sky_fire_score / 100.0).clamp(0.0, 1.0) * 8.0 * direct_trans;

    // Clarity bonus: clean post-frontal air (AOD < 0.14, RH < 78%) delivers vivid color saturation!
    if aod_550 <= 0.14 && surface.rh_pct < 78.0 {
        score += 7.0;
    } else if aod_550 >= 0.35 {
        score -= 6.0;
    }

    // Bluebird clear sky (0% cloud canvas, open horizon): genuinely GOOD (64-73) for warm alpenglow
    // on granite/water, but capped below Great/Spectacular because there are no clouds to catch fire!
    let bluebird = low < 12.0 && mid < 12.0 && high < 15.0 && direct_trans >= 0.65;
    if bluebird {
        score = score.clamp(64.0, 73.0);
    }

    score -= low_penalty;
    if surface.precip_prob_pct >= 50.0 {
        score -= ((surface.precip_prob_pct as f32) - 40.0) * 0.55;
    }
    if total >= 88.0 && direct_trans < 0.25 {
        score = score.min(26.0);
    }

    let final_sc = score.clamp(6.0, 98.0).round() as u8;
    let grade = match final_sc {
        86..=100 => SunsetQualityGrade::Spectacular,
        74..=85 => SunsetQualityGrade::Great,
        58..=73 => SunsetQualityGrade::Good,
        35..=57 => SunsetQualityGrade::Fair,
        _ => SunsetQualityGrade::Dud,
    };

    let summary = match grade {
        SunsetQualityGrade::Spectacular => format!(
            "All-time sky-fire setup: {:.0}% open horizon gate under {:.0}% high / {:.0}% mid cloud canvas",
            gate_pct, high, mid
        ),
        SunsetQualityGrade::Great => format!(
            "Rich golden/crimson color: {:.0}% horizon beam lighting {:.0}% mid/{:.0}% high clouds",
            gate_pct, mid, high
        ),
        SunsetQualityGrade::Good => {
            if bluebird {
                format!(
                    "Clean bluebird sunset ({:.0}% direct sun) — crisp warm alpenglow on terrain, minimal sky clouds",
                    gate_pct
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
        }
    }

    #[test]
    fn test_inclement_rain_and_snow_verdicts() {
        let cons = ModelConsensus {
            model_names: vec!["HRRR".into(), "IFS".into()],
            cloud_total_pcts: vec![85.0, 80.0],
            precip_mm_vals: vec![3.0, 2.5],
            spread_cloud_pct: 5.0,
        };
        let rain_pt = sample_point(63, 3.2, 8.0);
        let rv = synthesize_verdict(&rain_pt, 1200.0, None, None, &cons, None, None, None, None, None);
        assert_eq!(rv.visual_state.precip_kind, PrecipKind::Rain);
        assert!(rv.visual_state.rain_intensity > 0.5);
        assert!(rv.visual_state.surface_wetness > 0.5);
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
}
