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
        let layer_cloud = surface.cloud_low_pct * 0.65
            + surface.cloud_mid_pct * 0.45
            + surface.cloud_high_pct * 0.22;
        let eff_cloud = layer_cloud
            .max(surface.cloud_total_pct * 0.90)
            .clamp(0.0, 100.0);
        let exp = (100.0 - eff_cloud * 0.88).clamp(4.0, 95.0);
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

    let storm_darkening = ((rain_intensity * 0.65 + snow_intensity * 0.55)
        + if matches!(precip_kind, PrecipKind::Thunderstorm) { 0.3 } else { 0.0 })
        .clamp(0.0, 0.85);

    // Physical Espy LCL cloud base (`z_base = sfc + 125 * (T - Td)`), anchored cleanly above
    // valley floors & summit shoulders during rain/snow nimbostratus so clouds crown the skyline!
    let spread_c = (surface.temp_c - surface.dewpoint_c).max(0.35);
    let precip_active = rain_intensity > 0.08 || snow_intensity > 0.08;
    let raw_lcl_m = target_elev_m + 125.0 * spread_c;
    let cloud_base_m = if precip_active {
        let low_ceiling = (target_elev_m + 850.0 + (95.0 * spread_c).min(450.0))
            .clamp(1200.0, 4800.0);
        low_ceiling as f32
    } else if fog_density > 0.25 {
        (target_elev_m - 600.0).max(40.0) as f32
    } else if surface.cloud_low_pct >= 25.0 {
        raw_lcl_m.clamp(target_elev_m + 450.0, target_elev_m + 2100.0) as f32
    } else {
        (target_elev_m + 1650.0).clamp(2800.0, 4800.0) as f32
    };
    let cloud_top_m = if precip_active {
        (cloud_base_m + 2800.0 + (rain_intensity.max(snow_intensity)) * 1100.0).clamp(5000.0, 8600.0)
    } else if surface.cloud_mid_pct >= 20.0 {
        (cloud_base_m + 2400.0).clamp(4400.0, 7400.0)
    } else {
        (cloud_base_m + 1350.0).clamp(3600.0, 6200.0)
    };

    let visual_state = WeatherVisualState {
        precip_kind,
        rain_intensity,
        snow_intensity,
        snow_line_m: snow_line_m as f32,
        surface_wetness: (rain_intensity * 0.95 + if surface.precip_prob_pct > 60.0 && !is_snow_here { 0.25 } else { 0.0 }).clamp(0.0, 1.0),
        snow_cover_factor: (0.14 + snow_intensity * 0.65 + if surface.temp_c < 0.0 { 0.25 } else { 0.0 }).clamp(0.0, 1.0),
        cloud_low: (surface.cloud_low_pct / 100.0).clamp(0.0, 1.0) as f32,
        cloud_mid: (surface.cloud_mid_pct / 100.0).clamp(0.0, 1.0) as f32,
        cloud_high: (surface.cloud_high_pct / 100.0).clamp(0.0, 1.0) as f32,
        cloud_base_m,
        cloud_top_m,
        fog_base_m: (target_elev_m - 600.0).max(20.0) as f32,
        fog_top_m: (target_elev_m.min(950.0) + 220.0) as f32,
        fog_density,
        wind_east_ms,
        wind_north_ms,
        aod_550: hrrr_aod.unwrap_or(0.09).clamp(0.04, 1.0) as f32,
        direct_transmittance: (p50 / 100.0).clamp(0.02, 1.0) as f32,
        storm_darkening,
        sun_beam_rgb: beam_rgb,
        sky_fire_intensity: (best_fire_score / 100.0).clamp(0.0, 1.0) as f32,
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
        light_p50_pct: p50,
        light_p90_pct: p90,
        best_sky_fire_label: best_fire_label,
        best_sky_fire_score: best_fire_score,
        nws_excerpt,
        visual_state,
    }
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
}
