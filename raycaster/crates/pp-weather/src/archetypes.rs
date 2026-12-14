//! Probabilistic 7-Archetype Photographic Light Engine (`pp-weather::archetypes`).
//!
//! Computes mutually exclusive probabilities (guaranteed to sum strictly to `100%`
//! via Hamilton's Largest Remainder Method) across the 7 canonical photographic
//! light archetypes, matching `planner/weather/light_archetypes.py` while adding
//! 3D terrain horizon-disk occlusion coupling:
//!
//! 1. `FilteredGold` (`filtered_gold`) — Low-angle golden light & alpenglow
//! 2. `ClearingStorm` (`clearing_storm`) — "God beams" & spotlight drama
//! 3. `AtmosphericDiffusion` (`atmospheric_diffusion`) — Fog, mist & coastal haze
//! 4. `HighThinVeil` (`high_thin_veil`) — Translucent cirrus / bright overcast scrim
//! 5. `GiantSoftbox` (`giant_softbox`) — Thick, uniform shadowless overcast
//! 6. `BlueHour` (`blue_hour`) — Twilight cobalt/violet ambient & ridge shade
//! 7. `HarshSun` (`harsh_sun`) — Clear high-pressure directional midday sun

use serde::{Deserialize, Serialize};

/// Threshold (%) at or above which an archetype is considered photographer-viable.
pub const VIABLE_THRESHOLD_PCT: u8 = 20;

/// Solar angular semi-diameter in degrees (`~0.267°`) used for smooth terrain-horizon occlusion.
pub const SOLAR_ANGULAR_RADIUS_DEG: f32 = 0.267;

/// The 7 canonical photographic light archetypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LightArchetypeId {
    FilteredGold,
    ClearingStorm,
    AtmosphericDiffusion,
    HighThinVeil,
    GiantSoftbox,
    BlueHour,
    HarshSun,
}

/// Canonical deterministic tie-breaking order (matches `ARCHETYPE_ORDER` in `light_archetypes.py`).
pub const ARCHETYPE_ORDER: [LightArchetypeId; 7] = [
    LightArchetypeId::FilteredGold,
    LightArchetypeId::ClearingStorm,
    LightArchetypeId::AtmosphericDiffusion,
    LightArchetypeId::HighThinVeil,
    LightArchetypeId::GiantSoftbox,
    LightArchetypeId::BlueHour,
    LightArchetypeId::HarshSun,
];

/// Compact tactical field guide for a given photographic light archetype.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FieldGuideRef {
    pub shadow_edge: &'static str,
    pub contrast: &'static str,
    pub color_cast: &'static str,
    pub best_for: &'static str,
    pub tactical_lever: &'static str,
}

impl LightArchetypeId {
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::FilteredGold => 0,
            Self::ClearingStorm => 1,
            Self::AtmosphericDiffusion => 2,
            Self::HighThinVeil => 3,
            Self::GiantSoftbox => 4,
            Self::BlueHour => 5,
            Self::HarshSun => 6,
        }
    }

    pub const fn code(self) -> &'static str {
        match self {
            Self::FilteredGold => "filtered_gold",
            Self::ClearingStorm => "clearing_storm",
            Self::AtmosphericDiffusion => "atmospheric_diffusion",
            Self::HighThinVeil => "high_thin_veil",
            Self::GiantSoftbox => "giant_softbox",
            Self::BlueHour => "blue_hour",
            Self::HarshSun => "harsh_sun",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::FilteredGold => "Filtered Gold",
            Self::ClearingStorm => "Clearing Storm",
            Self::AtmosphericDiffusion => "Atmospheric Diffusion",
            Self::HighThinVeil => "High Thin Veil",
            Self::GiantSoftbox => "Giant Softbox",
            Self::BlueHour => "Blue Hour",
            Self::HarshSun => "Harsh Sun",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::FilteredGold => "Gold",
            Self::ClearingStorm => "Storm",
            Self::AtmosphericDiffusion => "Mist",
            Self::HighThinVeil => "Scrim",
            Self::GiantSoftbox => "Softbox",
            Self::BlueHour => "Blue Hr",
            Self::HarshSun => "Harsh",
        }
    }

    pub const fn subtitle(self) -> &'static str {
        match self {
            Self::FilteredGold => "Low-Angle Golden Light & Alpenglow",
            Self::ClearingStorm => "\"God Beams\" & Spotlight Drama",
            Self::AtmosphericDiffusion => "Fog, Mist & Coastal Haze",
            Self::HighThinVeil => "Cirrus / Bright Overcast Scrim",
            Self::GiantSoftbox => "Thick, Uniform Overcast",
            Self::BlueHour => "Blue Hour & Twilight Glow",
            Self::HarshSun => "Clear Midday High-Pressure",
        }
    }

    /// Accent RGB triplet `[r, g, b]` in `0..=255` matching `ARCHETYPE_CATALOG` & `terrain.wgsl`.
    pub const fn rgb_accent(self) -> [u8; 3] {
        match self {
            Self::FilteredGold => [251, 146, 60],        // #fb923c warm amber
            Self::ClearingStorm => [245, 158, 11],       // #f59e0b golden storm shaft
            Self::AtmosphericDiffusion => [125, 211, 252], // #7dd3fc cool mist cyan
            Self::HighThinVeil => [226, 232, 240],       // #e2e8f0 translucent scrim
            Self::GiantSoftbox => [148, 163, 184],       // #94a3b8 slate softbox
            Self::BlueHour => [99, 102, 241],            // #6366f1 twilight indigo
            Self::HarshSun => [56, 189, 248],            // #38bdf8 crisp sky blue
        }
    }

    pub const fn field_guide(self) -> FieldGuideRef {
        match self {
            Self::FilteredGold => FieldGuideRef {
                shadow_edge: "Long, crisp raking",
                contrast: "High warm/cool drama",
                color_cast: "Warm 3000-4500K amber",
                best_for: "Granite walls, textured cliffs, backlit ridges, alpenglow",
                tactical_lever: "Side/back-lighting to reveal texture",
            },
            Self::ClearingStorm => FieldGuideRef {
                shadow_edge: "Hard breaks to moody umbra",
                contrast: "Extreme",
                color_cast: "Warm / cool split",
                best_for: "Stormy peaks, spotlighted valleys, dramatic cloud shafts",
                tactical_lever: "Expose for sunlit highlights, let shadows drop",
            },
            Self::AtmosphericDiffusion => FieldGuideRef {
                shadow_edge: "Diffused / graduated",
                contrast: "Low-moderate layered",
                color_cast: "Neutral / cool mist",
                best_for: "Layered ridges, sea stacks, minimalist coastal silhouettes",
                tactical_lever: "Use distance separation to build depth layers",
            },
            Self::HighThinVeil => FieldGuideRef {
                shadow_edge: "Soft-edged (1-2 stop scrim)",
                contrast: "Moderate",
                color_cast: "Neutral-warm",
                best_for: "Midday alpine texture, open vistas, glare-free rock & foliage",
                tactical_lever: "Ideal for midday subjects without harsh glare",
            },
            Self::GiantSoftbox => FieldGuideRef {
                shadow_edge: "Shadowless wrap-around",
                contrast: "Very low",
                color_cast: "Cool 6500-7500K",
                best_for: "Forests, waterfalls, saturated foliage, intimate rock detail",
                tactical_lever: "Exclude sky, boost micro-contrast",
            },
            Self::BlueHour => FieldGuideRef {
                shadow_edge: "Virtually shadowless",
                contrast: "Low-silhouetted",
                color_cast: "Cobalt / violet ambient",
                best_for: "Alpine mirror lakes, twilight ridgelines, long-exposure surf",
                tactical_lever: "Balance cool ambient with warm accents or long exposure",
            },
            Self::HarshSun => FieldGuideRef {
                shadow_edge: "Razor-sharp",
                contrast: "Very high",
                color_cast: "Crisp 5200-5600K",
                best_for: "Graphic shadows, high-contrast B&W, polarized alpine water",
                tactical_lever: "Lean into shadows/silhouettes or use a CPL",
            },
        }
    }
}

/// Parses a snake_case code or short CLI/API alias into `LightArchetypeId`.
pub fn parse_archetype_code(raw: &str) -> Option<LightArchetypeId> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "filtered_gold" | "gold" | "golden" | "golden_hour" | "alpenglow" => {
            Some(LightArchetypeId::FilteredGold)
        }
        "clearing_storm" | "storm" | "storm_breaks" | "god_beams" => {
            Some(LightArchetypeId::ClearingStorm)
        }
        "atmospheric_diffusion" | "mist" | "fog" | "haze" | "diffusion" => {
            Some(LightArchetypeId::AtmosphericDiffusion)
        }
        "high_thin_veil" | "scrim" | "veil" | "cirrus" => Some(LightArchetypeId::HighThinVeil),
        "giant_softbox" | "softbox" | "overcast" | "diffuse" => {
            Some(LightArchetypeId::GiantSoftbox)
        }
        "blue_hour" | "blue" | "twilight" => Some(LightArchetypeId::BlueHour),
        "harsh_sun" | "harsh" | "midday" | "clear_sun" => Some(LightArchetypeId::HarshSun),
        _ => None,
    }
}

/// Smooth visible fraction `[0.0 ..= 1.0]` of the solar disk above a local 3D terrain horizon ridge.
#[inline]
pub fn terrain_disk_visibility_from_horizon(sun_el_deg: f32, horizon_el_deg: f32) -> f32 {
    smoothstep(
        horizon_el_deg - SOLAR_ANGULAR_RADIUS_DEG,
        horizon_el_deg + SOLAR_ANGULAR_RADIUS_DEG,
        sun_el_deg,
    )
}

/// Single ranked archetype probability entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchetypeProbability {
    pub id: LightArchetypeId,
    pub prob_pct: u8,
}

/// Complete probabilistic 7-archetype distribution for a single timestamp / scene.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LightArchetypeProfile {
    pub dominant: LightArchetypeId,
    pub dominant_prob_pct: u8,
    /// Archetypes with `prob_pct >= VIABLE_THRESHOLD_PCT` (always non-empty; contains at least `dominant`).
    pub viable: Vec<LightArchetypeId>,
    /// All 7 archetypes sorted descending by probability (guaranteed `sum == 100`).
    pub ranked: Vec<ArchetypeProbability>,
    /// Compact 1-line tactical field guidance derived from the dominant archetype & scene state.
    pub field_tip: String,
    /// True when the local 3D terrain ridge blocks the direct solar disk during daylight/golden hour.
    #[serde(default)]
    pub in_terrain_shadow: bool,
}

impl LightArchetypeProfile {
    /// Returns the integer probability (`0..=100`) for a specific archetype.
    pub fn prob_of(&self, id: LightArchetypeId) -> u8 {
        self.ranked
            .iter()
            .find(|entry| entry.id == id)
            .map(|entry| entry.prob_pct)
            .unwrap_or(0)
    }

    /// Returns up to `n` highest-probability archetypes.
    pub fn top_n(&self, n: usize) -> &[ArchetypeProbability] {
        let len = n.min(self.ranked.len());
        &self.ranked[..len]
    }
}

/// Physical inputs for `compute_light_archetypes`.
#[derive(Debug, Clone, Copy)]
pub struct LightArchetypeInputs {
    pub sun_el_deg: f32,
    pub p10_pct: f32,
    pub p50_pct: f32,
    pub p90_pct: f32,
    pub cloud_low_pct: f32,
    pub cloud_mid_pct: f32,
    pub cloud_high_pct: f32,
    /// Explicit fog coverage `[0..100%]`; when `None`, inferred from `cloud_low_pct` & `is_coastal`.
    pub fog_pct: Option<f32>,
    /// Marine/valley inversion fog top altitude in meters ASL (`0.0` = no capped inversion layer).
    pub fog_top_m: f32,
    /// Target / camera subject elevation in meters ASL.
    pub target_elev_m: f32,
    /// Overhead cirrus / altocumulus reflector quality (`0..=100`).
    pub canvas_glow_score: f32,
    /// Aerosol Optical Depth at 550 nm.
    pub aod_550: f32,
    /// Optional explicit cirrus optical depth; when `None`, estimated from `cloud_high_pct`.
    pub high_optical_depth: Option<f32>,
    /// Inversion temperature jump in °C (`>= 0.7°C` indicates a firm capping inversion).
    pub inversion_delta_t_c: f32,
    /// Surface visibility in meters.
    pub visibility_m: f32,
    /// Surface relative humidity (`0..=100%`).
    pub rh_pct: f32,
    /// Direct solar beam survival (`0..=100%`); when `None`, defaults to `p50_pct`.
    pub direct_beam_pct: Option<f32>,
    /// Visible fraction `[0.0 ..= 1.0]` of the solar disk above the local 3D DEM horizon ridge.
    pub terrain_disk_fraction: f32,
    /// True when the site lies in a coastal marine-stratus climate zone.
    pub is_coastal: bool,
}

impl Default for LightArchetypeInputs {
    fn default() -> Self {
        Self {
            sun_el_deg: 5.0,
            p10_pct: 55.0,
            p50_pct: 70.0,
            p90_pct: 85.0,
            cloud_low_pct: 10.0,
            cloud_mid_pct: 15.0,
            cloud_high_pct: 35.0,
            fog_pct: None,
            fog_top_m: 0.0,
            target_elev_m: 0.0,
            canvas_glow_score: 45.0,
            aod_550: 0.08,
            high_optical_depth: None,
            inversion_delta_t_c: 0.0,
            visibility_m: 28_000.0,
            rh_pct: 55.0,
            direct_beam_pct: None,
            terrain_disk_fraction: 1.0,
            is_coastal: false,
        }
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Hamilton's Largest Remainder normalization guaranteeing exact integer sum == 100.
fn largest_remainder_100(raw: [f64; 7]) -> ([u8; 7], [f64; 7]) {
    let mut cleaned = [0.0_f64; 7];
    let mut total = 0.0_f64;
    for i in 0..7 {
        let v = if raw[i].is_finite() {
            raw[i].max(0.0)
        } else {
            0.0
        };
        cleaned[i] = v;
        total += v;
    }
    if total <= 1e-12 {
        cleaned[LightArchetypeId::HighThinVeil.index()] = 1.0;
        total = 1.0;
    }

    let mut exact = [0.0_f64; 7];
    let mut floors = [0u8; 7];
    let mut sum_floors = 0u16;
    for i in 0..7 {
        exact[i] = 100.0 * cleaned[i] / total;
        let f = exact[i].floor().clamp(0.0, 100.0) as u8;
        floors[i] = f;
        sum_floors += f as u16;
    }
    let remainder = 100u16.saturating_sub(sum_floors) as usize;

    let mut order: [usize; 7] = [0, 1, 2, 3, 4, 5, 6];
    order.sort_by(|&a, &b| {
        let fa = exact[a] - floors[a] as f64;
        let fb = exact[b] - floors[b] as f64;
        fb.total_cmp(&fa)
            .then_with(|| exact[b].total_cmp(&exact[a]))
            .then_with(|| a.cmp(&b))
    });

    let mut ints = floors;
    for idx in 0..remainder {
        ints[order[idx % 7]] = ints[order[idx % 7]].saturating_add(1);
    }
    (ints, exact)
}

/// Computes mutually exclusive probabilities across all 7 photographic light archetypes
/// for a single time slice or scene state, guaranteed to sum strictly to `100%`.
pub fn compute_light_archetypes(inp: &LightArchetypeInputs) -> LightArchetypeProfile {
    const M_TO_FT: f32 = 3.28084;
    const M_TO_MI: f32 = 0.000621371;

    let el = inp.sun_el_deg;
    let q10 = inp.p10_pct.clamp(0.0, 100.0);
    let q50 = inp.p50_pct.clamp(q10, 100.0);
    let q90 = inp.p90_pct.clamp(q50, 100.0);
    let spread = (q90 - q10).max(0.0);

    let low = (inp.cloud_low_pct / 100.0).clamp(0.0, 1.0);
    let mid = (inp.cloud_mid_pct / 100.0).clamp(0.0, 1.0);
    let high = (inp.cloud_high_pct / 100.0).clamp(0.0, 1.0);
    let fog = inp
        .fog_pct
        .map(|f| (f / 100.0).clamp(0.0, 1.0))
        .unwrap_or_else(|| (low * if inp.is_coastal { 0.82 } else { 0.40 }).clamp(0.0, 1.0));
    let high_tau = inp
        .high_optical_depth
        .map(|t| t.max(0.0))
        .unwrap_or_else(|| high * (0.65 + 1.15 * high));

    let aod = inp.aod_550.max(0.0);
    let vis_mi = if inp.visibility_m > 0.0 {
        (inp.visibility_m * M_TO_MI).max(0.1)
    } else {
        18.0
    };
    let rh = inp.rh_pct.clamp(0.0, 100.0);
    let canvas = (inp.canvas_glow_score / 100.0).clamp(0.0, 1.0);
    let direct = (inp.direct_beam_pct.unwrap_or(q50) / 100.0).clamp(0.0, 1.0);
    let t_disk = inp.terrain_disk_fraction.clamp(0.0, 1.0);

    let fog_top_ft = if inp.fog_top_m > 0.0 {
        inp.fog_top_m * M_TO_FT
    } else {
        0.0
    };
    let target_elev_ft = inp.target_elev_m * M_TO_FT;
    let inversion_delta_t_f = inp.inversion_delta_t_c * 1.8;

    let clearance_ft = if fog_top_ft > 0.0 {
        target_elev_ft - fog_top_ft
    } else {
        9999.0
    };
    let above_fog_sea = fog_top_ft > 0.0 && clearance_ft >= 120.0;
    let low_overhead = if above_fog_sea && (inp.is_coastal || inversion_delta_t_f >= 1.2) {
        low * 0.18
    } else {
        low
    };
    let opaque_overhead = 1.0 - (1.0 - low_overhead) * (1.0 - mid);

    let p50_n = q50 / 100.0;
    let p90_n = q90 / 100.0;
    let p10_n = q10 / 100.0;
    let spread_n = (spread / 70.0).clamp(0.0, 1.0);

    // Solar geometry gates (matching `light_archetypes.py`)
    let blue_solar_gate = 1.0 - smoothstep(-2.2, 1.6, el);
    let gold_solar_gate = smoothstep(-3.2, -0.4, el) * (1.0 - smoothstep(8.5, 14.5, el));
    let harsh_solar_gate = smoothstep(8.5, 17.5, el);

    // 1. Blue Hour & Twilight Glow (+ open-shade ambient shift when local 3D ridge blocks low sun)
    let twilight_sweet = (-((el + 5.5) / 4.2).powi(2)).exp();
    let blue_clear_bonus = 0.58 + 0.42 * (1.0 - 0.55 * opaque_overhead);
    let blue_canvas_bonus = 1.0 + 0.28 * canvas * smoothstep(-9.0, -2.0, el);
    let ridge_shade_ambient = (1.0 - smoothstep(0.05, 0.35, t_disk))
        * smoothstep(-1.5, 1.0, el)
        * (1.0 - smoothstep(10.0, 20.0, el))
        * (1.0 - 0.50 * opaque_overhead)
        * (1.0 - 0.65 * smoothstep(0.45, 0.78, canvas))
        * 0.90;
    let raw_blue_hour = (blue_solar_gate
        * (0.85 + 0.65 * twilight_sweet)
        * blue_clear_bonus
        * blue_canvas_bonus
        * 1.45
        + ridge_shade_ambient) as f64;

    // 2. Filtered Gold (Low-Angle Golden Light & Alpenglow)
    let gold_beam_signal = (0.55 * p50_n + 0.30 * p90_n + 0.15 * direct)
        .max(0.72 * canvas * (1.0 - 0.65 * low_overhead));
    let cloud_sea_gold_bonus = if above_fog_sea {
        0.28 * fog * smoothstep(100.0, 450.0, clearance_ft) * (0.4 + 0.6 * p90_n)
    } else {
        0.0
    };
    let buried_penalty = if fog_top_ft > 0.0 {
        1.0 - 0.68 * smoothstep(80.0, -350.0, clearance_ft) * fog * (1.0 - p90_n)
    } else {
        1.0
    };
    // When a 3D mountain ridge blocks the solar disk (`t_disk < 0.25`), direct face gold drops
    // unless strong overhead cirrus (`canvas >= 0.55`) sustains post-cutoff sky alpenglow!
    let direct_gold_disk = 0.10 + 0.90 * t_disk;
    let alpenglow_canvas_carry = if canvas >= 0.50 {
        0.82 * canvas
    } else {
        0.35 * canvas
    };
    let disk_factor = direct_gold_disk.max(alpenglow_canvas_carry);
    let raw_filtered_gold = (gold_solar_gate
        * (gold_beam_signal + cloud_sea_gold_bonus).max(0.03).powf(1.15)
        * buried_penalty
        * disk_factor
        * 1.65) as f64;

    // 3. Harsh Sun (Clear Midday High-Pressure)
    let clear_sky_factor = (1.0 - opaque_overhead) * (1.0 - 0.78 * high);
    let aod_clarity = 1.0 - smoothstep(0.18, 0.58, aod);
    let vis_clarity = smoothstep(5.0, 14.0, vis_mi);
    let beam_reliability = 0.55 * p50_n + 0.45 * p10_n;
    let raw_harsh_sun = (harsh_solar_gate
        * beam_reliability.powf(1.25)
        * clear_sky_factor.powf(1.35)
        * (0.35 + 0.65 * aod_clarity)
        * (0.40 + 0.60 * vis_clarity)
        * (0.15 + 0.85 * t_disk)
        * 1.55) as f64;

    // 4. High Thin Veil (Cirrus / Bright Overcast Scrim)
    let cirrus_scrim_signal = smoothstep(0.18, 0.65, high)
        * (1.0 - 0.55 * smoothstep(3.2, 7.5, high_tau))
        * (1.0 - 0.78 * low_overhead);
    let thin_bright_mid = smoothstep(0.25, 0.70, mid)
        * (1.0 - smoothstep(0.55, 0.90, low_overhead))
        * smoothstep(0.25, 0.55, p50_n)
        * (1.0 - smoothstep(0.76, 0.94, p50_n));
    let scrim_trans_bell = (-((p50_n - 0.58) / 0.30).powi(2)).exp();
    let veil_solar_gate = smoothstep(1.0, 9.0, el) * 0.92 + gold_solar_gate * 0.35;
    let raw_high_thin_veil = (veil_solar_gate
        * (cirrus_scrim_signal * (0.45 + 0.55 * scrim_trans_bell)).max(thin_bright_mid * 0.85)
        * (1.0 - 0.35 * spread_n)
        * 1.25) as f64;

    // 5. Giant Softbox (Thick, Uniform Overcast)
    let uniformity = 1.0 - smoothstep(18.0, 56.0, spread);
    let low_beam_darkness =
        (1.0 - smoothstep(0.15, 0.52, p50_n)) * (1.0 - smoothstep(0.32, 0.70, p90_n));
    let heavy_deck = smoothstep(0.55, 0.92, opaque_overhead);
    let ceiling_vs_mist = 0.55 + 0.45 * smoothstep(1.5, 7.0, vis_mi);
    let softbox_solar_gate = 0.22 * blue_solar_gate + 0.95 * smoothstep(-2.0, 4.0, el);
    let raw_giant_softbox = (softbox_solar_gate
        * heavy_deck
        * (0.35 + 0.65 * low_beam_darkness)
        * (0.35 + 0.65 * uniformity)
        * ceiling_vs_mist
        * 1.45) as f64;

    // 6. Clearing Storm ("God Beams" & Spotlight Drama)
    let opaque_storm_presence = smoothstep(0.18, 0.45, opaque_overhead);
    let broken_cloud_bell =
        (-((opaque_overhead - 0.56) / 0.30).powi(2)).exp() * opaque_storm_presence;
    let fracture_signal = smoothstep(22.0, 58.0, spread) * smoothstep(0.38, 0.80, p90_n);
    let spotlight_contrast =
        smoothstep(0.12, 0.42, p50_n) * (1.0 - smoothstep(0.74, 0.94, p50_n));
    let surface_fog_damping =
        1.0 - 0.68 * smoothstep(5.5, 1.5, vis_mi) * smoothstep(0.50, 0.85, fog);
    let storm_verticality = 0.45
        + 0.55 * smoothstep(0.14, 0.48, mid + 0.55 * (low_overhead - fog * 0.7).max(0.0));
    let broken_storm_structure =
        broken_cloud_bell * (0.48 * fracture_signal + 0.34 * spotlight_contrast + 0.18 * canvas);
    let corridor_bimodal_drama =
        fracture_signal * opaque_storm_presence * (0.55 + 0.45 * spotlight_contrast);
    let storm_solar_gate = smoothstep(-1.0, 3.5, el);
    let raw_clearing_storm = (storm_solar_gate
        * (broken_storm_structure * 1.40).max(corridor_bimodal_drama * 1.42)
        * surface_fog_damping
        * storm_verticality
        * (0.30 + 0.70 * t_disk)
        * 1.45) as f64;

    // 7. Atmospheric Diffusion (Fog, Mist & Coastal Haze)
    let inversion_fog_signal = if fog_top_ft > 0.0 {
        let in_or_near_fog = smoothstep(0.18, 0.65, fog)
            * smoothstep(-900.0, -100.0, clearance_ft)
            * (1.0 - smoothstep(240.0, 980.0, clearance_ft));
        let deep_in_fog = smoothstep(0.35, 0.78, fog) * smoothstep(120.0, -220.0, clearance_ft);
        let overlooking_fog_sea = smoothstep(0.40, 0.82, fog)
            * smoothstep(120.0, 420.0, clearance_ft)
            * (1.0 - smoothstep(1500.0, 3200.0, clearance_ft))
            * 0.58;
        in_or_near_fog.max(deep_in_fog * 0.96).max(overlooking_fog_sea)
    } else {
        0.0
    };
    let aod_haze_signal = smoothstep(0.15, 0.52, aod) * 0.98;
    let vis_mist_signal = smoothstep(12.0, 2.2, vis_mi) * 1.05;
    let humid_coast_mist = smoothstep(78.0, 95.0, rh)
        * if inp.is_coastal { 0.50 } else { 0.28 }
        * (0.35 + 0.65 * fog);
    let diffusion_core = inversion_fog_signal
        .max(aod_haze_signal)
        .max(vis_mist_signal)
        .max(humid_coast_mist);
    let diffusion_combo = (diffusion_core
        + 0.24 * inversion_fog_signal.min(aod_haze_signal + vis_mist_signal))
    .clamp(0.0, 1.25);
    let diff_solar_gate = 0.35 * blue_solar_gate + smoothstep(-3.0, 2.5, el);
    let raw_atmospheric_diffusion =
        (diff_solar_gate * diffusion_combo.powf(1.05) * 1.50) as f64;

    let raw_scores = crate::calibration::calibrate_archetype_raw_scores([
        raw_filtered_gold,
        raw_clearing_storm,
        raw_atmospheric_diffusion,
        raw_high_thin_veil,
        raw_giant_softbox,
        raw_blue_hour,
        raw_harsh_sun,
    ]);
    let (probs_int, probs_exact) = largest_remainder_100(raw_scores);

    let mut ranked_indices: [usize; 7] = [0, 1, 2, 3, 4, 5, 6];
    ranked_indices.sort_by(|&a, &b| {
        probs_int[b]
            .cmp(&probs_int[a])
            .then_with(|| probs_exact[b].total_cmp(&probs_exact[a]))
            .then_with(|| a.cmp(&b))
    });

    let ranked: Vec<ArchetypeProbability> = ranked_indices
        .iter()
        .map(|&idx| ArchetypeProbability {
            id: ARCHETYPE_ORDER[idx],
            prob_pct: probs_int[idx],
        })
        .collect();
    let dominant = ranked[0].id;
    let dominant_prob_pct = ranked[0].prob_pct;

    let mut viable: Vec<LightArchetypeId> = ranked
        .iter()
        .filter(|e| e.prob_pct >= VIABLE_THRESHOLD_PCT)
        .map(|e| e.id)
        .collect();
    if viable.is_empty() {
        viable.push(dominant);
    }

    let in_terrain_shadow = el > 0.0 && t_disk < 0.25;
    let fg = dominant.field_guide();
    let field_tip = if in_terrain_shadow && canvas >= 0.55 {
        format!(
            "Ridge blocks direct sun — watch overhead sky alpenglow · {}",
            fg.tactical_lever
        )
    } else if in_terrain_shadow {
        format!(
            "Subject in local ridge shade — shoot open-shade ambient or climb for sun · {}",
            fg.tactical_lever
        )
    } else {
        format!("{} · Best for: {}", fg.tactical_lever, fg.best_for)
    };

    LightArchetypeProfile {
        dominant,
        dominant_prob_pct,
        viable,
        ranked,
        field_tip,
        in_terrain_shadow,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_seven_canonical_regimes() {
        // 1. Filtered Gold — low sun, open corridor, high cirrus canvas
        let gold = compute_light_archetypes(&LightArchetypeInputs {
            sun_el_deg: 2.5,
            p10_pct: 68.0,
            p50_pct: 82.0,
            p90_pct: 92.0,
            cloud_low_pct: 5.0,
            cloud_mid_pct: 15.0,
            cloud_high_pct: 45.0,
            canvas_glow_score: 78.0,
            ..Default::default()
        });
        assert_eq!(gold.dominant, LightArchetypeId::FilteredGold, "{gold:?}");

        // 2. Clearing Storm — mid sun, broken low/mid storm deck, wide p10..p90 spread
        let storm = compute_light_archetypes(&LightArchetypeInputs {
            sun_el_deg: 16.0,
            p10_pct: 12.0,
            p50_pct: 42.0,
            p90_pct: 82.0,
            cloud_low_pct: 35.0,
            cloud_mid_pct: 48.0,
            cloud_high_pct: 25.0,
            canvas_glow_score: 50.0,
            visibility_m: 18_000.0,
            ..Default::default()
        });
        assert_eq!(storm.dominant, LightArchetypeId::ClearingStorm, "{storm:?}");

        // 3. Atmospheric Diffusion — coastal fog bank + low visibility + high RH
        let mist = compute_light_archetypes(&LightArchetypeInputs {
            sun_el_deg: 12.0,
            p10_pct: 18.0,
            p50_pct: 30.0,
            p90_pct: 44.0,
            cloud_low_pct: 75.0,
            cloud_mid_pct: 15.0,
            cloud_high_pct: 10.0,
            fog_pct: Some(85.0),
            fog_top_m: 380.0,
            target_elev_m: 290.0,
            visibility_m: 1800.0,
            rh_pct: 96.0,
            is_coastal: true,
            ..Default::default()
        });
        assert_eq!(
            mist.dominant,
            LightArchetypeId::AtmosphericDiffusion,
            "{mist:?}"
        );

        // 4. High Thin Veil — midday bright cirrus scrim, low opaque clouds
        let veil = compute_light_archetypes(&LightArchetypeInputs {
            sun_el_deg: 32.0,
            p10_pct: 46.0,
            p50_pct: 58.0,
            p90_pct: 68.0,
            cloud_low_pct: 4.0,
            cloud_mid_pct: 12.0,
            cloud_high_pct: 78.0,
            high_optical_depth: Some(1.1),
            ..Default::default()
        });
        assert_eq!(veil.dominant, LightArchetypeId::HighThinVeil, "{veil:?}");

        // 5. Giant Softbox — thick uniform overcast, low direct beam, narrow spread
        let softbox = compute_light_archetypes(&LightArchetypeInputs {
            sun_el_deg: 24.0,
            p10_pct: 5.0,
            p50_pct: 12.0,
            p90_pct: 20.0,
            cloud_low_pct: 94.0,
            cloud_mid_pct: 88.0,
            cloud_high_pct: 70.0,
            fog_pct: Some(10.0),
            visibility_m: 14_000.0,
            rh_pct: 76.0,
            ..Default::default()
        });
        assert_eq!(
            softbox.dominant,
            LightArchetypeId::GiantSoftbox,
            "{softbox:?}"
        );

        // 6. Blue Hour — twilight sun -5 deg
        let blue = compute_light_archetypes(&LightArchetypeInputs {
            sun_el_deg: -5.0,
            p10_pct: 50.0,
            p50_pct: 72.0,
            p90_pct: 85.0,
            cloud_low_pct: 10.0,
            cloud_mid_pct: 15.0,
            cloud_high_pct: 35.0,
            canvas_glow_score: 60.0,
            ..Default::default()
        });
        assert_eq!(blue.dominant, LightArchetypeId::BlueHour, "{blue:?}");

        // 7. Harsh Sun — high sun, clear sky, clean air
        let harsh = compute_light_archetypes(&LightArchetypeInputs {
            sun_el_deg: 48.0,
            p10_pct: 86.0,
            p50_pct: 94.0,
            p90_pct: 98.0,
            cloud_low_pct: 2.0,
            cloud_mid_pct: 3.0,
            cloud_high_pct: 5.0,
            aod_550: 0.05,
            visibility_m: 35_000.0,
            ..Default::default()
        });
        assert_eq!(harsh.dominant, LightArchetypeId::HarshSun, "{harsh:?}");
    }

    #[test]
    fn test_probabilities_always_sum_to_100() {
        // Deterministic LCG sweep across 150 varied solar, cloud, fog, aerosol & terrain states
        let mut seed: u64 = 0x5EED_CAFE_1234_9876;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32) / (u32::MAX as f32 * 0.5)
        };

        for _ in 0..150 {
            let p10 = (next_f32() * 90.0).clamp(0.0, 95.0);
            let p50 = (p10 + next_f32() * (100.0 - p10)).clamp(p10, 100.0);
            let p90 = (p50 + next_f32() * (100.0 - p50)).clamp(p50, 100.0);
            let prof = compute_light_archetypes(&LightArchetypeInputs {
                sun_el_deg: -14.0 + next_f32() * 82.0,
                p10_pct: p10,
                p50_pct: p50,
                p90_pct: p90,
                cloud_low_pct: next_f32() * 100.0,
                cloud_mid_pct: next_f32() * 100.0,
                cloud_high_pct: next_f32() * 100.0,
                fog_pct: if next_f32() > 0.5 {
                    Some(next_f32() * 100.0)
                } else {
                    None
                },
                fog_top_m: if next_f32() > 0.6 {
                    next_f32() * 1200.0
                } else {
                    0.0
                },
                target_elev_m: next_f32() * 3200.0,
                canvas_glow_score: next_f32() * 100.0,
                aod_550: next_f32() * 1.2,
                high_optical_depth: None,
                inversion_delta_t_c: next_f32() * 4.0,
                visibility_m: 400.0 + next_f32() * 35_000.0,
                rh_pct: 15.0 + next_f32() * 85.0,
                direct_beam_pct: None,
                terrain_disk_fraction: next_f32().clamp(0.0, 1.0),
                is_coastal: next_f32() > 0.5,
            });
            let total: u16 = prof.ranked.iter().map(|e| e.prob_pct as u16).sum();
            assert_eq!(total, 100, "Probabilities must strictly sum to 100: {prof:?}");
            assert_eq!(prof.ranked.len(), 7);
            assert!(!prof.viable.is_empty());
            assert_eq!(prof.dominant, prof.ranked[0].id);
        }
    }

    #[test]
    fn test_terrain_ridge_cutoff_suppresses_clear_gold_but_preserves_cirrus_alpenglow() {
        // Clear sky, low sun at +3 deg, unobstructed vs blocked behind a local ridge
        let base_clear = LightArchetypeInputs {
            sun_el_deg: 3.0,
            p10_pct: 75.0,
            p50_pct: 86.0,
            p90_pct: 94.0,
            cloud_low_pct: 4.0,
            cloud_mid_pct: 4.0,
            cloud_high_pct: 8.0,
            canvas_glow_score: 12.0,
            terrain_disk_fraction: 1.0,
            ..Default::default()
        };
        let open_clear = compute_light_archetypes(&base_clear);
        let blocked_clear = compute_light_archetypes(&LightArchetypeInputs {
            terrain_disk_fraction: 0.0,
            ..base_clear
        });
        assert!(
            blocked_clear.prob_of(LightArchetypeId::FilteredGold)
                + 25
                < open_clear.prob_of(LightArchetypeId::FilteredGold),
            "Clear-sky ridge shadow should sharply damp direct FilteredGold: open={} blocked={}",
            open_clear.prob_of(LightArchetypeId::FilteredGold),
            blocked_clear.prob_of(LightArchetypeId::FilteredGold),
        );
        assert!(blocked_clear.in_terrain_shadow);

        // Same blocked ridge, but with glowing overhead cirrus canvas -> alpenglow stays alive!
        let blocked_cirrus = compute_light_archetypes(&LightArchetypeInputs {
            cloud_high_pct: 52.0,
            canvas_glow_score: 82.0,
            terrain_disk_fraction: 0.0,
            ..base_clear
        });
        assert!(
            blocked_cirrus.prob_of(LightArchetypeId::FilteredGold)
                > blocked_clear.prob_of(LightArchetypeId::FilteredGold) + 20,
            "Overhead cirrus canvas should sustain post-cutoff alpenglow: clear={} cirrus={}",
            blocked_clear.prob_of(LightArchetypeId::FilteredGold),
            blocked_cirrus.prob_of(LightArchetypeId::FilteredGold),
        );
    }

    #[test]
    fn test_parse_archetype_code_aliases() {
        assert_eq!(
            parse_archetype_code("giant_softbox"),
            Some(LightArchetypeId::GiantSoftbox)
        );
        assert_eq!(
            parse_archetype_code("Softbox"),
            Some(LightArchetypeId::GiantSoftbox)
        );
        assert_eq!(
            parse_archetype_code("gold"),
            Some(LightArchetypeId::FilteredGold)
        );
        assert_eq!(
            parse_archetype_code("storm"),
            Some(LightArchetypeId::ClearingStorm)
        );
        assert_eq!(parse_archetype_code("nonexistent"), None);
    }
}
