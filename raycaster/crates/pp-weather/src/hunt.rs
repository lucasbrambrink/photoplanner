//! Pure-Rust Regional "Light-Hunting" Engine & Causal Bust Attribution (`pp-weather/src/hunt.rs`).
//!
//! Evaluates curated regional photography spots (coastal cloud-sea ridges, alpine granite peaks,
//! mirror lakes, red-rock canyons) in **one single batched Open-Meteo multi-point HTTP call (~350 ms)**,
//! ranking opportunities by phenomenon and attaching plain-English Causal Bust Attributions.

use crate::cache;
use crate::verdict::wmo_weather_label;
use anyhow::{anyhow, Result};
use chrono::{NaiveDate, TimeZone, Utc};
use pp_solar::solar_position;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HuntPhase {
    Sunrise,
    Sunset,
}

impl HuntPhase {
    pub fn label(self) -> &'static str {
        match self {
            Self::Sunrise => "Sunrise",
            Self::Sunset => "Sunset",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HuntRegion {
    BayArea,
    Sierra,
    Tetons,
    Cascades,
    Southwest,
}

impl HuntRegion {
    pub fn label(self) -> &'static str {
        match self {
            Self::BayArea => "Bay Area Coast",
            Self::Sierra => "Sierra / Yosemite",
            Self::Tetons => "Tetons / Rockies",
            Self::Cascades => "PNW Cascades",
            Self::Southwest => "Southwest Canyons",
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            Self::BayArea => "bay_area",
            Self::Sierra => "sierra",
            Self::Tetons => "tetons",
            Self::Cascades => "cascades",
            Self::Southwest => "southwest",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HuntScope {
    RadiusMiles(u32),
    Region(HuntRegion),
}

#[derive(Debug, Clone, Copy)]
struct CatalogSpot {
    id: &'static str,
    name: &'static str,
    region: HuntRegion,
    state: &'static str,
    lat: f64,
    lon: f64,
    elev_m: f64,
    archetype: &'static str, // "coastal_ridge", "coastal_headland", "alpine_peak", "desert_canyon"
    signature_hike_name: &'static str,
    signature_hike_rt_mi: f32,
    signature_gain_ft: u32,
}

const REGIONAL_CATALOG: &[CatalogSpot] = &[
    // Bay Area & Central Coast
    CatalogSpot { id: "mt_tam", name: "Mt. Tamalpais East Peak", region: HuntRegion::BayArea, state: "CA", lat: 37.9235, lon: -122.5965, elev_m: 784.0, archetype: "coastal_ridge", signature_hike_name: "Plankwalk & Verna Dunshee Loop", signature_hike_rt_mi: 3.4, signature_gain_ft: 720 },
    CatalogSpot { id: "montara", name: "Montara Mountain North Peak", region: HuntRegion::BayArea, state: "CA", lat: 37.5619, lon: -122.4764, elev_m: 578.0, archetype: "coastal_ridge", signature_hike_name: "North Peak Access Trail", signature_hike_rt_mi: 6.2, signature_gain_ft: 1850 },
    CatalogSpot { id: "hawk_hill", name: "Marin Headlands · Hawk Hill", region: HuntRegion::BayArea, state: "CA", lat: 37.8270, lon: -122.4995, elev_m: 281.0, archetype: "coastal_headland", signature_hike_name: "Hawk Hill Summit Loop", signature_hike_rt_mi: 0.6, signature_gain_ft: 110 },
    CatalogSpot { id: "point_reyes", name: "Point Reyes · Chimney Rock", region: HuntRegion::BayArea, state: "CA", lat: 37.9942, lon: -122.9718, elev_m: 120.0, archetype: "coastal_headland", signature_hike_name: "Chimney Rock Headlands", signature_hike_rt_mi: 1.8, signature_gain_ft: 220 },
    CatalogSpot { id: "purisima", name: "Purisima Creek · Skyline Ridge", region: HuntRegion::BayArea, state: "CA", lat: 37.4365, lon: -122.3450, elev_m: 620.0, archetype: "coastal_ridge", signature_hike_name: "Grabtown Gulch Ridge", signature_hike_rt_mi: 4.2, signature_gain_ft: 890 },
    CatalogSpot { id: "big_sur", name: "Big Sur · Garrapata Bluffs", region: HuntRegion::BayArea, state: "CA", lat: 36.4220, lon: -121.9255, elev_m: 140.0, archetype: "coastal_headland", signature_hike_name: "Soberanes Point & Whale Peak", signature_hike_rt_mi: 3.6, signature_gain_ft: 640 },
    // Sierra Nevada & Yosemite
    CatalogSpot { id: "half_dome", name: "Yosemite · Half Dome / Glacier Pt", region: HuntRegion::Sierra, state: "CA", lat: 37.7459, lon: -119.5332, elev_m: 2694.0, archetype: "alpine_peak", signature_hike_name: "Sentinel Dome & Taft Point", signature_hike_rt_mi: 4.8, signature_gain_ft: 1100 },
    CatalogSpot { id: "el_capitan", name: "Yosemite · El Capitan / Tunnel View", region: HuntRegion::Sierra, state: "CA", lat: 37.7341, lon: -119.6377, elev_m: 2307.0, archetype: "alpine_peak", signature_hike_name: "Stanford Point via Pohono", signature_hike_rt_mi: 4.4, signature_gain_ft: 1350 },
    CatalogSpot { id: "clouds_rest", name: "Yosemite · Clouds Rest Knife-Edge", region: HuntRegion::Sierra, state: "CA", lat: 37.7678, lon: -119.4894, elev_m: 3026.0, archetype: "alpine_peak", signature_hike_name: "Clouds Rest Trail", signature_hike_rt_mi: 13.5, signature_gain_ft: 2300 },
    CatalogSpot { id: "alabama_hills", name: "Eastern Sierra · Mt. Whitney / Alabama Hills", region: HuntRegion::Sierra, state: "CA", lat: 36.6050, lon: -118.1200, elev_m: 1380.0, archetype: "alpine_peak", signature_hike_name: "Mobius Arch & Lone Pine Ridge", signature_hike_rt_mi: 1.2, signature_gain_ft: 150 },
    CatalogSpot { id: "tahoe_emerald", name: "Lake Tahoe · Emerald Bay / Maggie's Peak", region: HuntRegion::Sierra, state: "CA", lat: 38.9542, lon: -120.1102, elev_m: 2050.0, archetype: "alpine_peak", signature_hike_name: "Maggie's Peak South", signature_hike_rt_mi: 3.8, signature_gain_ft: 1680 },
    // Tetons & Northern Rockies
    CatalogSpot { id: "grand_teton", name: "Grand Teton · Schwabacher / Delta Lake", region: HuntRegion::Tetons, state: "WY", lat: 43.7412, lon: -110.8024, elev_m: 3150.0, archetype: "alpine_peak", signature_hike_name: "Delta Lake via Lupine Meadows", signature_hike_rt_mi: 7.4, signature_gain_ft: 2300 },
    CatalogSpot { id: "oxbow_bend", name: "Grand Teton · Mt. Moran / Oxbow Bend", region: HuntRegion::Tetons, state: "WY", lat: 43.8655, lon: -110.5476, elev_m: 2070.0, archetype: "alpine_peak", signature_hike_name: "Hermitage Point Loop", signature_hike_rt_mi: 4.6, signature_gain_ft: 280 },
    CatalogSpot { id: "wind_river", name: "Wind River Range · Cirque of the Towers", region: HuntRegion::Tetons, state: "WY", lat: 42.7755, lon: -109.2368, elev_m: 3320.0, archetype: "alpine_peak", signature_hike_name: "Big Sandy to Jackass Pass", signature_hike_rt_mi: 18.0, signature_gain_ft: 2400 },
    CatalogSpot { id: "glacier_st_mary", name: "Glacier NP · Wild Goose Island", region: HuntRegion::Tetons, state: "MT", lat: 48.6860, lon: -113.5390, elev_m: 1410.0, archetype: "alpine_peak", signature_hike_name: "St. Mary Falls & Sun Point", signature_hike_rt_mi: 3.6, signature_gain_ft: 450 },
    // PNW Cascades & Coast
    CatalogSpot { id: "mt_rainier", name: "Mt. Rainier · Paradise / Skyline", region: HuntRegion::Cascades, state: "WA", lat: 46.8523, lon: -121.7603, elev_m: 2250.0, archetype: "alpine_peak", signature_hike_name: "Skyline Loop to Panorama Pt", signature_hike_rt_mi: 4.5, signature_gain_ft: 1450 },
    CatalogSpot { id: "mt_hood", name: "Mt. Hood · Trillium Lake", region: HuntRegion::Cascades, state: "OR", lat: 45.2712, lon: -121.7388, elev_m: 1100.0, archetype: "alpine_peak", signature_hike_name: "Trillium Lake Rim Loop", signature_hike_rt_mi: 2.0, signature_gain_ft: 80 },
    CatalogSpot { id: "hurricane_ridge", name: "Olympic NP · Hurricane Ridge", region: HuntRegion::Cascades, state: "WA", lat: 47.9692, lon: -123.4986, elev_m: 1597.0, archetype: "coastal_ridge", signature_hike_name: "Hurricane Hill Trail", signature_hike_rt_mi: 3.4, signature_gain_ft: 820 },
    CatalogSpot { id: "cannon_beach", name: "Oregon Coast · Ecola / Haystack Rock", region: HuntRegion::Cascades, state: "OR", lat: 45.9186, lon: -123.9722, elev_m: 145.0, archetype: "coastal_headland", signature_hike_name: "Ecola Point to Indian Beach", signature_hike_rt_mi: 3.8, signature_gain_ft: 560 },
    // Desert Southwest
    CatalogSpot { id: "moab_arch", name: "Arches NP · Delicate Arch", region: HuntRegion::Southwest, state: "UT", lat: 38.7436, lon: -109.4993, elev_m: 1470.0, archetype: "desert_canyon", signature_hike_name: "Delicate Arch Trail", signature_hike_rt_mi: 3.2, signature_gain_ft: 610 },
    CatalogSpot { id: "zion_watchman", name: "Zion NP · Canyon Overlook & Watchman", region: HuntRegion::Southwest, state: "UT", lat: 37.2134, lon: -112.9404, elev_m: 1620.0, archetype: "desert_canyon", signature_hike_name: "Watchman Trail Overlook", signature_hike_rt_mi: 3.3, signature_gain_ft: 420 },
    CatalogSpot { id: "bryce_rim", name: "Bryce Canyon · Inspiration Point", region: HuntRegion::Southwest, state: "UT", lat: 37.6140, lon: -112.1704, elev_m: 2470.0, archetype: "desert_canyon", signature_hike_name: "Navajo Loop & Queen's Garden", signature_hike_rt_mi: 3.1, signature_gain_ft: 650 },
    CatalogSpot { id: "mesa_arch", name: "Canyonlands · Mesa Arch", region: HuntRegion::Southwest, state: "UT", lat: 38.3880, lon: -109.8635, elev_m: 1850.0, archetype: "desert_canyon", signature_hike_name: "Mesa Arch Rim Loop", signature_hike_rt_mi: 0.7, signature_gain_ft: 85 },
    CatalogSpot { id: "grand_canyon", name: "Grand Canyon · Desert View / Hopi Pt", region: HuntRegion::Southwest, state: "AZ", lat: 36.0736, lon: -112.1549, elev_m: 2155.0, archetype: "desert_canyon", signature_hike_name: "Rim Trail to Shoshone Point", signature_hike_rt_mi: 2.2, signature_gain_ft: 180 },
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegionalHuntSpot {
    pub id: String,
    pub name: String,
    pub state: String,
    pub lat: f64,
    pub lon: f64,
    pub elev_m: f64,
    pub distance_miles: f64,
    pub score: f64,
    pub phenomenon: String,
    pub weather_icon: String,
    pub temp_f: f64,
    pub cloud_pct: f64,
    pub precip_prob_pct: f64,
    pub wind_mph: f64,
    pub causal_note: String,
    pub target_hour_local: usize,
    #[serde(default)]
    pub signature_hike_name: String,
    #[serde(default)]
    pub signature_hike_rt_mi: f32,
    #[serde(default)]
    pub signature_gain_ft: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegionalHuntReport {
    pub date_str: String,
    pub phase: HuntPhase,
    pub scope_label: String,
    pub fetch_ms: u64,
    pub spots: Vec<RegionalHuntSpot>,
}

fn haversine_miles(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let r_mi = 3958.7613;
    let p1 = lat1.to_radians();
    let p2 = lat2.to_radians();
    let dp = (lat2 - lat1).to_radians();
    let dl = (lon2 - lon1).to_radians();
    let a = ((dp * 0.5).sin().powi(2) + p1.cos() * p2.cos() * (dl * 0.5).sin().powi(2)).clamp(0.0, 1.0);
    2.0 * r_mi * a.sqrt().asin()
}

#[allow(clippy::too_many_arguments)]
fn score_spot_conditions(
    archetype: &str,
    elev_m: f64,
    cloud_low: f64,
    cloud_mid: f64,
    cloud_high: f64,
    precip_prob: f64,
    precip_mm: f64,
    snow_cm: f64,
    wind_kmh: f64,
    pbl_top_asl_m: f64,
) -> (f64, String, String) {
    let total_c = (cloud_low.max(cloud_mid).max(cloud_high)).clamp(0.0, 100.0);

    // 1. Check Active Storm / Inclement Weather FIRST so a coastal rainstorm is never called Cloud-Sea Breakout!
    if snow_cm >= 0.4 || precip_mm >= 1.5 || precip_prob >= 72.0 {
        let storm_break = cloud_low < 78.0 && cloud_mid < 80.0;
        if storm_break {
            return (
                (62.0 - (precip_mm * 3.5).min(14.0)).clamp(42.0, 64.0),
                "Moody Storm-Break Shafts".to_string(),
                "Passing showers/squalls with partial gaps — dramatic crepuscular shafts possible."
                    .to_string(),
            );
        }
        let kind = if snow_cm >= 0.4 {
            "heavy alpine snow"
        } else {
            "steady rain & solid cloud deck"
        };
        return (
            (28.0 - precip_mm * 3.0).clamp(8.0, 34.0),
            "Stormed Out".to_string(),
            format!(
                "Bust cause: {} ({:.0}% precip) blocks direct horizon beam.",
                kind, precip_prob
            ),
        );
    }

    // 2. Coastal Cloud-Sea Breakout (ridge rises above marine stratus top ASL with clean upper sky!)
    let (clearance_pct_f32, _) = crate::calibration::calibrate_inversion_clearance_pct(
        elev_m,
        pbl_top_asl_m,
        6.0,
        false,
    );
    let clearance_pct = clearance_pct_f32 as f64;
    if archetype == "coastal_ridge"
        && cloud_low >= 45.0
        && clearance_pct >= 58.0
        && cloud_mid < 58.0
    {
        let clearance_bonus = ((clearance_pct - 55.0) / 45.0).clamp(0.0, 1.0) * 14.0;
        let mid_pen = ((cloud_mid - 25.0).max(0.0) * 0.42).min(18.0);
        let s = (70.0 + clearance_bonus + (cloud_high * 0.14).min(12.0) - mid_pen - precip_mm * 10.0)
            .clamp(28.0, 96.0);
        return (
            s,
            "Cloud-Sea Breakout".to_string(),
            format!(
                "Ridge ({:.0} ft) clears the marine stratus top (~{:.0} ft ASL, {:.0}% breakout odds).",
                elev_m * 3.28084,
                pbl_top_asl_m * 3.28084,
                clearance_pct
            ),
        );
    }

    // 3. Smooth continuous scoring across cirrus fire, broken golden clouds, bluebird, and overcast
    let high_canvas = if (20.0..=82.0).contains(&cloud_high) {
        1.0 - ((cloud_high - 52.0).abs() / 42.0).clamp(0.0, 0.72)
    } else if cloud_high > 82.0 {
        0.48
    } else {
        (cloud_high / 20.0) * 0.42
    };
    let mid_canvas = if (15.0..=58.0).contains(&cloud_mid) {
        1.0 - ((cloud_mid - 34.0).abs() / 34.0).clamp(0.0, 0.75)
    } else if cloud_mid > 58.0 {
        (1.0 - (cloud_mid - 58.0) / 45.0).clamp(0.05, 0.55)
    } else {
        (cloud_mid / 15.0) * 0.30
    };
    // Smooth low/mid blanket attenuation (eliminates the old 34-pt step cliff at cloud_low=74%)
    let low_pen = ((cloud_low - 18.0).max(0.0) / 82.0).powf(1.25) * 44.0;
    let mid_pen = ((cloud_mid - 50.0).max(0.0) / 50.0).powf(1.25) * 28.0;
    let precip_pen = (precip_prob - 25.0).max(0.0) * 0.45 + precip_mm * 10.0;
    let wind_pen = ((wind_kmh - 35.0).max(0.0) * 0.25).min(8.0);

    let mut score = 60.0 + high_canvas * 24.0 + mid_canvas * 12.0 - low_pen - mid_pen - precip_pen - wind_pen;

    // Bluebird clear sky: reliable crisp alpenglow (66-76) without step cliff
    if total_c < 22.0 {
        let phenom = if archetype == "desert_canyon" {
            "Clean Sandstone Glow"
        } else {
            "Crisp Alpine Alpenglow"
        };
        let clear_s = (74.0 - wind_pen).clamp(54.0, 78.0);
        return (
            clear_s,
            phenom.to_string(),
            "Clear bluebird sky — razor-sharp direct alpenglow on rock faces, minimal sky color."
                .to_string(),
        );
    }

    if cloud_low >= 74.0 || cloud_mid >= 78.0 {
        let cause = if archetype.starts_with("coastal") && elev_m < pbl_top_asl_m {
            format!(
                "Bust cause: immersed beneath marine fog deck ({:.0}% low cloud, top ~{:.0} ft ASL).",
                cloud_low,
                pbl_top_asl_m * 3.28084
            )
        } else {
            format!(
                "Bust cause: thick low/mid overcast ({:.0}%/{:.0}%) extinguishes direct sun.",
                cloud_low, cloud_mid
            )
        };
        score = score.clamp(12.0, 44.0);
        return (score, "Flat Overcast".to_string(), cause);
    }

    if (25.0..=82.0).contains(&cloud_high) && cloud_low < 38.0 && cloud_mid < 42.0 {
        return (
            score.clamp(62.0, 95.0),
            "Cirrus Sky Burner".to_string(),
            format!(
                "Ideal high cirrus canvas ({:.0}%) with clean low/mid horizon ({:.0}%/{:.0}%).",
                cloud_high, cloud_low, cloud_mid
            ),
        );
    }

    (
        score.clamp(38.0, 86.0),
        "Sculpted Golden Clouds".to_string(),
        format!(
            "Broken cloud layers ({:.0}% low / {:.0}% mid / {:.0}% high) offer patchy warm spotlights.",
            cloud_low, cloud_mid, cloud_high
        ),
    )
}

/// Runs a fast 1-request batched Regional Light Hunt (~350 ms) over all spots matching `scope`.
pub fn run_regional_light_hunt(
    origin_lat: f64,
    origin_lon: f64,
    scope: HuntScope,
    date_str: &str,
    phase: HuntPhase,
    cache_dir: &Path,
) -> Result<RegionalHuntReport> {
    if cache::validate_iso_date(date_str).is_none() {
        return Err(anyhow!("Invalid ISO date '{}'", date_str));
    }
    let t0 = std::time::Instant::now();
    let (scope_label, mut candidates): (String, Vec<(&CatalogSpot, f64)>) = match scope {
        HuntScope::Region(reg) => {
            let list = REGIONAL_CATALOG
                .iter()
                .filter(|s| s.region == reg)
                .map(|s| (s, haversine_miles(origin_lat, origin_lon, s.lat, s.lon)))
                .collect();
            (reg.label().to_string(), list)
        }
        HuntScope::RadiusMiles(rad) => {
            let mut list: Vec<(&CatalogSpot, f64)> = REGIONAL_CATALOG
                .iter()
                .map(|s| (s, haversine_miles(origin_lat, origin_lon, s.lat, s.lon)))
                .filter(|(_, d)| *d <= rad as f64)
                .collect();
            if list.is_empty() {
                let mut all: Vec<(&CatalogSpot, f64)> = REGIONAL_CATALOG
                    .iter()
                    .map(|s| (s, haversine_miles(origin_lat, origin_lon, s.lat, s.lon)))
                    .collect();
                all.sort_by(|a, b| a.1.total_cmp(&b.1));
                all.truncate(6);
                list = all;
            }
            (format!("Within {} mi", rad), list)
        }
    };
    candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
    candidates.truncate(12);

    let scope_key = match scope {
        HuntScope::Region(r) => format!("reg_{}", r.code()),
        HuntScope::RadiusMiles(m) => format!("rad_{}_{:.1}_{:.1}", m, origin_lat, origin_lon),
    };
    let cache_key = format!("hunt_v3_{}_{}_{}", scope_key, date_str, phase.label());
    if let Some(mut cached) = cache::get_json::<RegionalHuntReport>(cache_dir, &cache_key, 1200) {
        // Recompute caller-specific `distance_miles` on shared Region cache hits!
        for sp in &mut cached.spots {
            let d = haversine_miles(origin_lat, origin_lon, sp.lat, sp.lon);
            sp.distance_miles = (d * 10.0).round() / 10.0;
        }
        return Ok(cached);
    }

    let lats_csv = candidates
        .iter()
        .map(|(s, _)| format!("{:.4}", s.lat))
        .collect::<Vec<_>>()
        .join(",");
    let lons_csv = candidates
        .iter()
        .map(|(s, _)| format!("{:.4}", s.lon))
        .collect::<Vec<_>>()
        .join(",");

    let (base_url, api_key_q) = crate::open_meteo::open_meteo_base_url()?;
    let url = format!(
        "{}?latitude={}&longitude={}&hourly=temperature_2m,cloud_cover,cloud_cover_low,cloud_cover_mid,cloud_cover_high,precipitation_probability,precipitation,snowfall,weather_code,wind_speed_10m,boundary_layer_height&start_date={}&end_date={}&timezone=auto{}",
        base_url, lats_csv, lons_csv, date_str, date_str, api_key_q
    );

    let resp = cache::http_client()
        .get(&url)
        .call()
        .map_err(|e| anyhow!("Regional hunt fetch failed: {}", cache::redact_secrets(&e.to_string())))?;
    let bytes = cache::read_bounded(resp.into_reader(), 4 * 1024 * 1024)?;
    let json: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|e| anyhow!("Regional hunt JSON error: {}", e))?;

    let items: Vec<&serde_json::Value> = if let Some(arr) = json.as_array() {
        arr.iter().collect()
    } else {
        vec![&json]
    };

    let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
        .unwrap_or_else(|_| Utc::now().date_naive());

    let arr_f = |obj: &serde_json::Value, k: &str, idx: usize, def: f64| -> f64 {
        obj.get(k)
            .and_then(|v| v.as_array())
            .and_then(|a| a.get(idx))
            .and_then(|v| v.as_f64())
            .unwrap_or(def)
    };
    let arr_i = |obj: &serde_json::Value, k: &str, idx: usize, def: i32| -> i32 {
        obj.get(k)
            .and_then(|v| v.as_array())
            .and_then(|a| a.get(idx))
            .and_then(|v| v.as_i64())
            .map(|x| x as i32)
            .unwrap_or(def)
    };

    let mut spots = Vec::with_capacity(candidates.len());
    for ((spec, dist_mi), item) in candidates.iter().zip(items.iter()) {
        let Some(h_obj) = item.get("hourly") else {
            continue;
        };
        let utc_off = item
            .get("utc_offset_seconds")
            .and_then(|v| v.as_i64())
            .unwrap_or(-28_800);
        // Open-Meteo `boundary_layer_height` is AGL above model surface elevation (`elevation`)
        let model_sfc_elev_m = item
            .get("elevation")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
            .max(0.0);

        // Full 0..24h solar scan distinguishing rising (Sunrise) vs setting (Sunset) across all latitudes!
        let mut best_hr = match phase {
            HuntPhase::Sunrise => 7usize,
            HuntPhase::Sunset => 17usize,
        };
        let mut best_el_err = f64::INFINITY;
        for h in 0usize..24usize {
            let utc_dt = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
                + chrono::Duration::seconds((h as i64) * 3600 + 1800 - utc_off);
            let sp0 = solar_position(spec.lat, spec.lon, utc_dt);
            let sp1 = solar_position(spec.lat, spec.lon, utc_dt + chrono::Duration::minutes(15));
            let rising = sp1.apparent_elevation_deg >= sp0.apparent_elevation_deg;
            let phase_ok = match phase {
                HuntPhase::Sunrise => rising,
                HuntPhase::Sunset => !rising,
            };
            if !phase_ok {
                continue;
            }
            let err = (sp0.apparent_elevation_deg - 2.5).abs();
            if err < best_el_err {
                best_el_err = err;
                best_hr = h;
            }
        }

        let temp_c = arr_f(h_obj, "temperature_2m", best_hr, 10.0);
        let c_tot = arr_f(h_obj, "cloud_cover", best_hr, 35.0);
        let c_low = arr_f(h_obj, "cloud_cover_low", best_hr, 15.0);
        let c_mid = arr_f(h_obj, "cloud_cover_mid", best_hr, 15.0);
        let c_high = arr_f(h_obj, "cloud_cover_high", best_hr, 20.0);
        let pop = arr_f(h_obj, "precipitation_probability", best_hr, 0.0);
        let pmm = arr_f(h_obj, "precipitation", best_hr, 0.0);
        let snow = arr_f(h_obj, "snowfall", best_hr, 0.0);
        let wind_kmh = arr_f(h_obj, "wind_speed_10m", best_hr, 10.0);
        let pbl_agl_m = arr_f(h_obj, "boundary_layer_height", best_hr, 550.0);
        // Convert model PBL AGL -> physical marine/valley inversion top ASL!
        // For coastal ridges, marine stratus sits over the adjacent sea surface (`0..250 m` base),
        // not perched atop the mountain grid elevation.
        let pbl_base_asl = if spec.archetype.starts_with("coastal") {
            model_sfc_elev_m.min(200.0)
        } else {
            model_sfc_elev_m
        };
        let pbl_top_asl_m = (pbl_base_asl + pbl_agl_m).clamp(120.0, 4500.0);
        let wmo = arr_i(h_obj, "weather_code", best_hr, 0);
        let (icon, _, _) = wmo_weather_label(wmo);

        let (score, phenomenon, causal_note) = score_spot_conditions(
            spec.archetype,
            spec.elev_m,
            c_low,
            c_mid,
            c_high,
            pop,
            pmm,
            snow,
            wind_kmh,
            pbl_top_asl_m,
        );

        spots.push(RegionalHuntSpot {
            id: spec.id.to_string(),
            name: spec.name.to_string(),
            state: spec.state.to_string(),
            lat: spec.lat,
            lon: spec.lon,
            elev_m: spec.elev_m,
            distance_miles: (dist_mi * 10.0).round() / 10.0,
            score: score.round(),
            phenomenon,
            weather_icon: icon.to_string(),
            temp_f: (temp_c * 1.8 + 32.0).round(),
            cloud_pct: c_tot.round(),
            precip_prob_pct: pop.round(),
            wind_mph: (wind_kmh * 0.621371).round(),
            causal_note,
            target_hour_local: best_hr,
            signature_hike_name: spec.signature_hike_name.to_string(),
            signature_hike_rt_mi: spec.signature_hike_rt_mi,
            signature_gain_ft: spec.signature_gain_ft,
        });
    }

    spots.sort_by(|a, b| b.score.total_cmp(&a.score));

    let report = RegionalHuntReport {
        date_str: date_str.to_string(),
        phase,
        scope_label,
        fetch_ms: t0.elapsed().as_millis() as u64,
        spots,
    };
    cache::put_json(cache_dir, &cache_key, &report);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hunt_scoring_identifies_cloud_sea_and_busts() {
        let (s1, p1, _) = score_spot_conditions("coastal_ridge", 784.0, 82.0, 10.0, 45.0, 5.0, 0.0, 0.0, 14.0, 420.0);
        assert!(s1 > 75.0 && p1.contains("Cloud-Sea"));

        let (s2, p2, cause) = score_spot_conditions("alpine_peak", 2600.0, 95.0, 92.0, 85.0, 90.0, 4.5, 3.0, 25.0, 1200.0);
        assert!(s2 < 35.0 && p2 == "Stormed Out" && cause.contains("Bust cause"));

        // Active coastal rainstorm MUST be Stormed Out, NEVER Cloud-Sea Breakout!
        let (s3, p3, _) = score_spot_conditions("coastal_ridge", 784.0, 92.0, 88.0, 80.0, 90.0, 4.0, 0.0, 35.0, 420.0);
        assert!(s3 < 35.0 && p3 == "Stormed Out", "Got {} ({})", s3, p3);
    }
}
