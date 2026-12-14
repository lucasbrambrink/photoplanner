//! Pure-Rust Regional "Light-Hunting" Engine & Causal Bust Attribution (`pp-weather/src/hunt.rs`).
//!
//! Evaluates nationwide curated photography spots (or dynamic local compass-ring spots when
//! searching outside catalog regions) using:
//! - **3-point solar corridor sampling (`0 km, 70 km, 160 km` along exact Sunrise/Sunset azimuth)**,
//! - **Commercial-safe direct NOAA GFS + GEFS-Aerosols 550 nm smoke AOD GRIB2 batching** (with
//!   batched Open-Meteo 3-point corridor as an optional accelerator),
//! - **Official NOAA NWS active weather alerts**,
//! - **`verdict.rs`'s unified continuous scoring curve** (zero cliffs, true lead-time inversion
//!   clearance, WMO thunderstorm handling, and smoke AOD attenuation).

use crate::cache;
use crate::nws::fetch_nws_active_alerts;
use crate::providers::sample_commercial_hunt_batch;
use crate::verdict::{score_corridor_window_continuous, wmo_weather_label, LightPhaseMode};
use anyhow::{anyhow, Result};
use chrono::{DateTime, NaiveDate, TimeZone, Utc};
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

#[derive(Debug, Clone)]
struct SpotSpec {
    id: String,
    name: String,
    #[allow(dead_code)]
    region: Option<HuntRegion>,
    state: String,
    lat: f64,
    lon: f64,
    elev_m: f64,
    archetype: &'static str, // "coastal_ridge", "coastal_headland", "alpine_peak", "desert_canyon"
    signature_hike_name: String,
    signature_hike_rt_mi: f32,
    signature_gain_ft: u32,
}

#[derive(Debug, Clone, Copy)]
struct CatalogSpot {
    id: &'static str,
    name: &'static str,
    region: Option<HuntRegion>,
    state: &'static str,
    lat: f64,
    lon: f64,
    elev_m: f64,
    archetype: &'static str,
    signature_hike_name: &'static str,
    signature_hike_rt_mi: f32,
    signature_gain_ft: u32,
}

impl CatalogSpot {
    fn to_spec(self) -> SpotSpec {
        SpotSpec {
            id: self.id.to_string(),
            name: self.name.to_string(),
            region: self.region,
            state: self.state.to_string(),
            lat: self.lat,
            lon: self.lon,
            elev_m: self.elev_m,
            archetype: self.archetype,
            signature_hike_name: self.signature_hike_name.to_string(),
            signature_hike_rt_mi: self.signature_hike_rt_mi,
            signature_gain_ft: self.signature_gain_ft,
        }
    }
}

const REGIONAL_CATALOG: &[CatalogSpot] = &[
    // Bay Area & Central Coast
    CatalogSpot { id: "mt_tam", name: "Mt. Tamalpais East Peak", region: Some(HuntRegion::BayArea), state: "CA", lat: 37.9235, lon: -122.5965, elev_m: 784.0, archetype: "coastal_ridge", signature_hike_name: "Plankwalk & Verna Dunshee Loop", signature_hike_rt_mi: 3.4, signature_gain_ft: 720 },
    CatalogSpot { id: "montara", name: "Montara Mountain North Peak", region: Some(HuntRegion::BayArea), state: "CA", lat: 37.5619, lon: -122.4764, elev_m: 578.0, archetype: "coastal_ridge", signature_hike_name: "North Peak Access Trail", signature_hike_rt_mi: 6.2, signature_gain_ft: 1850 },
    CatalogSpot { id: "hawk_hill", name: "Marin Headlands · Hawk Hill", region: Some(HuntRegion::BayArea), state: "CA", lat: 37.8270, lon: -122.4995, elev_m: 281.0, archetype: "coastal_headland", signature_hike_name: "Hawk Hill Summit Loop", signature_hike_rt_mi: 0.6, signature_gain_ft: 110 },
    CatalogSpot { id: "point_reyes", name: "Point Reyes · Chimney Rock", region: Some(HuntRegion::BayArea), state: "CA", lat: 37.9942, lon: -122.9718, elev_m: 120.0, archetype: "coastal_headland", signature_hike_name: "Chimney Rock Headlands", signature_hike_rt_mi: 1.8, signature_gain_ft: 220 },
    CatalogSpot { id: "purisima", name: "Purisima Creek · Skyline Ridge", region: Some(HuntRegion::BayArea), state: "CA", lat: 37.4365, lon: -122.3450, elev_m: 620.0, archetype: "coastal_ridge", signature_hike_name: "Grabtown Gulch Ridge", signature_hike_rt_mi: 4.2, signature_gain_ft: 890 },
    CatalogSpot { id: "big_sur", name: "Big Sur · Garrapata Bluffs", region: Some(HuntRegion::BayArea), state: "CA", lat: 36.4220, lon: -121.9255, elev_m: 140.0, archetype: "coastal_headland", signature_hike_name: "Soberanes Point & Whale Peak", signature_hike_rt_mi: 3.6, signature_gain_ft: 640 },
    // Sierra Nevada & Yosemite
    CatalogSpot { id: "half_dome", name: "Yosemite · Half Dome / Glacier Pt", region: Some(HuntRegion::Sierra), state: "CA", lat: 37.7459, lon: -119.5332, elev_m: 2694.0, archetype: "alpine_peak", signature_hike_name: "Sentinel Dome & Taft Point", signature_hike_rt_mi: 4.8, signature_gain_ft: 1100 },
    CatalogSpot { id: "el_capitan", name: "Yosemite · El Capitan / Tunnel View", region: Some(HuntRegion::Sierra), state: "CA", lat: 37.7341, lon: -119.6377, elev_m: 2307.0, archetype: "alpine_peak", signature_hike_name: "Stanford Point via Pohono", signature_hike_rt_mi: 4.4, signature_gain_ft: 1350 },
    CatalogSpot { id: "clouds_rest", name: "Yosemite · Clouds Rest Knife-Edge", region: Some(HuntRegion::Sierra), state: "CA", lat: 37.7678, lon: -119.4894, elev_m: 3026.0, archetype: "alpine_peak", signature_hike_name: "Clouds Rest Trail", signature_hike_rt_mi: 13.5, signature_gain_ft: 2300 },
    CatalogSpot { id: "alabama_hills", name: "Eastern Sierra · Mt. Whitney / Alabama Hills", region: Some(HuntRegion::Sierra), state: "CA", lat: 36.6050, lon: -118.1200, elev_m: 1380.0, archetype: "alpine_peak", signature_hike_name: "Mobius Arch & Lone Pine Ridge", signature_hike_rt_mi: 1.2, signature_gain_ft: 150 },
    CatalogSpot { id: "tahoe_emerald", name: "Lake Tahoe · Emerald Bay / Maggie's Peak", region: Some(HuntRegion::Sierra), state: "CA", lat: 38.9542, lon: -120.1102, elev_m: 2050.0, archetype: "alpine_peak", signature_hike_name: "Maggie's Peak South", signature_hike_rt_mi: 3.8, signature_gain_ft: 1680 },
    // Tetons & Northern Rockies
    CatalogSpot { id: "grand_teton", name: "Grand Teton · Schwabacher / Delta Lake", region: Some(HuntRegion::Tetons), state: "WY", lat: 43.7412, lon: -110.8024, elev_m: 3150.0, archetype: "alpine_peak", signature_hike_name: "Delta Lake via Lupine Meadows", signature_hike_rt_mi: 7.4, signature_gain_ft: 2300 },
    CatalogSpot { id: "oxbow_bend", name: "Grand Teton · Mt. Moran / Oxbow Bend", region: Some(HuntRegion::Tetons), state: "WY", lat: 43.8655, lon: -110.5476, elev_m: 2070.0, archetype: "alpine_peak", signature_hike_name: "Hermitage Point Loop", signature_hike_rt_mi: 4.6, signature_gain_ft: 280 },
    CatalogSpot { id: "wind_river", name: "Wind River Range · Cirque of the Towers", region: Some(HuntRegion::Tetons), state: "WY", lat: 42.7755, lon: -109.2368, elev_m: 3320.0, archetype: "alpine_peak", signature_hike_name: "Big Sandy to Jackass Pass", signature_hike_rt_mi: 18.0, signature_gain_ft: 2400 },
    CatalogSpot { id: "glacier_st_mary", name: "Glacier NP · Wild Goose Island", region: Some(HuntRegion::Tetons), state: "MT", lat: 48.6860, lon: -113.5390, elev_m: 1410.0, archetype: "alpine_peak", signature_hike_name: "St. Mary Falls & Sun Point", signature_hike_rt_mi: 3.6, signature_gain_ft: 450 },
    // PNW Cascades & Coast
    CatalogSpot { id: "mt_rainier", name: "Mt. Rainier · Paradise / Skyline", region: Some(HuntRegion::Cascades), state: "WA", lat: 46.8523, lon: -121.7603, elev_m: 2250.0, archetype: "alpine_peak", signature_hike_name: "Skyline Loop to Panorama Pt", signature_hike_rt_mi: 4.5, signature_gain_ft: 1450 },
    CatalogSpot { id: "mt_hood", name: "Mt. Hood · Trillium Lake", region: Some(HuntRegion::Cascades), state: "OR", lat: 45.2712, lon: -121.7388, elev_m: 1100.0, archetype: "alpine_peak", signature_hike_name: "Trillium Lake Rim Loop", signature_hike_rt_mi: 2.0, signature_gain_ft: 80 },
    CatalogSpot { id: "hurricane_ridge", name: "Olympic NP · Hurricane Ridge", region: Some(HuntRegion::Cascades), state: "WA", lat: 47.9692, lon: -123.4986, elev_m: 1597.0, archetype: "coastal_ridge", signature_hike_name: "Hurricane Hill Trail", signature_hike_rt_mi: 3.4, signature_gain_ft: 820 },
    CatalogSpot { id: "cannon_beach", name: "Oregon Coast · Ecola / Haystack Rock", region: Some(HuntRegion::Cascades), state: "OR", lat: 45.9186, lon: -123.9722, elev_m: 145.0, archetype: "coastal_headland", signature_hike_name: "Ecola Point to Indian Beach", signature_hike_rt_mi: 3.8, signature_gain_ft: 560 },
    // Desert Southwest
    CatalogSpot { id: "moab_arch", name: "Arches NP · Delicate Arch", region: Some(HuntRegion::Southwest), state: "UT", lat: 38.7436, lon: -109.4993, elev_m: 1470.0, archetype: "desert_canyon", signature_hike_name: "Delicate Arch Trail", signature_hike_rt_mi: 3.2, signature_gain_ft: 610 },
    CatalogSpot { id: "zion_watchman", name: "Zion NP · Canyon Overlook & Watchman", region: Some(HuntRegion::Southwest), state: "UT", lat: 37.2134, lon: -112.9404, elev_m: 1620.0, archetype: "desert_canyon", signature_hike_name: "Watchman Trail Overlook", signature_hike_rt_mi: 3.3, signature_gain_ft: 420 },
    CatalogSpot { id: "bryce_rim", name: "Bryce Canyon · Inspiration Point", region: Some(HuntRegion::Southwest), state: "UT", lat: 37.6140, lon: -112.1704, elev_m: 2470.0, archetype: "desert_canyon", signature_hike_name: "Navajo Loop & Queen's Garden", signature_hike_rt_mi: 3.1, signature_gain_ft: 650 },
    CatalogSpot { id: "mesa_arch", name: "Canyonlands · Mesa Arch", region: Some(HuntRegion::Southwest), state: "UT", lat: 38.3880, lon: -109.8635, elev_m: 1850.0, archetype: "desert_canyon", signature_hike_name: "Mesa Arch Rim Loop", signature_hike_rt_mi: 0.7, signature_gain_ft: 85 },
    CatalogSpot { id: "grand_canyon", name: "Grand Canyon · Desert View / Hopi Pt", region: Some(HuntRegion::Southwest), state: "AZ", lat: 36.0736, lon: -112.1549, elev_m: 2155.0, archetype: "desert_canyon", signature_hike_name: "Rim Trail to Shoshone Point", signature_hike_rt_mi: 2.2, signature_gain_ft: 180 },
    // Nationwide Expansion (Colorado, Northeast, Appalachians, Great Lakes, Alaska, Hawaii)
    CatalogSpot { id: "rmnp_dream_lake", name: "Rocky Mountain NP · Dream Lake", region: None, state: "CO", lat: 40.3095, lon: -105.6594, elev_m: 3020.0, archetype: "alpine_peak", signature_hike_name: "Dream & Emerald Lake Trail", signature_hike_rt_mi: 3.2, signature_gain_ft: 650 },
    CatalogSpot { id: "maroon_bells", name: "Maroon Bells · Maroon Lake", region: None, state: "CO", lat: 39.0993, lon: -106.9410, elev_m: 2920.0, archetype: "alpine_peak", signature_hike_name: "Crater Lake Trail", signature_hike_rt_mi: 3.8, signature_gain_ft: 680 },
    CatalogSpot { id: "san_juan_sneffels", name: "San Juan Mtns · Dallas Divide / Sneffels", region: None, state: "CO", lat: 38.0970, lon: -107.8835, elev_m: 2735.0, archetype: "alpine_peak", signature_hike_name: "Blue Lakes Lower Basin", signature_hike_rt_mi: 6.2, signature_gain_ft: 1610 },
    CatalogSpot { id: "acadia_cadillac", name: "Acadia NP · Cadillac Mountain", region: None, state: "ME", lat: 44.3526, lon: -68.2251, elev_m: 466.0, archetype: "coastal_ridge", signature_hike_name: "Cadillac North Ridge Trail", signature_hike_rt_mi: 4.4, signature_gain_ft: 1150 },
    CatalogSpot { id: "white_mtns_franconia", name: "White Mountains · Franconia Ridge", region: None, state: "NH", lat: 44.1426, lon: -71.6445, elev_m: 1595.0, archetype: "alpine_peak", signature_hike_name: "Falling Waters & Bridle Path", signature_hike_rt_mi: 8.6, signature_gain_ft: 3800 },
    CatalogSpot { id: "adirondacks_marcy", name: "Adirondacks · Indian Head / High Peaks", region: None, state: "NY", lat: 44.1190, lon: -73.8168, elev_m: 810.0, archetype: "alpine_peak", signature_hike_name: "Indian Head & Fish Hawk Cliffs", signature_hike_rt_mi: 10.6, signature_gain_ft: 1950 },
    CatalogSpot { id: "smokies_clingmans", name: "Great Smoky Mtns · Kuwohi / Clingmans", region: None, state: "NC", lat: 35.5629, lon: -83.4985, elev_m: 2025.0, archetype: "alpine_peak", signature_hike_name: "Andrews Bald via Forney Ridge", signature_hike_rt_mi: 3.6, signature_gain_ft: 890 },
    CatalogSpot { id: "blue_ridge_craggy", name: "Blue Ridge · Craggy Pinnacle", region: None, state: "NC", lat: 35.7042, lon: -82.3765, elev_m: 1796.0, archetype: "alpine_peak", signature_hike_name: "Craggy Pinnacle Trail", signature_hike_rt_mi: 1.4, signature_gain_ft: 250 },
    CatalogSpot { id: "shenandoah_old_rag", name: "Shenandoah · Hawksbill & Stony Man", region: None, state: "VA", lat: 38.5554, lon: -78.3951, elev_m: 1234.0, archetype: "alpine_peak", signature_hike_name: "Hawksbill Loop Trail", signature_hike_rt_mi: 2.9, signature_gain_ft: 860 },
    CatalogSpot { id: "pictured_rocks", name: "Lake Superior · Pictured Rocks", region: None, state: "MI", lat: 46.5655, lon: -86.3182, elev_m: 225.0, archetype: "coastal_headland", signature_hike_name: "Chapel Loop Cliffs", signature_hike_rt_mi: 10.2, signature_gain_ft: 620 },
    CatalogSpot { id: "badlands_yellow_mounds", name: "Badlands NP · Pinnacles Overlook", region: None, state: "SD", lat: 43.8832, lon: -102.2280, elev_m: 970.0, archetype: "desert_canyon", signature_hike_name: "Notch & Castle Trail", signature_hike_rt_mi: 1.5, signature_gain_ft: 200 },
    CatalogSpot { id: "denali_wonder_lake", name: "Denali · Reflection Pond / Wonder Lake", region: None, state: "AK", lat: 63.4835, lon: -150.8712, elev_m: 620.0, archetype: "alpine_peak", signature_hike_name: "McKinley Bar Trail", signature_hike_rt_mi: 5.0, signature_gain_ft: 300 },
    CatalogSpot { id: "hatcher_pass", name: "Alaska · Hatcher Pass / Summit Lake", region: None, state: "AK", lat: 61.7717, lon: -149.2864, elev_m: 1185.0, archetype: "alpine_peak", signature_hike_name: "April Bowl Ridge Trail", signature_hike_rt_mi: 3.2, signature_gain_ft: 1100 },
    CatalogSpot { id: "haleakala_summit", name: "Maui · Haleakalā Crater Summit", region: None, state: "HI", lat: 20.7097, lon: -156.2533, elev_m: 3055.0, archetype: "coastal_ridge", signature_hike_name: "Sliding Sands to Ka Lu'u o ka O'o", signature_hike_rt_mi: 5.0, signature_gain_ft: 1400 },
    CatalogSpot { id: "na_pali_kalalau", name: "Kauai · Kalalau Lookout / Nā Pali", region: None, state: "HI", lat: 22.1489, lon: -159.6462, elev_m: 1220.0, archetype: "coastal_ridge", signature_hike_name: "Awa'awapuhi Ridge Trail", signature_hike_rt_mi: 6.2, signature_gain_ft: 1650 },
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
    #[serde(default)]
    pub corridor_gate_open_pct: f32,
    #[serde(default)]
    pub aod_550: f32,
    #[serde(default)]
    pub active_alert: Option<String>,
    /// Dominant photographic light archetype at this spot for the target window
    #[serde(default)]
    pub dominant_archetype: Option<crate::archetypes::LightArchetypeId>,
    /// Probability (%) of the dominant archetype (`0..=100`)
    #[serde(default)]
    pub dominant_archetype_pct: u8,
    /// Full 7-archetype probability breakdown `(id, pct)` summing to 100%
    #[serde(default)]
    pub archetype_scores: Vec<(crate::archetypes::LightArchetypeId, u8)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegionalHuntReport {
    pub date_str: String,
    pub phase: HuntPhase,
    pub scope_label: String,
    pub fetch_ms: u64,
    #[serde(default)]
    pub target_archetype: Option<crate::archetypes::LightArchetypeId>,
    pub spots: Vec<RegionalHuntSpot>,
}

fn haversine_miles(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let r_mi = 3958.7613;
    let p1 = lat1.to_radians();
    let p2 = lat2.to_radians();
    let dp = (lat2 - lat1).to_radians();
    let dl = (lon2 - lon1).to_radians();
    let a = ((dp * 0.5).sin().powi(2) + p1.cos() * p2.cos() * (dl * 0.5).sin().powi(2))
        .clamp(0.0, 1.0);
    2.0 * r_mi * a.sqrt().asin()
}

fn destination_latlon_km(lat: f64, lon: f64, bearing_deg: f64, dist_km: f64) -> (f64, f64) {
    let r = 6371.0_f64;
    let ang = dist_km / r;
    let lat1 = lat.to_radians();
    let lon1 = lon.to_radians();
    let brng = bearing_deg.to_radians();
    let lat2 = (lat1.sin() * ang.cos() + lat1.cos() * ang.sin() * brng.cos()).asin();
    let lon2 = lon1
        + (brng.sin() * ang.sin() * lat1.cos()).atan2(ang.cos() - lat1.sin() * lat2.sin());
    (lat2.to_degrees(), lon2.to_degrees())
}

/// Synthesizes local dynamic compass-ring spots inside `radius_mi` when no curated catalog spots
/// exist nearby (fixes returning 2,000-mile-away California spots under `"Within 50 mi"`!).
fn synthesize_local_radius_spots(origin_lat: f64, origin_lon: f64, radius_mi: u32) -> Vec<(SpotSpec, f64)> {
    let r_mi = (radius_mi.max(10)) as f64;
    let mut out = Vec::with_capacity(7);
    out.push((
        SpotSpec {
            id: "local_center".into(),
            name: "Current Area (Origin)".into(),
            region: None,
            state: "LOCAL".into(),
            lat: origin_lat,
            lon: origin_lon,
            elev_m: 300.0,
            archetype: "alpine_peak",
            signature_hike_name: "Local Horizon Search".into(),
            signature_hike_rt_mi: 0.0,
            signature_gain_ft: 0,
        },
        0.0,
    ));
    let bearings: [(&str, f64, f64); 6] = [
        ("N", 0.0, 0.72),
        ("NE", 60.0, 0.72),
        ("SE", 120.0, 0.72),
        ("S", 180.0, 0.72),
        ("SW", 240.0, 0.72),
        ("NW", 300.0, 0.72),
    ];
    for (dir, brng, frac) in bearings {
        let d_mi = (r_mi * frac).clamp(5.0, r_mi);
        let (slat, slon) = destination_latlon_km(origin_lat, origin_lon, brng, d_mi * 1.609344);
        out.push((
            SpotSpec {
                id: format!("local_{}", dir.to_lowercase()),
                name: format!("{:.0} mi {} Sector", d_mi, dir),
                region: None,
                state: "LOCAL".into(),
                lat: slat,
                lon: slon,
                elev_m: 300.0,
                archetype: "alpine_peak",
                signature_hike_name: format!("{} Horizon Sector", dir),
                signature_hike_rt_mi: 0.0,
                signature_gain_ft: 0,
            },
            d_mi,
        ));
    }
    out
}

/// Evaluates a regional hunt candidate using the unified continuous scoring curve from `verdict.rs`,
/// 3-point solar corridor gate transmittance (`0/70/160 km`), GEFS-Aerosols smoke AOD, WMO storm
/// classification, true lead-time inversion clearance, and NWS active alerts.
#[allow(clippy::too_many_arguments)]
pub fn score_spot_conditions_unified(
    archetype: &str,
    elev_m: f64,
    cloud_low: f64,
    cloud_mid: f64,
    cloud_high: f64,
    corridor_gate_open_pct: f64,
    precip_prob: f64,
    precip_mm: f64,
    snow_cm: f64,
    wmo_code: i32,
    wind_kmh: f64,
    visibility_m: f64,
    aod_550: f32,
    pbl_top_asl_m: f64,
    lead_hours: f64,
    phase: HuntPhase,
    active_alert: Option<&str>,
) -> (f64, String, String) {
    let phase_mode = match phase {
        HuntPhase::Sunrise => LightPhaseMode::SunriseGolden,
        HuntPhase::Sunset => LightPhaseMode::SunsetGolden,
    };
    let is_thunder = matches!(wmo_code, 95 | 96 | 99);
    let gate_open = corridor_gate_open_pct.clamp(2.0, 99.0);
    let aod = aod_550.clamp(0.04, 2.5);

    // 1. Active Thunderstorm / Severe Precip FIRST (no coastal rainstorm can become Cloud-Sea Breakout!)
    if is_thunder || snow_cm >= 0.4 || precip_mm >= 1.5 || precip_prob >= 72.0 {
        let storm_break = !is_thunder && cloud_low < 78.0 && cloud_mid < 80.0 && gate_open >= 38.0;
        if storm_break {
            return (
                (58.0 - (precip_mm * 3.5).min(14.0)).clamp(38.0, 62.0),
                "Moody Storm-Break Shafts".to_string(),
                format!(
                    "Passing showers with {:.0}% open corridor gate — dramatic crepuscular shafts possible.",
                    gate_open
                ),
            );
        }
        let kind = if is_thunder {
            "active thunderstorms"
        } else if snow_cm >= 0.4 {
            "heavy alpine snow"
        } else {
            "steady rain & solid cloud deck"
        };
        return (
            (26.0 - precip_mm * 3.0 - if is_thunder { 8.0 } else { 0.0 }).clamp(6.0, 32.0),
            "Stormed Out".to_string(),
            format!(
                "Bust cause: {} ({:.0}% precip) blocks direct horizon beam.",
                kind, precip_prob
            ),
        );
    }

    // 2. Coastal Cloud-Sea Breakout with TRUE lead-time inversion clearance + corridor gate + smoke check
    let (clearance_pct_f32, _) = crate::calibration::calibrate_inversion_clearance_pct(
        elev_m,
        pbl_top_asl_m,
        lead_hours.clamp(0.5, 168.0),
        false,
    );
    let clearance_pct = clearance_pct_f32 as f64;
    if archetype == "coastal_ridge"
        && cloud_low >= 45.0
        && clearance_pct >= 58.0
        && cloud_mid < 58.0
        && aod < 0.70
    {
        let clearance_bonus = ((clearance_pct - 55.0) / 45.0).clamp(0.0, 1.0) * 14.0;
        let mid_pen = ((cloud_mid - 25.0).max(0.0) * 0.42).min(18.0);
        let gate_bonus = ((gate_open - 50.0) / 50.0).clamp(-0.5, 0.5) * 10.0;
        let mut s = (68.0
            + clearance_bonus
            + gate_bonus
            + (cloud_high * 0.14).min(12.0)
            - mid_pen
            - precip_mm * 10.0)
            .clamp(28.0, 96.0);
        if active_alert.is_some() {
            s = s.min(62.0);
        }
        return (
            s,
            "Cloud-Sea Breakout".to_string(),
            format!(
                "Ridge ({:.0} ft) clears marine stratus top (~{:.0} ft ASL, {:.0}% odds · {:.0}% corridor gate).",
                elev_m * 3.28084,
                pbl_top_asl_m * 3.28084,
                clearance_pct,
                gate_open
            ),
        );
    }

    // 3. Shared unified continuous scorer from `verdict.rs` (zero 24.7-pt cliffs, zero bluebird precip bypass!)
    let (base_sc, _grade, base_summary) = score_corridor_window_continuous(
        cloud_low as f32,
        cloud_mid as f32,
        cloud_high as f32,
        gate_open as f32,
        precip_mm as f32,
        precip_prob as f32,
        wmo_code,
        aod,
        visibility_m as f32,
        elev_m,
        phase_mode,
    );
    let wind_pen = ((wind_kmh - 35.0).max(0.0) * 0.25).min(8.0);
    let mut score = (base_sc as f64 - wind_pen).clamp(6.0, 96.0);

    // Cap score on severe NWS warnings (Blizzard, Tornado, Severe Thunderstorm, Flood, Red Flag)
    if let Some(alert) = active_alert {
        let al = alert.to_lowercase();
        if al.contains("warning") || al.contains("blizzard") || al.contains("red flag") {
            score = score.min(48.0);
        } else {
            score = score.min(72.0);
        }
    }

    let total_c = cloud_low.max(cloud_mid).max(cloud_high);
    let phenomenon = if let Some(alert) = active_alert.filter(|a| {
        let l = a.to_lowercase();
        l.contains("warning") || l.contains("blizzard")
    }) {
        format!("Alert: {}", alert)
    } else if aod >= 0.75 {
        "Heavy Wildfire Smoke".to_string()
    } else if score < 36.0 {
        "Flat Overcast".to_string()
    } else if gate_open < 38.0 {
        "Blocked Horizon Gate".to_string()
    } else if total_c < 20.0 && gate_open >= 65.0 && precip_mm < 0.05 && precip_prob < 25.0 {
        if archetype == "desert_canyon" {
            "Clean Sandstone Glow".to_string()
        } else {
            "Crisp Alpine Alpenglow".to_string()
        }
    } else if (24.0..=82.0).contains(&cloud_high) && cloud_low < 38.0 && gate_open >= 55.0 {
        "Cirrus Sky Burner".to_string()
    } else {
        "Sculpted Golden Clouds".to_string()
    };

    let causal_note = if let Some(alert) = active_alert {
        format!("NWS {}: {} (corridor gate {:.0}%).", alert, base_summary, gate_open)
    } else if aod >= 0.75 {
        format!(
            "Bust cause: heavy wildfire smoke (AOD {:.2}) washes out distant contrast.",
            aod
        )
    } else if gate_open < 38.0 && cloud_low < 45.0 {
        format!(
            "Bust cause: distant cloud wall blocks {:.0}% of the 70–160 km solar horizon gate.",
            100.0 - gate_open
        )
    } else if archetype.starts_with("coastal") && cloud_low >= 70.0 && elev_m < pbl_top_asl_m {
        format!(
            "Bust cause: immersed beneath marine fog deck ({:.0}% low cloud, top ~{:.0} ft ASL).",
            cloud_low,
            pbl_top_asl_m * 3.28084
        )
    } else {
        base_summary
    };

    (score, phenomenon, causal_note)
}

/// Backward-compatible wrapper preserving the existing internal helper signature for unit tests.
#[cfg(test)]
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
    let gate_open = (100.0 - (cloud_low * 0.72 + cloud_mid * 0.42 + cloud_high * 0.08)).clamp(5.0, 96.0);
    score_spot_conditions_unified(
        archetype,
        elev_m,
        cloud_low,
        cloud_mid,
        cloud_high,
        gate_open,
        precip_prob,
        precip_mm,
        snow_cm,
        0,
        wind_kmh,
        24_000.0,
        0.09,
        pbl_top_asl_m,
        6.0,
        HuntPhase::Sunset,
        None,
    )
}

/// Estimates target local hour, valid UTC timestamp, and solar azimuth for `(lat, lon, date_str, phase)`.
fn find_phase_hour_and_azimuth(
    lat: f64,
    lon: f64,
    naive: NaiveDate,
    utc_off_sec: i64,
    phase: HuntPhase,
) -> (usize, DateTime<Utc>, f64) {
    let mut best_hr = match phase {
        HuntPhase::Sunrise => 7usize,
        HuntPhase::Sunset => 17usize,
    };
    let mut best_el_err = f64::INFINITY;
    let mut best_utc = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
        + chrono::Duration::seconds((best_hr as i64) * 3600 + 1800 - utc_off_sec);
    let mut best_az = match phase {
        HuntPhase::Sunrise => 90.0,
        HuntPhase::Sunset => 270.0,
    };
    for h in 0usize..24usize {
        let utc_dt = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
            + chrono::Duration::seconds((h as i64) * 3600 + 1800 - utc_off_sec);
        let sp0 = solar_position(lat, lon, utc_dt);
        let sp1 = solar_position(lat, lon, utc_dt + chrono::Duration::minutes(15));
        let rising = sp1.apparent_elevation_deg >= sp0.apparent_elevation_deg;
        let phase_ok = match phase {
            HuntPhase::Sunrise => rising,
            HuntPhase::Sunset => !rising,
        };
        if !phase_ok {
            continue;
        }
        let err = (sp0.apparent_elevation_deg - 2.0).abs();
        if err < best_el_err {
            best_el_err = err;
            best_hr = h;
            best_utc = utc_dt;
            best_az = sp0.azimuth_deg;
        }
    }
    (best_hr, best_utc, best_az)
}

/// Runs a regional light hunt over all spots matching `scope`, sampling a 3-point solar corridor
/// (`0, 70, 160 km`) + GEFS-Aerosols smoke AOD + NWS active alerts via commercial-safe GRIB2 grids
/// (with batched Open-Meteo 3-point corridor as an optional accelerator).
pub fn run_regional_light_hunt(
    origin_lat: f64,
    origin_lon: f64,
    scope: HuntScope,
    date_str: &str,
    phase: HuntPhase,
    cache_dir: &Path,
) -> Result<RegionalHuntReport> {
    run_regional_light_hunt_for_archetype(origin_lat, origin_lon, scope, date_str, phase, None, cache_dir)
}

/// Re-ranks hunt spots in place for a requested `LightArchetypeId` (e.g., `GiantSoftbox` or
/// `ClearingStorm`), leaving spots sorted by best match for that photographic light regime.
pub fn apply_target_archetype_ranking(
    spots: &mut [RegionalHuntSpot],
    target_archetype: Option<crate::archetypes::LightArchetypeId>,
) {
    let Some(target) = target_archetype else {
        spots.sort_by(|a, b| b.score.total_cmp(&a.score));
        return;
    };
    for sp in spots.iter_mut() {
        let arch_prob = sp
            .archetype_scores
            .iter()
            .find(|(id, _)| *id == target)
            .map(|(_, p)| *p as f64)
            .unwrap_or(0.0);
        // For calm overcast/mist archetypes, don't penalize spots just because a sunset-biased base score
        // grades overcast low — judge calm wind & hazard safety instead!
        let base_adj = match target {
            crate::archetypes::LightArchetypeId::GiantSoftbox
            | crate::archetypes::LightArchetypeId::AtmosphericDiffusion => {
                let alert_pen = if sp.active_alert.is_some() { 20.0 } else { 0.0 };
                let wind_pen = (sp.wind_mph - 12.0).max(0.0) * 0.9;
                (76.0 - alert_pen - wind_pen).clamp(15.0, 88.0)
            }
            _ => sp.score,
        };
        sp.score = (0.68 * arch_prob + 0.32 * base_adj).round().clamp(1.0, 99.0);
    }
    spots.sort_by(|a, b| {
        let pa = a
            .archetype_scores
            .iter()
            .find(|(id, _)| *id == target)
            .map(|(_, p)| *p)
            .unwrap_or(0);
        let pb = b
            .archetype_scores
            .iter()
            .find(|(id, _)| *id == target)
            .map(|(_, p)| *p)
            .unwrap_or(0);
        b.score.total_cmp(&a.score).then_with(|| pb.cmp(&pa))
    });
}

/// Archetype-aware regional light hunt: computes every spot's 7-archetype probability distribution
/// and optionally re-ranks spots to surface the strongest match for `target_archetype`.
pub fn run_regional_light_hunt_for_archetype(
    origin_lat: f64,
    origin_lon: f64,
    scope: HuntScope,
    date_str: &str,
    phase: HuntPhase,
    target_archetype: Option<crate::archetypes::LightArchetypeId>,
    cache_dir: &Path,
) -> Result<RegionalHuntReport> {
    if cache::validate_iso_date(date_str).is_none() {
        return Err(anyhow!("Invalid ISO date '{}'", date_str));
    }
    let t0 = std::time::Instant::now();
    let (scope_label, mut candidates): (String, Vec<(SpotSpec, f64)>) = match scope {
        HuntScope::Region(reg) => {
            let list = REGIONAL_CATALOG
                .iter()
                .filter(|s| s.region == Some(reg))
                .map(|s| (s.to_spec(), haversine_miles(origin_lat, origin_lon, s.lat, s.lon)))
                .collect();
            (reg.label().to_string(), list)
        }
        HuntScope::RadiusMiles(rad) => {
            let mut list: Vec<(SpotSpec, f64)> = REGIONAL_CATALOG
                .iter()
                .map(|s| (s.to_spec(), haversine_miles(origin_lat, origin_lon, s.lat, s.lon)))
                .filter(|(_, d)| *d <= rad as f64)
                .collect();
            if list.is_empty() {
                // Dynamically sample the user's true local radius instead of returning 2,000-mi-away Western spots!
                list = synthesize_local_radius_spots(origin_lat, origin_lon, rad);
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
    let cache_key = format!("hunt_v5_{}_{}_{}", scope_key, date_str, phase.label());
    if let Some(mut cached) = cache::get_json::<RegionalHuntReport>(cache_dir, &cache_key, 1200) {
        for sp in &mut cached.spots {
            let d = haversine_miles(origin_lat, origin_lon, sp.lat, sp.lon);
            sp.distance_miles = (d * 10.0).round() / 10.0;
        }
        cached.target_archetype = target_archetype;
        apply_target_archetype_ranking(&mut cached.spots, target_archetype);
        return Ok(cached);
    }

    let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
        .unwrap_or_else(|_| Utc::now().date_naive());

    // Precompute per-spot approximate target hour, UTC, solar azimuth, and 70/160 km corridor endpoints
    let mut spot_geom: Vec<(usize, DateTime<Utc>, f64, (f64, f64), (f64, f64))> =
        Vec::with_capacity(candidates.len());
    for (spec, _) in &candidates {
        let approx_off_s = (spec.lon / 15.0).round() as i64 * 3600;
        let (hr, utc, az) = find_phase_hour_and_azimuth(spec.lat, spec.lon, naive, approx_off_s, phase);
        let p70 = destination_latlon_km(spec.lat, spec.lon, az, 70.0);
        let p160 = destination_latlon_km(spec.lat, spec.lon, az, 160.0);
        spot_geom.push((hr, utc, az, p70, p160));
    }

    let rep_utc = spot_geom
        .first()
        .map(|g| g.1)
        .unwrap_or_else(Utc::now);
    let comm_queries: Vec<(f64, f64, f64, f64)> = candidates
        .iter()
        .zip(spot_geom.iter())
        .map(|((spec, _), g)| (spec.lat, spec.lon, spec.elev_m, g.2))
        .collect();

    // Fetch Commercial GRIB2 3-pt corridor + GEFS-Aerosols, optional Open-Meteo 3-pt corridor,
    // and NWS active alerts concurrently!
    let (comm_samples, om_json_opt, nws_alerts) = std::thread::scope(|s| {
        let h_comm = s.spawn(|| sample_commercial_hunt_batch(&comm_queries, rep_utc));

        let h_om = s.spawn(|| -> Option<serde_json::Value> {
            let (base_url, api_key_q) = crate::open_meteo::open_meteo_base_url().ok()?;
            // 3 points per candidate: [origin_i, gate70_i, gate160_i] -> single batched HTTP call!
            let mut lats = Vec::with_capacity(candidates.len() * 3);
            let mut lons = Vec::with_capacity(candidates.len() * 3);
            for ((spec, _), g) in candidates.iter().zip(spot_geom.iter()) {
                lats.push(format!("{:.4}", spec.lat));
                lons.push(format!("{:.4}", spec.lon));
                lats.push(format!("{:.4}", g.3 .0));
                lons.push(format!("{:.4}", g.3 .1));
                lats.push(format!("{:.4}", g.4 .0));
                lons.push(format!("{:.4}", g.4 .1));
            }
            let url = format!(
                "{}?latitude={}&longitude={}&hourly=temperature_2m,cloud_cover,cloud_cover_low,cloud_cover_mid,cloud_cover_high,precipitation_probability,precipitation,snowfall,weather_code,wind_speed_10m,visibility,boundary_layer_height&start_date={}&end_date={}&timezone=auto{}",
                base_url,
                lats.join(","),
                lons.join(","),
                date_str,
                date_str,
                api_key_q
            );
            let resp = cache::http_client().get(&url).call().ok()?;
            let bytes = cache::read_bounded(resp.into_reader(), 6 * 1024 * 1024).ok()?;
            serde_json::from_slice::<serde_json::Value>(&bytes).ok()
        });

        // Lightweight NWS active alerts (cached 15 min) for US candidates (first 6 to keep burst tiny)
        let h_alerts = s.spawn(|| -> Vec<Option<String>> {
            let mut alerts = vec![None; candidates.len()];
            for (i, (spec, _)) in candidates.iter().take(6).enumerate() {
                if (18.0..=72.0).contains(&spec.lat) && (-168.0..=-65.0).contains(&spec.lon) {
                    let list = fetch_nws_active_alerts(spec.lat, spec.lon, cache_dir);
                    if let Some(first) = list.first() {
                        alerts[i] = Some(first.event.clone());
                    }
                }
            }
            alerts
        });

        (
            h_comm.join().unwrap_or_default(),
            h_om.join().unwrap_or(None),
            h_alerts.join().unwrap_or_else(|_| vec![None; candidates.len()]),
        )
    });

    let om_items: Vec<&serde_json::Value> = match om_json_opt.as_ref() {
        Some(v) => {
            if let Some(arr) = v.as_array() {
                arr.iter().collect()
            } else {
                vec![v]
            }
        }
        None => Vec::new(),
    };

    if om_items.is_empty() && comm_samples.iter().all(|c| c.is_none()) {
        return Err(anyhow!(
            "Regional hunt failed: neither commercial GRIB2 feeds nor Open-Meteo returned data"
        ));
    }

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

    let now_utc = Utc::now();
    let mut spots = Vec::with_capacity(candidates.len());

    for (i, (spec, dist_mi)) in candidates.iter().enumerate() {
        let comm_opt = comm_samples.get(i).and_then(|c| c.as_ref());
        let om_origin = om_items.get(i * 3).copied();
        let om_g70 = om_items.get(i * 3 + 1).copied();
        let om_g160 = om_items.get(i * 3 + 2).copied();

        let (
            best_hr,
            target_utc,
            temp_c,
            c_tot,
            c_low,
            c_mid,
            c_high,
            corridor_gate_open,
            pop,
            pmm,
            snow,
            wind_kmh,
            vis_m,
            pbl_top_asl_m,
            wmo,
            aod_550,
        ) = if let Some(item) = om_origin.filter(|v| v.get("hourly").is_some()) {
            let h_obj = item.get("hourly").unwrap();
            let utc_off = item
                .get("utc_offset_seconds")
                .and_then(|v| v.as_i64())
                .unwrap_or((spec.lon / 15.0).round() as i64 * 3600);
            let model_sfc_elev_m = item
                .get("elevation")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0)
                .max(0.0);
            let (best_hr, target_utc, _) =
                find_phase_hour_and_azimuth(spec.lat, spec.lon, naive, utc_off, phase);

            let mut temp_c = arr_f(h_obj, "temperature_2m", best_hr, 10.0);
            // Topographic lapse adjustment between Open-Meteo cell elevation and true summit elevation
            let dz_m = spec.elev_m - model_sfc_elev_m;
            if dz_m.abs() > 120.0 && dz_m.abs() < 3500.0 {
                temp_c -= dz_m * 0.0065;
            }
            let c_low = arr_f(h_obj, "cloud_cover_low", best_hr, 15.0);
            let c_mid = arr_f(h_obj, "cloud_cover_mid", best_hr, 15.0);
            let c_high = arr_f(h_obj, "cloud_cover_high", best_hr, 20.0);
            let c_tot = arr_f(h_obj, "cloud_cover", best_hr, c_low.max(c_mid).max(c_high));
            let pop = arr_f(h_obj, "precipitation_probability", best_hr, 0.0);
            let pmm = arr_f(h_obj, "precipitation", best_hr, 0.0);
            let snow = arr_f(h_obj, "snowfall", best_hr, 0.0);
            let wind_kmh = arr_f(h_obj, "wind_speed_10m", best_hr, 10.0);
            let vis_m = arr_f(h_obj, "visibility", best_hr, 24_000.0);
            let pbl_agl_m = arr_f(h_obj, "boundary_layer_height", best_hr, 550.0);
            let wmo = arr_i(h_obj, "weather_code", best_hr, 0);

            // Compute true 3-point solar corridor transmittance (`70 km` + `160 km` with timezone alignment!)
            let sample_gate_tau = |g_opt: Option<&serde_json::Value>, weight_low: f64| -> Option<f64> {
                let gi = g_opt?;
                let gh = gi.get("hourly")?;
                let g_off = gi
                    .get("utc_offset_seconds")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(utc_off);
                let delta_h = (g_off - utc_off) / 3600;
                let g_hr = ((best_hr as i64 + delta_h).clamp(0, 23)) as usize;
                let gl = (arr_f(gh, "cloud_cover_low", g_hr, c_low) / 100.0).clamp(0.0, 1.0);
                let gm = (arr_f(gh, "cloud_cover_mid", g_hr, c_mid) / 100.0).clamp(0.0, 1.0);
                let ghigh = (arr_f(gh, "cloud_cover_high", g_hr, c_high) / 100.0).clamp(0.0, 1.0);
                let gp = arr_f(gh, "precipitation", g_hr, 0.0).max(0.0);
                Some((gl * weight_low + gm * 0.65 + ghigh * 0.12 + (gp * 0.65).min(1.5)).clamp(0.0, 2.2))
            };
            let elev_low_relief = ((spec.elev_m - 1400.0) / 2000.0).clamp(0.0, 1.0) * 0.45;
            let w_low_70 = 1.15 * (1.0 - elev_low_relief);
            let w_low_160 = 0.65 * (1.0 - elev_low_relief * 1.2).max(0.15);
            let tau70 = sample_gate_tau(om_g70, w_low_70);
            let tau160 = sample_gate_tau(om_g160, w_low_160);
            let om_gate_open = match (tau70, tau160) {
                (Some(t70), Some(t160)) => {
                    let eff = 0.60 * t70 + 0.40 * t160;
                    (100.0 * (-1.30 * eff).exp()).clamp(2.0, 99.0)
                }
                (Some(t70), None) => (100.0 * (-1.30 * t70).exp()).clamp(2.0, 99.0),
                _ => (100.0 - (c_low * 0.72 + c_mid * 0.42 + c_high * 0.08)).clamp(5.0, 96.0),
            };

            let (gate_open, aod) = if let Some(cs) = comm_opt {
                let c_tau = ((cs.gate_low_pct as f64 / 100.0) * w_low_70
                    + (cs.gate_mid_pct as f64 / 100.0) * 0.65
                    + (cs.gate_high_pct as f64 / 100.0) * 0.12)
                    .clamp(0.0, 2.2);
                let c_gate_open = (100.0 * (-1.30 * c_tau).exp()).clamp(2.0, 99.0);
                (0.60 * om_gate_open + 0.40 * c_gate_open, cs.aod_550)
            } else {
                (om_gate_open, 0.09)
            };

            let pbl_base_asl = if spec.archetype.starts_with("coastal") {
                model_sfc_elev_m.min(200.0)
            } else {
                model_sfc_elev_m
            };
            let pbl_top_asl_m = (pbl_base_asl + pbl_agl_m).clamp(120.0, 4500.0);

            (
                best_hr,
                target_utc,
                temp_c,
                c_tot,
                c_low,
                c_mid,
                c_high,
                gate_open,
                pop,
                pmm,
                snow,
                wind_kmh,
                vis_m,
                pbl_top_asl_m,
                wmo,
                aod,
            )
        } else if let Some(cs) = comm_opt {
            // Pure commercial-safe GRIB2 path (NOAA GFS 3-point corridor + GEFS-Aerosols smoke AOD)!
            let (best_hr, target_utc, _, _, _) = spot_geom[i];
            let elev_low_relief = ((spec.elev_m - 1400.0) / 2000.0).clamp(0.0, 1.0) * 0.45;
            let w_low = 1.10 * (1.0 - elev_low_relief);
            let g_tau = ((cs.gate_low_pct as f64 / 100.0) * w_low
                + (cs.gate_mid_pct as f64 / 100.0) * 0.65
                + (cs.gate_high_pct as f64 / 100.0) * 0.12
                + (cs.precip_mm_hr as f64 * 0.55).min(1.5))
            .clamp(0.0, 2.2);
            let gate_open = (100.0 * (-1.30 * g_tau).exp()).clamp(2.0, 99.0);
            let is_snow = cs.precip_mm_hr >= 0.15 && cs.temp_c <= 1.0;
            let wmo = if is_snow {
                73
            } else if cs.precip_mm_hr >= 0.25 {
                63
            } else if cs.cloud_total_pct >= 75.0 {
                3
            } else if cs.cloud_total_pct >= 30.0 {
                2
            } else {
                0
            };
            let pop = cs
                .precip_prob_pct
                .map(|p| p as f64)
                .unwrap_or_else(|| if cs.precip_mm_hr >= 0.25 { 70.0 } else { 10.0 });
            let snow = if is_snow {
                cs.precip_mm_hr as f64 * 0.9
            } else {
                0.0
            };
            let pbl_top_asl_m = if spec.archetype.starts_with("coastal") {
                600.0
            } else {
                (spec.elev_m + 600.0).clamp(400.0, 4200.0)
            };
            (
                best_hr,
                target_utc,
                cs.temp_c as f64,
                cs.cloud_total_pct as f64,
                cs.cloud_low_pct as f64,
                cs.cloud_mid_pct as f64,
                cs.cloud_high_pct as f64,
                gate_open,
                pop,
                cs.precip_mm_hr as f64,
                snow,
                cs.wind_kmh as f64,
                cs.visibility_m as f64,
                pbl_top_asl_m,
                wmo,
                cs.aod_550,
            )
        } else {
            continue;
        };

        let lead_hours = ((target_utc - now_utc).num_minutes() as f64 / 60.0).max(0.5);
        let active_alert = nws_alerts.get(i).and_then(|a| a.as_deref());
        let (icon, _, _) = wmo_weather_label(wmo);

        let (score, phenomenon, causal_note) = score_spot_conditions_unified(
            spec.archetype,
            spec.elev_m,
            c_low,
            c_mid,
            c_high,
            corridor_gate_open,
            pop,
            pmm,
            snow,
            wmo,
            wind_kmh,
            vis_m,
            aod_550,
            pbl_top_asl_m,
            lead_hours,
            phase,
            active_alert,
        );

        // Compute full 7-archetype photographic light distribution for this spot's golden-hour window
        let high_canvas = crate::troposphere::smooth_high_cloud_canvas(c_high as f32);
        let mid_canvas = crate::troposphere::smooth_mid_cloud_canvas(c_mid as f32);
        let gate_f = (corridor_gate_open as f32 / 100.0).clamp(0.0, 1.0);
        let canvas_glow =
            ((high_canvas * 0.58 + mid_canvas * 0.42) * 100.0 * (0.35 + 0.65 * gate_f))
                .clamp(0.0, 100.0);
        let is_coastal_spot = spec.archetype.starts_with("coastal");
        let p50_est = if pmm >= 0.3 || snow >= 0.15 {
            (corridor_gate_open as f32 * 0.25).min(18.0)
        } else {
            corridor_gate_open as f32
        };
        let half_spread = if phenomenon.contains("Clearing Storm") || (c_mid >= 30.0 && c_mid <= 70.0 && corridor_gate_open >= 35.0) {
            24.0
        } else if c_low >= 75.0 && corridor_gate_open < 30.0 {
            8.0
        } else {
            13.0
        };
        let arch_prof = crate::archetypes::compute_light_archetypes(
            &crate::archetypes::LightArchetypeInputs {
                sun_el_deg: 2.5,
                p10_pct: (p50_est - half_spread).clamp(0.0, 100.0),
                p50_pct: p50_est.clamp(0.0, 100.0),
                p90_pct: (p50_est + half_spread).clamp(0.0, 100.0),
                cloud_low_pct: c_low as f32,
                cloud_mid_pct: c_mid as f32,
                cloud_high_pct: c_high as f32,
                fog_pct: if vis_m < 4500.0 {
                    Some(((5000.0 - vis_m) / 45.0).clamp(20.0, 95.0) as f32)
                } else {
                    None
                },
                fog_top_m: if is_coastal_spot && c_low >= 45.0 {
                    pbl_top_asl_m as f32
                } else {
                    0.0
                },
                target_elev_m: spec.elev_m as f32,
                canvas_glow_score: canvas_glow,
                aod_550,
                high_optical_depth: None,
                inversion_delta_t_c: if is_coastal_spot && c_low >= 45.0 { 1.8 } else { 0.0 },
                visibility_m: vis_m as f32,
                rh_pct: if pmm >= 0.2 || vis_m < 5000.0 { 90.0 } else { 58.0 },
                direct_beam_pct: Some(p50_est),
                terrain_disk_fraction: 1.0,
                is_coastal: is_coastal_spot,
            },
        );
        let archetype_scores: Vec<(crate::archetypes::LightArchetypeId, u8)> = arch_prof
            .ranked
            .iter()
            .map(|e| (e.id, e.prob_pct))
            .collect();

        spots.push(RegionalHuntSpot {
            id: spec.id.clone(),
            name: spec.name.clone(),
            state: spec.state.clone(),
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
            signature_hike_name: spec.signature_hike_name.clone(),
            signature_hike_rt_mi: spec.signature_hike_rt_mi,
            signature_gain_ft: spec.signature_gain_ft,
            corridor_gate_open_pct: corridor_gate_open.round() as f32,
            aod_550,
            active_alert: active_alert.map(|s| s.to_string()),
            dominant_archetype: Some(arch_prof.dominant),
            dominant_archetype_pct: arch_prof.dominant_prob_pct,
            archetype_scores,
        });
    }

    spots.sort_by(|a, b| b.score.total_cmp(&a.score));

    // Cache the base unfiltered report (with full per-spot archetype distributions) so switching
    // archetype filters in HUD or API is instantaneous with zero extra upstream requests!
    let base_report = RegionalHuntReport {
        date_str: date_str.to_string(),
        phase,
        scope_label,
        fetch_ms: t0.elapsed().as_millis() as u64,
        target_archetype: None,
        spots,
    };
    cache::put_json(cache_dir, &cache_key, &base_report);

    let mut report = base_report;
    report.target_archetype = target_archetype;
    apply_target_archetype_ranking(&mut report.spots, target_archetype);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hunt_scoring_identifies_cloud_sea_busts_smoke_and_thunder() {
        let (s1, p1, _) =
            score_spot_conditions("coastal_ridge", 784.0, 82.0, 10.0, 45.0, 5.0, 0.0, 0.0, 14.0, 420.0);
        assert!(s1 > 70.0 && p1.contains("Cloud-Sea"), "Got {} ({})", s1, p1);

        let (s2, p2, cause) =
            score_spot_conditions("alpine_peak", 2600.0, 95.0, 92.0, 85.0, 90.0, 4.5, 3.0, 25.0, 1200.0);
        assert!(s2 < 35.0 && p2 == "Stormed Out" && cause.contains("Bust cause"));

        // Active coastal rainstorm MUST be Stormed Out, NEVER Cloud-Sea Breakout!
        let (s3, p3, _) =
            score_spot_conditions("coastal_ridge", 784.0, 92.0, 88.0, 80.0, 90.0, 4.0, 0.0, 35.0, 420.0);
        assert!(s3 < 35.0 && p3 == "Stormed Out", "Got {} ({})", s3, p3);

        // WMO thunderstorm (95) MUST bust even with moderate cloud cover!
        let (s_ts, p_ts, _) = score_spot_conditions_unified(
            "alpine_peak",
            2200.0,
            35.0,
            45.0,
            50.0,
            60.0,
            45.0,
            0.5,
            0.0,
            95,
            25.0,
            15_000.0,
            0.09,
            1500.0,
            3.0,
            HuntPhase::Sunset,
            None,
        );
        assert!(s_ts < 30.0 && p_ts == "Stormed Out", "Thunderstorm must bust, got {} ({})", s_ts, p_ts);

        // Heavy wildfire smoke (AOD=1.25) MUST heavily downgrade an otherwise clear sky!
        let (s_smoke, p_smoke, _) = score_spot_conditions_unified(
            "alpine_peak",
            2400.0,
            5.0,
            10.0,
            35.0,
            85.0,
            0.0,
            0.0,
            0.0,
            0,
            10.0,
            3500.0,
            1.25,
            1200.0,
            4.0,
            HuntPhase::Sunset,
            None,
        );
        assert!(
            s_smoke < 52.0 && p_smoke.contains("Smoke"),
            "Heavy smoke (AOD 1.25) must downgrade spot < 52, got {} ({})",
            s_smoke,
            p_smoke
        );

        // Verify smooth continuity across cloud_low = 72% -> 76% (no 24.7-pt step cliff!)
        let (sc_72, _, _) =
            score_spot_conditions("alpine_peak", 2000.0, 72.0, 30.0, 40.0, 10.0, 0.0, 0.0, 10.0, 1200.0);
        let (sc_76, _, _) =
            score_spot_conditions("alpine_peak", 2000.0, 76.0, 30.0, 40.0, 10.0, 0.0, 0.0, 10.0, 1200.0);
        assert!(
            (sc_72 - sc_76).abs() < 8.0,
            "No step cliff across cloud_low 72%->76% (got {:.1} vs {:.1})",
            sc_72,
            sc_76
        );
    }

    #[test]
    fn test_local_radius_synthesis_stays_inside_requested_radius() {
        // Middle of Kansas (far from catalog spots): RadiusMiles(50) must stay <= 50 mi!
        let local = synthesize_local_radius_spots(38.5, -98.5, 50);
        assert_eq!(local.len(), 7);
        for (spec, d_mi) in &local {
            let actual = haversine_miles(38.5, -98.5, spec.lat, spec.lon);
            assert!(
                actual <= 50.5 && *d_mi <= 50.5,
                "Dynamic local spot '{}' exceeded 50 mi radius ({:.1} mi)",
                spec.name,
                actual
            );
        }
    }

    #[test]
    fn test_archetype_filter_ranks_giant_softbox_first() {
        use crate::archetypes::LightArchetypeId;
        let mk = |id: &str, base_score: f64, dom: LightArchetypeId, softbox_pct: u8, gold_pct: u8| {
            RegionalHuntSpot {
                id: id.into(),
                name: id.into(),
                state: "WA".into(),
                lat: 47.0,
                lon: -121.0,
                elev_m: 1200.0,
                distance_miles: 25.0,
                score: base_score,
                phenomenon: "Test".into(),
                weather_icon: "☁".into(),
                temp_f: 52.0,
                cloud_pct: 90.0,
                precip_prob_pct: 10.0,
                wind_mph: 6.0,
                causal_note: String::new(),
                target_hour_local: 17,
                signature_hike_name: String::new(),
                signature_hike_rt_mi: 0.0,
                signature_gain_ft: 0,
                corridor_gate_open_pct: 20.0,
                aod_550: 0.08,
                active_alert: None,
                dominant_archetype: Some(dom),
                dominant_archetype_pct: softbox_pct.max(gold_pct),
                archetype_scores: vec![
                    (LightArchetypeId::GiantSoftbox, softbox_pct),
                    (LightArchetypeId::FilteredGold, gold_pct),
                ],
            }
        };
        let mut spots = vec![
            mk("golden_peak", 90.0, LightArchetypeId::FilteredGold, 4, 82),
            mk("mossy_forest_overcast", 28.0, LightArchetypeId::GiantSoftbox, 84, 5),
        ];
        apply_target_archetype_ranking(&mut spots, Some(LightArchetypeId::GiantSoftbox));
        assert_eq!(
            spots[0].id, "mossy_forest_overcast",
            "Hunting for GiantSoftbox must rank the overcast softbox spot #1: {spots:?}"
        );
        assert!(spots[0].score > spots[1].score + 30.0);
    }
}
