//! Saved Photo Shots (`O -> T` Compositions) & Self-Contained Offline Trip Packs
//! (bundling DEM/Imagery tile pyramid manifests + discovered trails + latest 3-day weather snapshot + saved shots).

use crate::trails::PhotoTrail;
use anyhow::Result;
use chrono::Utc;
use pp_render::{offline_packs_dir, CompositionCone};
use pp_weather::WeatherReport;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedShot {
    pub id: String,
    pub name: String,
    pub location_name: String,
    pub date_str: String,
    pub local_hour: f32,
    pub origin_lat: f64,
    pub origin_lon: f64,
    pub origin_elev_m: f32,
    pub target_lat: f64,
    pub target_lon: f64,
    pub target_elev_m: f32,
    pub focal_mm: f32,
    pub show_nested: bool,
    pub nested_focals_mm: [f32; 3],
    pub primary_idx: u8,
    pub created_utc: String,
}

impl SavedShot {
    pub fn from_cone(
        name: String,
        location_name: String,
        date_str: String,
        local_hour: f32,
        cone: &CompositionCone,
    ) -> Self {
        let ts = Utc::now().timestamp_millis();
        let slug: String = name
            .to_lowercase()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .take(28)
            .collect();
        Self {
            id: format!("shot_{}_{}", slug.trim_matches('_'), ts),
            name,
            location_name,
            date_str,
            local_hour,
            origin_lat: cone.origin_lat,
            origin_lon: cone.origin_lon,
            origin_elev_m: cone.origin_elev_m,
            target_lat: cone.target_lat,
            target_lon: cone.target_lon,
            target_elev_m: cone.target_elev_m,
            focal_mm: cone.focal_mm,
            show_nested: cone.show_nested,
            nested_focals_mm: cone.nested_focals_mm,
            primary_idx: cone.primary_idx,
            created_utc: Utc::now().to_rfc3339(),
        }
    }
}

/// Complete offline backcountry bundle stored alongside `<pack_id>.json` in `~/.cache/photoplanner/tiles/packs/`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OfflineTripBundle {
    pub pack_id: String,
    pub location_name: String,
    pub region: String,
    pub lat: f64,
    pub lon: f64,
    pub created_utc: String,
    pub trails: Vec<PhotoTrail>,
    pub weather_snapshot: Option<WeatherReport>,
    pub saved_shots: Vec<SavedShot>,
}

pub fn default_saved_shots_path() -> PathBuf {
    if let Ok(custom) = std::env::var("PHOTOPLANNER_CACHE_DIR") {
        return PathBuf::from(custom).join("saved_shots.json");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".cache/photoplanner/saved_shots.json");
    }
    PathBuf::from("/tmp/photoplanner_saved_shots.json")
}

pub fn load_saved_shots_from(path: &Path) -> Vec<SavedShot> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    serde_json::from_str::<Vec<SavedShot>>(&raw).unwrap_or_default()
}

pub fn save_saved_shots_to(path: &Path, shots: &[SavedShot]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, serde_json::to_string_pretty(shots)?)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

pub fn load_saved_shots() -> Vec<SavedShot> {
    load_saved_shots_from(&default_saved_shots_path())
}

pub fn save_saved_shots(shots: &[SavedShot]) -> Result<()> {
    save_saved_shots_to(&default_saved_shots_path(), shots)
}

fn trip_bundle_path(tiles_cache_dir: &Path, pack_id: &str) -> PathBuf {
    offline_packs_dir(tiles_cache_dir).join(format!("{}.bundle.json", pack_id))
}

pub fn write_trip_bundle(tiles_cache_dir: &Path, bundle: &OfflineTripBundle) -> Result<u64> {
    let pdir = offline_packs_dir(tiles_cache_dir);
    fs::create_dir_all(&pdir)?;
    let path = trip_bundle_path(tiles_cache_dir, &bundle.pack_id);
    let tmp = path.with_extension("bundle.json.tmp");
    let json = serde_json::to_string(bundle)?;
    let bytes = json.len() as u64;
    fs::write(&tmp, json)?;
    fs::rename(&tmp, &path)?;
    Ok(bytes)
}

pub fn load_trip_bundle(tiles_cache_dir: &Path, pack_id: &str) -> Option<OfflineTripBundle> {
    let path = trip_bundle_path(tiles_cache_dir, pack_id);
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str::<OfflineTripBundle>(&raw).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use pp_trails::{CrowdTier, LightCategory};

    #[test]
    fn test_saved_shots_and_offline_trip_bundle_roundtrip() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "pp_trip_packs_test_{}",
            Utc::now().timestamp_nanos_opt().unwrap_or(1)
        ));
        let shots_path = tmp_dir.join("saved_shots.json");
        let shot = SavedShot {
            id: "shot_ggb_1".into(),
            name: "Hawk Hill -> Golden Gate".into(),
            location_name: "San Francisco".into(),
            date_str: "2026-12-03".into(),
            local_hour: 7.25,
            origin_lat: 37.8266,
            origin_lon: -122.4995,
            origin_elev_m: 281.0,
            target_lat: 37.8199,
            target_lon: -122.4783,
            target_elev_m: 108.0,
            focal_mm: 35.0,
            show_nested: true,
            nested_focals_mm: [20.0, 35.0, 70.0],
            primary_idx: 1,
            created_utc: "2026-12-02T18:00:00Z".into(),
        };
        save_saved_shots_to(&shots_path, std::slice::from_ref(&shot)).unwrap();
        let reloaded = load_saved_shots_from(&shots_path);
        assert_eq!(reloaded.len(), 1);
        assert_eq!(reloaded[0].name, "Hawk Hill -> Golden Gate");
        assert!((reloaded[0].focal_mm - 35.0).abs() < 1e-4);

        let trail = PhotoTrail {
            name: "SCA Trail".into(),
            distance_mi: 4.1,
            gain_ft: 820,
            best_light: "Sunset".into(),
            vantage_lat: 37.828,
            vantage_lon: -122.495,
            light_category: LightCategory::Alpenglow,
            crowd_tier: CrowdTier::LowCrowd,
            hike_minutes: 95,
            headlamp_needed: true,
            source_tag: "OSM".into(),
            nudges: vec!["Clear bay vista".into()],
            coords: vec![[-122.50, 37.83], [-122.495, 37.828]],
            vertex_visibility: vec![0.9, 0.95],
            max_visibility: 0.95,
            vertex_canopy: vec![],
            best_canopy_status: pp_render::CanopyStatus::Unknown,
        };
        let bundle = OfflineTripBundle {
            pack_id: "sf_pack_1".into(),
            location_name: "San Francisco".into(),
            region: "Marin Headlands".into(),
            lat: 37.8199,
            lon: -122.4783,
            created_utc: "2026-12-02T18:00:00Z".into(),
            trails: vec![trail],
            weather_snapshot: None,
            saved_shots: vec![shot],
        };
        let bytes = write_trip_bundle(&tmp_dir, &bundle).unwrap();
        assert!(bytes > 100);

        let loaded_bundle = load_trip_bundle(&tmp_dir, "sf_pack_1").expect("bundle should reload");
        assert_eq!(loaded_bundle.trails.len(), 1);
        assert_eq!(loaded_bundle.trails[0].name, "SCA Trail");
        assert_eq!(loaded_bundle.saved_shots.len(), 1);
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
