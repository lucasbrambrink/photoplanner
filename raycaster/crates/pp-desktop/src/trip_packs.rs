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

/// One stop in the user's persistent Multi-Spot Trip Planner itinerary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TripStop {
    pub id: String,
    pub name: String,
    pub region: String,
    pub lat: f64,
    pub lon: f64,
    pub elev_m: f64,
}

impl TripStop {
    pub fn new(name: String, region: String, lat: f64, lon: f64, elev_m: f64) -> Self {
        let ts = Utc::now().timestamp_millis();
        let slug: String = name
            .to_lowercase()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .take(24)
            .collect();
        Self {
            id: format!("stop_{}_{}", slug.trim_matches('_'), ts),
            name,
            region,
            lat,
            lon,
            elev_m,
        }
    }
}

pub fn default_trip_stops_path() -> PathBuf {
    if let Ok(custom) = std::env::var("PHOTOPLANNER_CACHE_DIR") {
        return PathBuf::from(custom).join("trip_stops.json");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".cache/photoplanner/trip_stops.json");
    }
    PathBuf::from("/tmp/photoplanner_trip_stops.json")
}

pub fn load_trip_stops_from(path: &Path) -> Vec<TripStop> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    serde_json::from_str::<Vec<TripStop>>(&raw).unwrap_or_default()
}

pub fn save_trip_stops_to(path: &Path, stops: &[TripStop]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, serde_json::to_string_pretty(stops)?)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

pub fn load_trip_stops() -> Vec<TripStop> {
    load_trip_stops_from(&default_trip_stops_path())
}

pub fn save_trip_stops(stops: &[TripStop]) -> Result<()> {
    save_trip_stops_to(&default_trip_stops_path(), stops)
}

#[derive(Debug, Clone)]
pub struct TripWindowRow {
    pub stop_name: String,
    pub lat: f64,
    pub lon: f64,
    pub date_str: String,
    pub day_label: String,
    pub phase: pp_weather::LightPhase,
    pub peak_hour_local: f32,
    pub light_score: u8,
    pub dominant_archetype: Option<pp_weather::LightArchetypeId>,
    pub dominant_archetype_pct: u8,
    pub phenomenon: String,
    pub is_alert: bool,
    pub high_priority: bool,
}

#[derive(Debug, Clone)]
pub struct TripMatrixSnapshot {
    pub ranked_windows: Vec<TripWindowRow>,
    pub alert_count: usize,
    pub stops_scanned: usize,
    pub dates: Vec<(String, String)>,
    /// Per-stop cells keyed by `(stop_name, date_str, is_sunset)` -> `(score, archetype)`
    pub stop_names: Vec<String>,
    pub cell_scores: std::collections::HashMap<(String, String, bool), (u8, Option<pp_weather::LightArchetypeId>, f32, f64, f64)>,
}

/// Builds a ranked 7-day × multi-stop trip matrix & proactive alert list from raw per-stop `DayLightWindow`s.
pub fn build_desktop_trip_matrix(
    raw: &[(TripStop, Vec<pp_weather::DayLightWindow>)],
    target_archetype: Option<pp_weather::LightArchetypeId>,
    alert_threshold: u8,
) -> TripMatrixSnapshot {
    let mut rows: Vec<TripWindowRow> = Vec::new();
    let mut dates_seen: Vec<(String, String)> = Vec::new();
    let mut stop_names: Vec<String> = Vec::new();
    let mut cell_scores = std::collections::HashMap::new();

    for (stop, windows) in raw {
        if !stop_names.contains(&stop.name) {
            stop_names.push(stop.name.clone());
        }
        for w in windows {
            if !dates_seen.iter().any(|(d, _)| d == &w.date_str) {
                dates_seen.push((w.date_str.clone(), w.day_label.clone()));
            }
            let is_ss = w.phase == pp_weather::LightPhase::Sunset;
            let peak_h = if w.peak_hour_local > 0.1 {
                w.peak_hour_local
            } else if is_ss {
                18.0
            } else {
                6.5
            };
            cell_scores.insert(
                (stop.name.clone(), w.date_str.clone(), is_ss),
                (w.light_score, w.dominant_archetype, peak_h, stop.lat, stop.lon),
            );
            let arch_hit = target_archetype
                .is_some_and(|t| w.dominant_archetype == Some(t) && w.dominant_archetype_pct >= 50);
            let is_alert = w.light_score >= alert_threshold || arch_hit;
            let high_priority = w.light_score >= 82 || (arch_hit && w.light_score >= 70);
            rows.push(TripWindowRow {
                stop_name: stop.name.clone(),
                lat: stop.lat,
                lon: stop.lon,
                date_str: w.date_str.clone(),
                day_label: w.day_label.clone(),
                phase: w.phase,
                peak_hour_local: peak_h,
                light_score: w.light_score,
                dominant_archetype: w.dominant_archetype,
                dominant_archetype_pct: w.dominant_archetype_pct,
                phenomenon: w.phenomenon.clone(),
                is_alert,
                high_priority,
            });
        }
    }

    dates_seen.sort_by(|a, b| a.0.cmp(&b.0));
    rows.sort_by(|a, b| {
        let key = |r: &TripWindowRow| -> i32 {
            let bonus = match target_archetype {
                Some(t) if r.dominant_archetype == Some(t) => {
                    24 + (r.dominant_archetype_pct as i32 / 5)
                }
                _ => 0,
            };
            r.light_score as i32 + bonus
        };
        key(b).cmp(&key(a))
    });
    let alert_count = rows.iter().filter(|r| r.is_alert).count();
    TripMatrixSnapshot {
        ranked_windows: rows,
        alert_count,
        stops_scanned: raw.len(),
        dates: dates_seen,
        stop_names,
        cell_scores,
    }
}

/// Payload for 1-click RFC 5545 Apple/Google Calendar `.ics` shoot invite export.
#[derive(Debug, Clone)]
pub struct CalendarShootExport {
    pub title: String,
    pub lat: f64,
    pub lon: f64,
    pub date_str: String,
    pub local_hour: f32,
    pub archetype_label: String,
    pub focal_mm: u16,
    pub note: String,
}

/// Renders a standards-compliant RFC 5545 `.ics` iCalendar event with `GEO`, Maps link, and 45-min `VALARM`.
pub fn render_desktop_shoot_ics(ev: &CalendarShootExport) -> String {
    use chrono::{NaiveDate, TimeZone};
    let naive = NaiveDate::parse_from_str(&ev.date_str, "%Y-%m-%d")
        .unwrap_or_else(|_| Utc::now().date_naive());
    let approx_off_s = ((ev.lon / 15.0).round() as i64) * 3600;
    let peak_min = (ev.local_hour.rem_euclid(24.0) * 60.0).round() as i64;
    let base_utc = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap());
    let start_utc = base_utc + chrono::Duration::seconds((peak_min - 15) * 60 - approx_off_s);
    let end_utc = base_utc + chrono::Duration::seconds((peak_min + 30) * 60 - approx_off_s);
    let stamp = Utc::now().format("%Y%m%dT%H%M%SZ").to_string();
    let safe_title = ev.title.replace(['\r', '\n'], " ");
    let safe_note = ev.note.replace(['\r', '\n'], " ");
    let uid = format!(
        "pp-desktop-{}-{:.4}-{:.4}@photoplanner.app",
        ev.date_str, ev.lat, ev.lon
    );
    let mut desc = format!(
        "Light Mode: {}\\nLens: {}mm\\nGPS: {:.5}, {:.5}\\nApple/Google Maps: https://maps.google.com/?q={:.5},{:.5}",
        ev.archetype_label, ev.focal_mm, ev.lat, ev.lon, ev.lat, ev.lon
    );
    if !safe_note.is_empty() {
        desc.push_str(&format!("\\nPlan: {}", safe_note));
    }
    format!(
        "BEGIN:VCALENDAR\r\n\
         VERSION:2.0\r\n\
         PRODID:-//PhotoPlanner Desktop//3D Light Engine//EN\r\n\
         CALSCALE:GREGORIAN\r\n\
         BEGIN:VEVENT\r\n\
         UID:{uid}\r\n\
         DTSTAMP:{stamp}\r\n\
         DTSTART:{}\r\n\
         DTEND:{}\r\n\
         SUMMARY:Photo Shoot: {safe_title} ({})\r\n\
         LOCATION:{safe_title} ({:.5}, {:.5})\r\n\
         GEO:{:.5};{:.5}\r\n\
         DESCRIPTION:{desc}\r\n\
         BEGIN:VALARM\r\n\
         TRIGGER:-PT45M\r\n\
         ACTION:DISPLAY\r\n\
         DESCRIPTION:Time to head out for {safe_title} ({})!\r\n\
         END:VALARM\r\n\
         END:VEVENT\r\n\
         END:VCALENDAR\r\n",
        start_utc.format("%Y%m%dT%H%M%SZ"),
        end_utc.format("%Y%m%dT%H%M%SZ"),
        ev.archetype_label,
        ev.lat,
        ev.lon,
        ev.lat,
        ev.lon,
        ev.archetype_label,
    )
}

/// Writes an RFC 5545 `.ics` file to `~/Downloads` (or cache dir fallback) and opens it in Apple Calendar on macOS.
pub fn export_shoot_ics_to_downloads(ev: &CalendarShootExport) -> Result<PathBuf> {
    let dir = std::env::var("HOME")
        .map(|h| PathBuf::from(h).join("Downloads"))
        .ok()
        .filter(|p| p.exists())
        .unwrap_or_else(|| {
            default_trip_stops_path()
                .parent()
                .map(|p| p.to_path_buf())
                .unwrap_or_else(|| PathBuf::from("/tmp"))
        });
    fs::create_dir_all(&dir)?;
    let slug: String = ev
        .title
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .take(30)
        .collect();
    let filename = format!("photoplanner_{}_{}.ics", slug.trim_matches('_'), ev.date_str);
    let path = dir.join(filename);
    fs::write(&path, render_desktop_shoot_ics(ev))?;
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(&path).spawn();
    }
    Ok(path)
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

    #[test]
    fn test_trip_stops_matrix_and_ics_export_roundtrip() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "pp_trip_matrix_test_{}",
            Utc::now().timestamp_nanos_opt().unwrap_or(2)
        ));
        let stops_path = tmp_dir.join("trip_stops.json");
        let s1 = TripStop::new("Half Dome".into(), "Yosemite".into(), 37.7459, -119.5332, 2694.0);
        let s2 = TripStop::new("Muir Woods".into(), "Marin".into(), 37.8970, -122.5811, 180.0);
        save_trip_stops_to(&stops_path, &[s1.clone(), s2.clone()]).unwrap();
        let reloaded = load_trip_stops_from(&stops_path);
        assert_eq!(reloaded.len(), 2);

        let mk_w = |d: &str, phase: pp_weather::LightPhase, sc: u8, arch: pp_weather::LightArchetypeId, pct: u8| {
            pp_weather::DayLightWindow {
                date_str: d.into(),
                day_label: "Thu".into(),
                phase,
                peak_hour_local: if phase == pp_weather::LightPhase::Sunrise { 6.5 } else { 17.5 },
                window_start_h: 17.0,
                window_end_h: 18.0,
                light_score: sc,
                horizon_gate_open_pct: 78.0,
                local_low_pct: 15.0,
                local_mid_pct: 25.0,
                local_high_pct: 40.0,
                precip_prob_pct: 10.0,
                precip_mm_hr: 0.0,
                snowfall_cm_hr: 0.0,
                temp_f: 52.0,
                wind_mph: 7.0,
                phenomenon: arch.label().into(),
                causal_reason: "Test".into(),
                is_bust: false,
                dominant_archetype: Some(arch),
                dominant_archetype_pct: pct,
                terrain_horizon_el_deg: None,
            }
        };
        let raw = vec![
            (
                s1,
                vec![mk_w(
                    "2026-12-16",
                    pp_weather::LightPhase::Sunset,
                    86,
                    pp_weather::LightArchetypeId::ClearingStorm,
                    74,
                )],
            ),
            (
                s2,
                vec![mk_w(
                    "2026-12-16",
                    pp_weather::LightPhase::Sunrise,
                    74,
                    pp_weather::LightArchetypeId::GiantSoftbox,
                    88,
                )],
            ),
        ];
        let snap = build_desktop_trip_matrix(&raw, Some(pp_weather::LightArchetypeId::GiantSoftbox), 80);
        assert_eq!(snap.stops_scanned, 2);
        assert_eq!(snap.ranked_windows[0].stop_name, "Muir Woods");
        assert_eq!(snap.alert_count, 2);

        let ics = render_desktop_shoot_ics(&CalendarShootExport {
            title: "Glacier Point -> Half Dome".into(),
            lat: 37.7304,
            lon: -119.5736,
            date_str: "2026-12-16".into(),
            local_hour: 17.35,
            archetype_label: "Clearing Storm".into(),
            focal_mm: 70,
            note: "On tripod 15m before PM Rake".into(),
        });
        assert!(ics.starts_with("BEGIN:VCALENDAR\r\n"));
        assert!(ics.contains("GEO:37.73040;-119.57360\r\n"));
        assert!(ics.contains("TRIGGER:-PT45M\r\n"));
        assert!(ics.contains("Clearing Storm"));
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
