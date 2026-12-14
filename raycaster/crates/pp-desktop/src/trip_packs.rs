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

/// Complete field-ready shot plan exported as a self-contained folder (`shot_sheet.html` +
/// `viewfinder.png` + `shoot.ics` + optional `route.gpx`) for AirDrop / offline field reference.
#[derive(Debug, Clone)]
pub struct FieldShotSheetPayload {
    pub title: String,
    pub region: String,
    pub date_str: String,
    pub local_time_str: String,
    pub local_hour: f32,
    pub tripod_lat: f64,
    pub tripod_lon: f64,
    pub tripod_elev_m: f32,
    pub target_lat: f64,
    pub target_lon: f64,
    pub sensor_label: String,
    pub focal_mm: f32,
    pub eq_focal_mm: f32,
    pub aspect_label: String,
    pub aperture_f: f32,
    pub shutter_str: String,
    pub iso: u32,
    pub nd_stops: u8,
    pub hyperfocal_m: f32,
    pub near_sharp_m: f32,
    pub far_sharp_m: f32,
    pub focus_stack_shots: u8,
    pub sun_az_deg: f32,
    pub sun_el_deg: f32,
    pub archetype_label: String,
    pub light_score: u8,
    pub verdict_summary: String,
    pub script_lines: Vec<String>,
    pub has_viewfinder_png: bool,
    pub has_gpx: bool,
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Renders a crisp, dark-mode, print & AirDrop-friendly HTML Field Shot Sheet.
pub fn render_field_shot_sheet_html(p: &FieldShotSheetPayload) -> String {
    let far_str = if p.far_sharp_m.is_finite() {
        format!("{:.1} m", p.far_sharp_m)
    } else {
        "∞ (Infinity)".to_string()
    };
    let nd_str = if p.nd_stops > 0 {
        format!("ND{} ({}-stop)", 1u32 << p.nd_stops.min(10), p.nd_stops)
    } else {
        "None".to_string()
    };
    let stack_str = if p.focus_stack_shots <= 1 {
        "Single frame (sharp front-to-back)".to_string()
    } else {
        format!("{} frames recommended (focus stack)", p.focus_stack_shots)
    };
    let img_block = if p.has_viewfinder_png {
        "<div class=\"card\"><img src=\"viewfinder.png\" alt=\"3D Camera Viewfinder Preview\" style=\"width:100%;border-radius:10px;display:block;\"/></div>"
    } else {
        ""
    };
    let gpx_pill = if p.has_gpx {
        "<a class=\"btn\" href=\"route.gpx\">Trail GPX</a>"
    } else {
        ""
    };
    let mut script_html = String::new();
    for line in &p.script_lines {
        script_html.push_str(&format!("<li>{}</li>", html_escape(line)));
    }
    if script_html.is_empty() {
        script_html.push_str("<li>Live 3D terrain ridge &amp; light timing synced in PhotoPlanner.</li>");
    }

    format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>PhotoPlanner Shot Sheet — {title} ({date})</title>
<style>
  body {{ margin:0; padding:24px; background:#090f1d; color:#f1f5f9; font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text",sans-serif; }}
  .wrap {{ max-width:900px; margin:0 auto; }}
  h1 {{ margin:0 0 4px 0; font-size:24px; }}
  .sub {{ color:#94a3b8; font-size:13px; margin-bottom:16px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:12px; margin:14px 0; }}
  .card {{ background:#111b30; border:1px solid #233354; border-radius:12px; padding:14px; }}
  .k {{ color:#94a3b8; font-size:11px; text-transform:uppercase; letter-spacing:0.06em; }}
  .v {{ font-size:15px; font-weight:600; margin:2px 0 8px 0; }}
  .badge {{ display:inline-block; background:#1e293b; border:1px solid #f59e0b; color:#fde047; padding:3px 9px; border-radius:999px; font-size:12px; font-weight:600; }}
  .btn {{ display:inline-block; background:#1d4ed8; color:#fff; text-decoration:none; padding:7px 12px; border-radius:8px; font-size:12px; font-weight:600; margin-right:8px; }}
  ul {{ margin:6px 0 0 18px; padding:0; line-height:1.55; color:#cbd5e1; font-size:13px; }}
  @media print {{ body {{ background:#fff; color:#111; }} .card {{ background:#f8fafc; border-color:#cbd5e1; }} }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{title}</h1>
  <div class="sub">{region} · {date} at {time} local · <span class="badge">{arch} · {score}/100</span></div>
  <div style="margin-bottom:14px;">
    <a class="btn" href="https://maps.apple.com/?ll={tlat:.5},{tlon:.5}&q={title}">Open in Apple Maps</a>
    <a class="btn" href="shoot.ics">Add to Apple Calendar (.ics)</a>
    {gpx_pill}
  </div>
  {img_block}
  <div class="grid">
    <div class="card">
      <div class="k">Camera &amp; Lens</div>
      <div class="v">{sensor} · {focal:.0}mm (eq {eq:.0}mm) · Crop {aspect}</div>
      <div class="k">Exposure &amp; Filter</div>
      <div class="v">f/{ap:.1} · {shutter} · ISO {iso} · {nd}</div>
      <div class="k">Depth of Field &amp; Focus</div>
      <div class="v">Hyperfocal {hf:.1} m · Sharp {near:.1} m → {far}</div>
      <div class="sub" style="margin:0;">{stack}</div>
    </div>
    <div class="card">
      <div class="k">Tripod GPS &amp; Elevation</div>
      <div class="v">{tlat:.5}, {tlon:.5} ({elev:.0} m)</div>
      <div class="k">Target Aim &amp; Sun</div>
      <div class="v">Target {alat:.5}, {alon:.5} · Sun {saz:.0}° / {sel:+.1}°</div>
      <div class="k">Light Verdict</div>
      <div class="sub" style="margin:4px 0 0 0;color:#e2e8f0;">{verdict}</div>
    </div>
  </div>
  <div class="card">
    <div class="k">Per-Minute 3D Subject Light Script &amp; Field Notes</div>
    <ul>{script_html}</ul>
  </div>
</div>
</body>
</html>
"#,
        title = html_escape(&p.title),
        region = html_escape(&p.region),
        date = html_escape(&p.date_str),
        time = html_escape(&p.local_time_str),
        arch = html_escape(&p.archetype_label),
        score = p.light_score,
        tlat = p.tripod_lat,
        tlon = p.tripod_lon,
        elev = p.tripod_elev_m,
        alat = p.target_lat,
        alon = p.target_lon,
        saz = p.sun_az_deg,
        sel = p.sun_el_deg,
        sensor = html_escape(&p.sensor_label),
        focal = p.focal_mm,
        eq = p.eq_focal_mm,
        aspect = html_escape(&p.aspect_label),
        ap = p.aperture_f,
        shutter = html_escape(&p.shutter_str),
        iso = p.iso,
        nd = nd_str,
        hf = p.hyperfocal_m,
        near = p.near_sharp_m,
        far = far_str,
        stack = stack_str,
        verdict = html_escape(&p.verdict_summary),
        img_block = img_block,
        gpx_pill = gpx_pill,
        script_html = script_html,
    )
}

/// Allocates a timestamped Shot-Sheet export folder in `~/Downloads` (or cache fallback).
pub fn prepare_field_shot_sheet_dir(slug: &str, date_str: &str) -> Result<PathBuf> {
    let base = std::env::var("HOME")
        .map(|h| PathBuf::from(h).join("Downloads"))
        .ok()
        .filter(|p| p.exists())
        .unwrap_or_else(|| {
            default_trip_stops_path()
                .parent()
                .map(|p| p.to_path_buf())
                .unwrap_or_else(|| PathBuf::from("/tmp"))
        });
    let clean_slug: String = slug
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .take(28)
        .collect();
    let dir = base.join(format!(
        "photoplanner_shot_{}_{}",
        clean_slug.trim_matches('_'),
        date_str
    ));
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Writes `shot_sheet.html`, `shoot.ics`, and optional `route.gpx` into `dir` and opens the sheet on macOS.
pub fn write_field_shot_sheet_files(
    dir: &Path,
    payload: &FieldShotSheetPayload,
    gpx_xml: Option<&str>,
) -> Result<PathBuf> {
    let html_path = dir.join("shot_sheet.html");
    fs::write(&html_path, render_field_shot_sheet_html(payload))?;
    let ics = render_desktop_shoot_ics(&CalendarShootExport {
        title: payload.title.clone(),
        lat: payload.tripod_lat,
        lon: payload.tripod_lon,
        date_str: payload.date_str.clone(),
        local_hour: payload.local_hour,
        archetype_label: payload.archetype_label.clone(),
        focal_mm: payload.focal_mm.round() as u16,
        note: format!(
            "{} · f/{:.1} · {} · ISO {} · HF {:.1}m",
            payload.sensor_label, payload.aperture_f, payload.shutter_str, payload.iso, payload.hyperfocal_m
        ),
    });
    fs::write(dir.join("shoot.ics"), ics)?;
    if let Some(gpx) = gpx_xml {
        fs::write(dir.join("route.gpx"), gpx)?;
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(&html_path).spawn();
    }
    Ok(html_path)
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

    #[test]
    fn test_field_shot_sheet_export_bundle() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "pp_shot_sheet_test_{}",
            Utc::now().timestamp_nanos_opt().unwrap_or(3)
        ));
        fs::create_dir_all(&tmp_dir).unwrap();
        let payload = FieldShotSheetPayload {
            title: "Glacier Point -> Half Dome".into(),
            region: "Yosemite, CA".into(),
            date_str: "2026-12-16".into(),
            local_time_str: "17:15".into(),
            local_hour: 17.25,
            tripod_lat: 37.7304,
            tripod_lon: -119.5736,
            tripod_elev_m: 2199.0,
            target_lat: 37.7459,
            target_lon: -119.5332,
            sensor_label: "Full Frame (36×24mm)".into(),
            focal_mm: 50.0,
            eq_focal_mm: 50.0,
            aspect_label: "65:24".into(),
            aperture_f: 11.0,
            shutter_str: "1/15s".into(),
            iso: 100,
            nd_stops: 3,
            hyperfocal_m: 7.6,
            near_sharp_m: 3.8,
            far_sharp_m: f32::INFINITY,
            focus_stack_shots: 2,
            sun_az_deg: 242.0,
            sun_el_deg: 4.5,
            archetype_label: "Filtered Gold".into(),
            light_score: 88,
            verdict_summary: "Warm low-angle alpenglow on NW face.".into(),
            script_lines: vec!["17:04 PM Rake · 17:19 Ridge Cutoff".into()],
            has_viewfinder_png: true,
            has_gpx: true,
        };
        let html_path = write_field_shot_sheet_files(&tmp_dir, &payload, Some("<gpx/>")).unwrap();
        assert!(html_path.exists());
        let html = fs::read_to_string(&html_path).unwrap();
        assert!(html.contains("Full Frame"));
        assert!(html.contains("65:24"));
        assert!(html.contains("2 frames recommended"));
        assert!(tmp_dir.join("shoot.ics").exists());
        assert!(tmp_dir.join("route.gpx").exists());
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
