//! Pure-Rust GPX/KML/Maps-URL/Deep-Link Importer and macOS Notification Center Trip Watch Alerts.
//!
//! Zero external XML/URL dependencies: handles AllTrails/Gaia/Garmin `.gpx`, Google Earth `.kml`,
//! Google Maps / Apple Maps URLs, `photoplanner://lat,lon?name=...` deep links, and raw `"lat, lon"` pairs.

use crate::trip_packs::{default_trip_stops_path, TripMatrixSnapshot, TripStop};
use chrono::{Local, NaiveDate};
use pp_trails::{CrowdTier, LightCategory};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

/// Parsed waypoints (`TripStop`s) and polyline tracks (`[lon, lat]`) from a `.gpx` or `.kml` file.
#[derive(Debug, Clone, Default)]
pub struct ImportedGeoData {
    pub stops: Vec<TripStop>,
    pub tracks: Vec<(String, Vec<[f64; 2]>)>,
}

fn extract_xml_attr(tag: &str, attr: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let needle = format!("{attr}={quote}");
        if let Some(pos) = tag.find(&needle) {
            let rest = &tag[pos + needle.len()..];
            if let Some(end) = rest.find(quote) {
                return Some(rest[..end].to_string());
            }
        }
    }
    None
}

fn extract_tag_text(block: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let start = block.find(&open)?;
    let after_open = &block[start + open.len()..];
    let gt = after_open.find('>')?;
    let body = &after_open[gt + 1..];
    let end = body.find(&close)?;
    let raw = body[..end].trim();
    let cleaned = raw
        .strip_prefix("<![CDATA[")
        .and_then(|s| s.strip_suffix("]]>"))
        .unwrap_or(raw)
        .trim();
    if cleaned.is_empty() {
        None
    } else {
        Some(
            cleaned
                .replace("&amp;", "&")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&quot;", "\""),
        )
    }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Ok(s_hex), true) = (
                std::str::from_utf8(&bytes[i + 1..i + 3]),
                bytes[i + 1].is_ascii_hexdigit() && bytes[i + 2].is_ascii_hexdigit(),
            ) {
                if let Ok(val) = u8::from_str_radix(s_hex, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
            out.push(bytes[i]);
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).to_string()
}

/// Parses a GPX 1.0/1.1 document extracting `<wpt>` waypoints and `<trk>` tracks.
pub fn parse_gpx_xml(xml: &str) -> ImportedGeoData {
    let mut out = ImportedGeoData::default();

    // 1. Extract <wpt lat="..." lon="...">...</wpt>
    let mut cursor = xml;
    let mut wpt_idx = 0usize;
    while let Some(pos) = cursor.find("<wpt") {
        let rest = &cursor[pos..];
        let Some(gt) = rest.find('>') else { break };
        let open_tag = &rest[..=gt];
        let end_rel = if open_tag.ends_with("/>") {
            gt + 1
        } else if let Some(cl) = rest.find("</wpt>") {
            cl + 6
        } else {
            gt + 1
        };
        let block = &rest[..end_rel];
        if let (Some(la_s), Some(lo_s)) = (
            extract_xml_attr(open_tag, "lat"),
            extract_xml_attr(open_tag, "lon"),
        ) {
            if let (Ok(lat), Ok(lon)) = (la_s.trim().parse::<f64>(), lo_s.trim().parse::<f64>()) {
                if (-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon) {
                    wpt_idx += 1;
                    let name = extract_tag_text(block, "name")
                        .unwrap_or_else(|| format!("GPX Pin #{wpt_idx}"));
                    let ele = extract_tag_text(block, "ele")
                        .and_then(|e| e.parse::<f64>().ok())
                        .unwrap_or(1000.0);
                    out.stops.push(TripStop::new(
                        name,
                        "GPX Import".to_string(),
                        lat,
                        lon,
                        ele,
                    ));
                }
            }
        }
        cursor = &rest[end_rel..];
    }

    // 2. Extract <trk> blocks with <trkpt lat="..." lon="...">
    let mut t_cursor = xml;
    let mut trk_idx = 0usize;
    while let Some(pos) = t_cursor.find("<trk") {
        let rest = &t_cursor[pos..];
        // Avoid matching <trkpt or <trkseg as <trk>
        let next_ch = rest.as_bytes().get(4).copied().unwrap_or(b' ');
        if next_ch != b'>' && next_ch != b' ' && next_ch != b'\n' && next_ch != b'\r' {
            t_cursor = &rest[4..];
            continue;
        }
        let end_rel = rest.find("</trk>").map(|i| i + 6).unwrap_or(rest.len());
        let block = &rest[..end_rel];
        trk_idx += 1;
        let name =
            extract_tag_text(block, "name").unwrap_or_else(|| format!("Imported Track #{trk_idx}"));
        let mut pts: Vec<[f64; 2]> = Vec::new();
        let mut p_cur = block;
        while let Some(pp) = p_cur.find("<trkpt") {
            let pr = &p_cur[pp..];
            let Some(pgt) = pr.find('>') else { break };
            let ptag = &pr[..=pgt];
            if let (Some(la_s), Some(lo_s)) = (
                extract_xml_attr(ptag, "lat"),
                extract_xml_attr(ptag, "lon"),
            ) {
                if let (Ok(lat), Ok(lon)) = (la_s.trim().parse::<f64>(), lo_s.trim().parse::<f64>())
                {
                    if (-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon) {
                        pts.push([lon, lat]);
                    }
                }
            }
            p_cur = &pr[pgt + 1..];
        }
        if pts.len() >= 2 {
            // Also seed a TripStop from the midpoint if GPX had no explicit waypoints
            if out.stops.is_empty() {
                let mid = pts[pts.len() / 2];
                out.stops.push(TripStop::new(
                    name.clone(),
                    "GPX Track".to_string(),
                    mid[1],
                    mid[0],
                    1000.0,
                ));
            }
            out.tracks.push((name, pts));
        }
        t_cursor = &rest[end_rel..];
    }

    out
}

/// Parses a KML 2.2 document extracting `<Placemark>` pins and `<LineString>` tracks.
pub fn parse_kml_xml(xml: &str) -> ImportedGeoData {
    let mut out = ImportedGeoData::default();
    let mut cursor = xml;
    let mut idx = 0usize;
    while let Some(pos) = cursor.find("<Placemark") {
        let rest = &cursor[pos..];
        let end_rel = rest
            .find("</Placemark>")
            .map(|i| i + 12)
            .unwrap_or(rest.len());
        let block = &rest[..end_rel];
        idx += 1;
        let name = extract_tag_text(block, "name").unwrap_or_else(|| format!("KML Pin #{idx}"));
        if let Some(coords_txt) = extract_tag_text(block, "coordinates") {
            let mut pts: Vec<[f64; 2]> = Vec::new();
            let mut first_ele = 1000.0_f64;
            for tok in coords_txt.split_whitespace() {
                let parts: Vec<&str> = tok.split(',').collect();
                if parts.len() >= 2 {
                    if let (Ok(lon), Ok(lat)) =
                        (parts[0].trim().parse::<f64>(), parts[1].trim().parse::<f64>())
                    {
                        if (-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon) {
                            if pts.is_empty() {
                                if let Some(ele_s) = parts.get(2) {
                                    if let Ok(e) = ele_s.trim().parse::<f64>() {
                                        first_ele = e;
                                    }
                                }
                            }
                            pts.push([lon, lat]);
                        }
                    }
                }
            }
            if pts.len() == 1 {
                out.stops.push(TripStop::new(
                    name,
                    "KML Import".to_string(),
                    pts[0][1],
                    pts[0][0],
                    first_ele,
                ));
            } else if pts.len() >= 2 {
                let mid = pts[pts.len() / 2];
                out.stops.push(TripStop::new(
                    name.clone(),
                    "KML Track".to_string(),
                    mid[1],
                    mid[0],
                    first_ele,
                ));
                out.tracks.push((name, pts));
            }
        }
        cursor = &rest[end_rel..];
    }
    out
}

/// Converts a parsed polyline track into a renderable `PhotoTrail` for immediate 3D display.
pub fn imported_track_to_photo_trail(name: String, coords: Vec<[f64; 2]>) -> crate::trails::PhotoTrail {
    let mut dist_m = 0.0_f64;
    for w in coords.windows(2) {
        let dlat = (w[1][1] - w[0][1]) * 111_320.0;
        let dlon = (w[1][0] - w[0][0]) * 111_320.0 * w[0][1].to_radians().cos().abs().max(0.1);
        dist_m += dlat.hypot(dlon);
    }
    let mid = coords[coords.len() / 2];
    let dist_mi = (dist_m / 1609.34).max(0.1);
    crate::trails::PhotoTrail {
        name,
        distance_mi: dist_mi as f32,
        gain_ft: 400,
        best_light: "Imported GPX/KML".to_string(),
        vantage_lat: mid[1],
        vantage_lon: mid[0],
        light_category: LightCategory::Alpenglow,
        crowd_tier: CrowdTier::LowCrowd,
        hike_minutes: ((dist_mi / 2.2) * 60.0).round() as u32,
        headlamp_needed: false,
        source_tag: "GPX/KML".to_string(),
        nudges: vec!["Imported custom GPS route".to_string()],
        coords,
        vertex_visibility: Vec::new(),
        max_visibility: 1.0,
        vertex_canopy: Vec::new(),
        best_canopy_status: pp_render::CanopyStatus::Unknown,
    }
}

fn parse_lat_lon_pair(s: &str) -> Option<(f64, f64)> {
    let cleaned = s.trim();
    let mut parts = cleaned.split(',');
    let a = parts.next()?.trim().parse::<f64>().ok()?;
    let b_raw = parts.next()?.trim();
    let b_tok: String = b_raw
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-' || *c == '+')
        .collect();
    let b = b_tok.parse::<f64>().ok()?;
    if (-90.0..=90.0).contains(&a) && (-180.0..=180.0).contains(&b) {
        Some((a, b))
    } else {
        None
    }
}

fn extract_query_param(url: &str, key: &str) -> Option<String> {
    let q_idx = url.find('?')?;
    let query = &url[q_idx + 1..];
    for pair in query.split('&') {
        let mut it = pair.splitn(2, '=');
        if it.next()? == key {
            let val = it.next().unwrap_or("");
            let dec = percent_decode(val).trim().to_string();
            if !dec.is_empty() {
                return Some(dec);
            }
        }
    }
    None
}

/// Parses `photoplanner://` deep links, Google Maps URLs, Apple Maps URLs, or `"lat, lon"` strings.
pub fn parse_geo_url_or_coords(input: &str) -> Option<(f64, f64, Option<String>)> {
    let s = input.trim();
    if s.is_empty() {
        return None;
    }

    // 1. photoplanner://37.7459,-119.5332?name=Half+Dome OR photoplanner://open?lat=...&lon=...
    if let Some(rest) = s
        .strip_prefix("photoplanner://")
        .or_else(|| s.strip_prefix("PHOTOPLANNER://"))
    {
        let name = extract_query_param(s, "name").or_else(|| extract_query_param(s, "q"));
        if let (Some(la_s), Some(lo_s)) = (extract_query_param(s, "lat"), extract_query_param(s, "lon")) {
            if let (Ok(la), Ok(lo)) = (la_s.parse::<f64>(), lo_s.parse::<f64>()) {
                if (-90.0..=90.0).contains(&la) && (-180.0..=180.0).contains(&lo) {
                    return Some((la, lo, name));
                }
            }
        }
        let host_part = rest.split('?').next().unwrap_or(rest).trim_matches('/');
        if let Some((la, lo)) = parse_lat_lon_pair(host_part) {
            return Some((la, lo, name));
        }
    }

    // 2. Apple Maps (?ll=lat,lon&q=Name or ?coordinate=lat,lon)
    if let Some(ll) = extract_query_param(s, "ll").or_else(|| extract_query_param(s, "coordinate")) {
        if let Some((la, lo)) = parse_lat_lon_pair(&ll) {
            let name = extract_query_param(s, "q")
                .or_else(|| extract_query_param(s, "name"))
                .filter(|q| parse_lat_lon_pair(q).is_none());
            return Some((la, lo, name));
        }
    }

    // 3. Google Maps !3d<lat>!4d<lon> (exact pin coords) or /@<lat>,<lon>,<zoom>z
    if let (Some(i3), Some(i4)) = (s.find("!3d"), s.find("!4d")) {
        let la_s: String = s[i3 + 3..]
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-' || *c == '+')
            .collect();
        let lo_s: String = s[i4 + 3..]
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-' || *c == '+')
            .collect();
        if let (Ok(la), Ok(lo)) = (la_s.parse::<f64>(), lo_s.parse::<f64>()) {
            if (-90.0..=90.0).contains(&la) && (-180.0..=180.0).contains(&lo) {
                let name = s.find("/place/").and_then(|pi| {
                    let after = &s[pi + 7..];
                    let seg = after.split('/').next()?;
                    let dec = percent_decode(seg).trim().to_string();
                    (!dec.is_empty()).then_some(dec)
                });
                return Some((la, lo, name));
            }
        }
    }
    if let Some(at_pos) = s.find("/@") {
        let after = &s[at_pos + 2..];
        if let Some((la, lo)) = parse_lat_lon_pair(after) {
            let name = s.find("/place/").and_then(|pi| {
                let after_p = &s[pi + 7..];
                let seg = after_p.split('/').next()?;
                let dec = percent_decode(seg).trim().to_string();
                (!dec.is_empty()).then_some(dec)
            });
            return Some((la, lo, name));
        }
    }
    if let Some(q) = extract_query_param(s, "q") {
        if let Some((la, lo)) = parse_lat_lon_pair(&q) {
            return Some((la, lo, None));
        }
    }

    // 4. Plain "Name: lat, lon" or "lat, lon"
    if let Some(colon) = s.find(':') {
        let label = s[..colon].trim();
        let right = s[colon + 1..].trim();
        if !label.starts_with("http") {
            if let Some((la, lo)) = parse_lat_lon_pair(right) {
                return Some((la, lo, (!label.is_empty()).then(|| label.to_string())));
            }
        }
    }
    parse_lat_lon_pair(s).map(|(la, lo)| (la, lo, None))
}

/// Imports a `.gpx` or `.kml` file from disk.
pub fn import_geo_file(path: &Path) -> anyhow::Result<ImportedGeoData> {
    let text = fs::read_to_string(path)?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    if ext == "kml" || text.contains("<kml") || text.contains("<Placemark") {
        Ok(parse_kml_xml(&text))
    } else {
        Ok(parse_gpx_xml(&text))
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct NotifiedAlertLog {
    keys: Vec<String>,
}

fn notified_alerts_path() -> PathBuf {
    default_trip_stops_path()
        .parent()
        .map(|p| p.join("notified_alerts.json"))
        .unwrap_or_else(|| PathBuf::from("notified_alerts.json"))
}

fn load_notified_keys(path: &Path) -> HashSet<String> {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<NotifiedAlertLog>(&s).ok())
        .map(|l| l.keys.into_iter().collect())
        .unwrap_or_default()
}

fn save_notified_keys(path: &Path, keys: &HashSet<String>) {
    if let Some(p) = path.parent() {
        let _ = fs::create_dir_all(p);
    }
    let mut vec: Vec<String> = keys.iter().cloned().collect();
    vec.sort();
    if vec.len() > 200 {
        vec = vec.split_off(vec.len() - 200);
    }
    if let Ok(json) = serde_json::to_string_pretty(&NotifiedAlertLog { keys: vec }) {
        let _ = fs::write(path, json);
    }
}

/// Fires a native macOS Notification Center banner (safe no-op on non-macOS hosts).
pub fn fire_macos_notification(title: &str, subtitle: &str, body: &str) {
    #[cfg(target_os = "macos")]
    {
        let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
        let script = format!(
            "display notification \"{}\" with title \"{}\" subtitle \"{}\" sound name \"Glass\"",
            esc(body),
            esc(title),
            esc(subtitle),
        );
        let _ = std::process::Command::new("osascript")
            .arg("-e")
            .arg(script)
            .spawn();
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (title, subtitle, body);
    }
}

/// Checks a fresh `TripMatrixSnapshot` for newly triggered alert windows within `max_days_ahead`
/// (typically 2 days / 48h), deduplicates against `log_path`, and dispatches macOS notifications.
pub fn dispatch_trip_watch_alerts_with_log(
    snapshot: &TripMatrixSnapshot,
    today_str: &str,
    max_days_ahead: i64,
    log_path: &Path,
    fire_os: bool,
) -> Vec<String> {
    let today = NaiveDate::parse_from_str(today_str, "%Y-%m-%d")
        .unwrap_or_else(|_| Local::now().date_naive());
    let mut seen = load_notified_keys(log_path);
    let mut newly_fired = Vec::new();

    for row in &snapshot.ranked_windows {
        if !row.is_alert {
            continue;
        }
        let Ok(d) = NaiveDate::parse_from_str(&row.date_str, "%Y-%m-%d") else {
            continue;
        };
        let delta = (d - today).num_days();
        if delta < 0 || delta > max_days_ahead {
            continue;
        }
        let phase_tag = if row.phase == pp_weather::LightPhase::Sunrise {
            "SR"
        } else {
            "SS"
        };
        let key = format!("{}|{}|{}", row.stop_name, row.date_str, phase_tag);
        if seen.contains(&key) {
            continue;
        }
        let arch = row
            .dominant_archetype
            .map(|a| a.label())
            .unwrap_or(row.phenomenon.as_str());
        let subtitle = format!("{} · {} {}", row.stop_name, row.day_label, phase_tag);
        let body = format!("{}/100 {} ({})", row.light_score, arch, row.date_str);
        if fire_os {
            fire_macos_notification("PhotoPlanner Light Watch", &subtitle, &body);
        }
        seen.insert(key);
        newly_fired.push(format!("{subtitle}: {body}"));
        if newly_fired.len() >= 3 {
            break;
        }
    }
    if !newly_fired.is_empty() {
        save_notified_keys(log_path, &seen);
    }
    newly_fired
}

pub fn dispatch_trip_watch_alerts(snapshot: &TripMatrixSnapshot, today_str: &str) -> Vec<String> {
    dispatch_trip_watch_alerts_with_log(snapshot, today_str, 2, &notified_alerts_path(), true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trip_packs::build_desktop_trip_matrix;

    #[test]
    fn test_gpx_kml_and_maps_url_importers() {
        let gpx = r#"<?xml version="1.0"?>
        <gpx version="1.1">
          <wpt lat="37.7304" lon="-119.5736"><name>Glacier Point</name><ele>2199</ele></wpt>
          <trk><name>Panorama Trail</name><trkseg>
            <trkpt lat="37.7304" lon="-119.5736"></trkpt>
            <trkpt lat="37.7350" lon="-119.5600"></trkpt>
          </trkseg></trk>
        </gpx>"#;
        let g = parse_gpx_xml(gpx);
        assert_eq!(g.stops.len(), 1);
        assert_eq!(g.stops[0].name, "Glacier Point");
        assert!((g.stops[0].elev_m - 2199.0).abs() < 1.0);
        assert_eq!(g.tracks.len(), 1);
        assert_eq!(g.tracks[0].1.len(), 2);

        let kml = r#"<kml><Document><Placemark><name>Schwabacher Landing</name>
            <Point><coordinates>-110.6725,43.7112,2010</coordinates></Point>
        </Placemark></Document></kml>"#;
        let k = parse_kml_xml(kml);
        assert_eq!(k.stops.len(), 1);
        assert_eq!(k.stops[0].name, "Schwabacher Landing");
        assert!((k.stops[0].lat - 43.7112).abs() < 1e-4);

        let (la1, lo1, nm1) = parse_geo_url_or_coords(
            "photoplanner://37.7459,-119.5332?name=Half+Dome",
        )
        .unwrap();
        assert!((la1 - 37.7459).abs() < 1e-4);
        assert!((lo1 + 119.5332).abs() < 1e-4);
        assert_eq!(nm1.as_deref(), Some("Half Dome"));

        let (la2, lo2, nm2) = parse_geo_url_or_coords(
            "https://www.google.com/maps/place/Marin+Headlands/@37.8266,-122.4995,14z",
        )
        .unwrap();
        assert!((la2 - 37.8266).abs() < 1e-4);
        assert!((lo2 + 122.4995).abs() < 1e-4);
        assert_eq!(nm2.as_deref(), Some("Marin Headlands"));

        let (la3, lo3, nm3) = parse_geo_url_or_coords(
            "https://maps.apple.com/?ll=46.8523,-121.7603&q=Mt%20Rainier",
        )
        .unwrap();
        assert!((la3 - 46.8523).abs() < 1e-4);
        assert!((lo3 + 121.7603).abs() < 1e-4);
        assert_eq!(nm3.as_deref(), Some("Mt Rainier"));
    }

    #[test]
    fn test_trip_watch_alert_dedup_within_48h() {
        let stop = TripStop::new("Half Dome".into(), "Yosemite".into(), 37.7459, -119.5332, 2694.0);
        let w = pp_weather::DayLightWindow {
            date_str: "2026-12-15".into(),
            day_label: "Tue".into(),
            phase: pp_weather::LightPhase::Sunset,
            peak_hour_local: 17.2,
            window_start_h: 16.8,
            window_end_h: 17.6,
            light_score: 88,
            horizon_gate_open_pct: 82.0,
            local_low_pct: 10.0,
            local_mid_pct: 20.0,
            local_high_pct: 45.0,
            precip_prob_pct: 5.0,
            precip_mm_hr: 0.0,
            snowfall_cm_hr: 0.0,
            temp_f: 44.0,
            wind_mph: 6.0,
            phenomenon: "Clearing Storm".into(),
            causal_reason: "Open west horizon".into(),
            is_bust: false,
            dominant_archetype: Some(pp_weather::LightArchetypeId::ClearingStorm),
            dominant_archetype_pct: 78,
            terrain_horizon_el_deg: None,
        };
        let snap = build_desktop_trip_matrix(&[(stop, vec![w])], None, 75);
        let tmp_log = std::env::temp_dir().join(format!(
            "pp_watch_dedup_{}.json",
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(9)
        ));
        let first = dispatch_trip_watch_alerts_with_log(&snap, "2026-12-14", 2, &tmp_log, false);
        assert_eq!(first.len(), 1);
        let second = dispatch_trip_watch_alerts_with_log(&snap, "2026-12-14", 2, &tmp_log, false);
        assert!(second.is_empty(), "Duplicate alert must be suppressed");
        let _ = fs::remove_file(&tmp_log);
    }
}
