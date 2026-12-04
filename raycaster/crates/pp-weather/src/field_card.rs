//! Offline Backcountry Field Card HTML Exporter & Local SQLite Field Reports Store (`pp-weather/src/field_card.rs`).
//!
//! Mobile-ready module that generates a self-contained printable backcountry shoot plan AND
//! persists user `Epic / Partial / Bust` + `Empty / Moderate / Packed` check-ins locally.

use crate::WeatherReport;
use anyhow::Result;
use chrono::Utc;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FieldCardTrailRow {
    pub name: String,
    pub distance_mi: f32,
    pub gain_ft: u32,
    pub hike_minutes: u32,
    pub light_label: String,
    pub crowd_label: String,
    pub headlamp_needed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FieldReportSummary {
    pub total_reports: u32,
    pub epic_count: u32,
    pub partial_count: u32,
    pub bust_count: u32,
    pub dominant_crowd: String,
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Renders a clean, self-contained, zero-dependency printable Backcountry Field Card HTML document.
#[allow(clippy::too_many_arguments)]
pub fn render_field_card_html(
    spot_name: &str,
    region: &str,
    lat: f64,
    lon: f64,
    elev_m: f32,
    date_str: &str,
    focal_length_mm: f32,
    weather: Option<&WeatherReport>,
    trails: &[FieldCardTrailRow],
) -> String {
    let verdict_html = if let Some(rep) = weather {
        let v = &rep.verdict;
        let hazards = if v.hazards.is_empty() {
            "<span class='chip ok'>No active weather hazards</span>".to_string()
        } else {
            v.hazards
                .iter()
                .map(|h| {
                    format!(
                        "<span class='chip warn'>{} {} — {}</span>",
                        escape_html(&h.icon),
                        escape_html(&h.short_label),
                        escape_html(&h.detail)
                    )
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        let nws_html = rep
            .nws
            .as_ref()
            .map(|n| {
                n.periods
                    .iter()
                    .take(3)
                    .map(|p| {
                        format!(
                            "<li><strong>{} ({:.0}°F):</strong> {}</li>",
                            escape_html(&p.name),
                            p.temperature_f,
                            escape_html(&p.detailed_forecast)
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default();

        let windows_html = {
            let top = rep.top_light_windows(5);
            if top.is_empty() {
                String::new()
            } else {
                let rows: String = top
                    .iter()
                    .map(|w| {
                        let hh = w.peak_hour_local.floor() as u32 % 24;
                        let mm = ((w.peak_hour_local - w.peak_hour_local.floor()) * 60.0).round() as u32 % 60;
                        format!(
                            "<tr><td><strong>{}</strong> ({})</td><td>{} {:02}:{:02}</td><td><strong>{}/100</strong></td><td>{}</td><td>{}</td></tr>",
                            escape_html(&w.day_label),
                            escape_html(&w.date_str),
                            w.phase.label(),
                            hh,
                            mm,
                            w.light_score,
                            escape_html(&w.phenomenon),
                            escape_html(&w.causal_reason),
                        )
                    })
                    .collect();
                format!(
                    "<h3>Best Light Windows (Next 7 Days · 70 km Horizon Gates)</h3>\
                     <table><thead><tr><th>Day</th><th>Window</th><th>Score</th><th>Phenomenon</th><th>Light-Gate Forecast</th></tr></thead><tbody>{}</tbody></table>",
                    rows
                )
            }
        };

        format!(
            "<div class='card'>\
             <h2>{} {} <span class='badge'>{}</span></h2>\
             <p class='pill'>{}</p>\
             <p>{}</p>\
             <div class='hazards'>{}</div>\
             <p class='meta'>Direct Light Odds: P10 {:.0}% · Expected {:.0}% · P90 {:.0}%</p>\
             {}{}</div>",
            escape_html(&v.icon),
            escape_html(&v.headline),
            escape_html(v.confidence.short_label()),
            escape_html(&v.conditions_pill),
            escape_html(&v.brief_line),
            hazards,
            v.light_p10_pct,
            v.light_p50_pct,
            v.light_p90_pct,
            windows_html,
            if nws_html.is_empty() {
                String::new()
            } else {
                format!("<h3>Official NOAA NWS Forecast</h3><ul>{}</ul>", nws_html)
            }
        )
    } else {
        "<div class='card'><p>Weather data unavailable offline.</p></div>".to_string()
    };

    let trails_html = if trails.is_empty() {
        "<p>No mapped trail routes loaded for this coordinate.</p>".to_string()
    } else {
        let rows: String = trails
            .iter()
            .map(|t| {
                format!(
                    "<tr><td><strong>{}</strong></td><td>{:.1} mi / +{} ft</td><td>~{} min {}</td><td>{}</td><td>{}</td></tr>",
                    escape_html(&t.name),
                    t.distance_mi,
                    t.gain_ft,
                    t.hike_minutes,
                    if t.headlamp_needed { "🔦" } else { "" },
                    escape_html(&t.light_label),
                    escape_html(&t.crowd_label),
                )
            })
            .collect();
        format!(
            "<table><thead><tr><th>Trail / Vantage</th><th>Distance &amp; Gain</th><th>Approach (Tobler)</th><th>Light</th><th>Solitude</th></tr></thead><tbody>{}</tbody></table>",
            rows
        )
    };

    format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>LightFinder Field Card — {spot} ({date})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 820px; margin: 24px auto; padding: 0 18px; color: #0f172a; line-height: 1.5; }}
  header {{ border-bottom: 2px solid #0f172a; padding-bottom: 10px; margin-bottom: 16px; display: flex; justify-content: space-between; align-items: baseline; }}
  h1 {{ margin: 0; font-size: 22px; }}
  .sub {{ color: #475569; font-size: 13px; }}
  .card {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; }}
  .badge {{ background: #0f172a; color: #fde047; font-size: 11px; padding: 2px 8px; border-radius: 99px; vertical-align: middle; }}
  .pill {{ font-weight: 600; color: #1e293b; }}
  .chip {{ display: inline-block; padding: 3px 8px; border-radius: 6px; font-size: 12px; margin: 2px 4px 2px 0; }}
  .chip.warn {{ background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }}
  .chip.ok {{ background: #dcfce7; color: #166534; }}
  .meta {{ color: #475569; font-size: 12px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; text-align: left; padding: 7px 8px; }}
  th {{ background: #f1f5f9; }}
  @media print {{ body {{ margin: 8px; }} }}
</style>
</head>
<body>
<header>
  <div>
    <h1>🏔 {spot}</h1>
    <div class="sub">{region} · {lat:.4}°, {lon:.4}° · {elev_ft:.0} ft ASL · Lens {fl:.0}mm</div>
  </div>
  <div class="sub"><strong>{date}</strong> · LightFinder Offline Field Card</div>
</header>
{verdict}
<div class="card">
  <h2>🥾 Photography Trails &amp; Approach Plan</h2>
  {trails}
</div>
<p class="meta">Generated offline by PhotoPlanner Native Desktop · Print or save PDF before losing cell service.</p>
</body>
</html>"#,
        spot = escape_html(spot_name),
        region = escape_html(region),
        lat = lat,
        lon = lon,
        elev_ft = elev_m * 3.28084,
        fl = focal_length_mm,
        date = escape_html(date_str),
        verdict = verdict_html,
        trails = trails_html,
    )
}

/// Writes the Field Card HTML to `~/Downloads/` (or `/tmp`) and returns its path.
pub fn write_field_card_file(slug: &str, date_str: &str, html: &str) -> Result<PathBuf> {
    let dir = std::env::var("HOME")
        .map(|h| PathBuf::from(h).join("Downloads"))
        .ok()
        .filter(|p| p.exists())
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    let safe_slug: String = slug
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' })
        .collect();
    let path = dir.join(format!("LightFinder_{}_{}.html", safe_slug, date_str));
    fs::write(&path, html)?;
    Ok(path)
}

fn open_reports_db(cache_dir: &Path) -> Result<Connection> {
    let _ = fs::create_dir_all(cache_dir);
    let db_path = cache_dir.join("field_reports.sqlite3");
    let conn = Connection::open(db_path)?;
    conn.busy_timeout(std::time::Duration::from_millis(5000))?;
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         CREATE TABLE IF NOT EXISTS field_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            spot_name TEXT NOT NULL,
            lat REAL NOT NULL,
            lon REAL NOT NULL,
            date_str TEXT NOT NULL,
            outcome TEXT NOT NULL,
            crowd TEXT NOT NULL,
            created_utc TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_field_reports_spot ON field_reports(spot_name);",
    )?;
    Ok(conn)
}

pub fn submit_local_field_report(
    cache_dir: &Path,
    spot_name: &str,
    lat: f64,
    lon: f64,
    date_str: &str,
    outcome: &str,
    crowd: &str,
) -> Result<FieldReportSummary> {
    let spot = spot_name.trim();
    if spot.is_empty() || spot.len() > 160 {
        anyhow::bail!("Invalid spot_name length (must be 1..=160 chars)");
    }
    if !lat.is_finite() || !lon.is_finite() || !(-90.0..=90.0).contains(&lat) || !(-180.0..=180.0).contains(&lon) {
        anyhow::bail!("Invalid coordinates ({}, {})", lat, lon);
    }
    if crate::cache::validate_iso_date(date_str).is_none() {
        anyhow::bail!("Invalid ISO date '{}'", date_str);
    }
    let out_norm = outcome.trim().to_lowercase();
    if !matches!(out_norm.as_str(), "epic" | "partial" | "bust") {
        anyhow::bail!("Invalid outcome '{}' (expected epic|partial|bust)", outcome);
    }
    let crowd_norm = crowd.trim().to_lowercase();
    if !matches!(crowd_norm.as_str(), "empty" | "moderate" | "packed") {
        anyhow::bail!("Invalid crowd '{}' (expected empty|moderate|packed)", crowd);
    }

    let conn = open_reports_db(cache_dir)?;
    conn.execute(
        "INSERT INTO field_reports (spot_name, lat, lon, date_str, outcome, crowd, created_utc)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        params![
            spot,
            lat,
            lon,
            date_str,
            out_norm,
            crowd_norm,
            Utc::now().to_rfc3339()
        ],
    )?;
    summarize_local_field_reports(cache_dir, spot)
}

pub fn summarize_local_field_reports(cache_dir: &Path, spot_name: &str) -> Result<FieldReportSummary> {
    let conn = open_reports_db(cache_dir)?;
    let mut stmt = conn.prepare(
        "SELECT outcome, crowd FROM field_reports WHERE spot_name = ?1",
    )?;
    let rows = stmt.query_map(params![spot_name], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
    })?;
    let mut total = 0u32;
    let mut epic = 0u32;
    let mut partial = 0u32;
    let mut bust = 0u32;
    let mut empty = 0u32;
    let mut moderate = 0u32;
    let mut packed = 0u32;
    for r in rows.flatten() {
        total += 1;
        match r.0.as_str() {
            "epic" => epic += 1,
            "partial" => partial += 1,
            "bust" => bust += 1,
            _ => {}
        }
        match r.1.as_str() {
            "empty" => empty += 1,
            "moderate" => moderate += 1,
            "packed" => packed += 1,
            _ => {}
        }
    }
    let dominant_crowd = if total == 0 {
        "No reports yet"
    } else if empty >= moderate && empty >= packed {
        "Usually Empty"
    } else if moderate >= packed {
        "Moderate Crowd"
    } else {
        "Often Packed"
    };
    Ok(FieldReportSummary {
        total_reports: total,
        epic_count: epic,
        partial_count: partial,
        bust_count: bust,
        dominant_crowd: dominant_crowd.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_field_card_html_and_sqlite_roundtrip() {
        let html = render_field_card_html(
            "Half Dome",
            "Yosemite, CA",
            37.7459,
            -119.5332,
            2694.0,
            "2026-11-30",
            50.0,
            None,
            &[FieldCardTrailRow {
                name: "Glacier Point".to_string(),
                distance_mi: 2.2,
                gain_ft: 450,
                hike_minutes: 34,
                light_label: "Alpenglow".to_string(),
                crowd_label: "Low-Crowd".to_string(),
                headlamp_needed: true,
            }],
        );
        assert!(html.contains("Half Dome") && html.contains("Glacier Point"));

        let tmp = std::env::temp_dir().join(format!("pp_test_fr_{}", std::process::id()));
        let sum = submit_local_field_report(&tmp, "Half Dome", 37.74, -119.53, "2026-11-30", "epic", "empty").unwrap();
        assert_eq!(sum.total_reports, 1);
        assert_eq!(sum.epic_count, 1);
        assert_eq!(sum.dominant_crowd, "Usually Empty");
        let _ = fs::remove_dir_all(&tmp);
    }
}
