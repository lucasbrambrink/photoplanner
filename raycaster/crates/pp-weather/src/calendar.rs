//! Annual Solar Notch Alignment Calendar & Tonight's Lunar/Milky Way Astro Planner (`pp-weather/src/calendar.rs`).
//!
//! Mobile-ready wrapper combining `pp-raycast` (`compute_horizon_profile`, `detect_light_notches`,
//! `compute_subject_astro_night_summary`) and `pp-solar` (`find_notch_solar_alignments`).

use chrono::{Datelike, NaiveDate};
use pp_raycast::{
    compute_horizon_profile, compute_subject_astro_night_summary, detect_light_notches,
    extract_landmark_3d_geometry, LightNotch, SubjectAstroNightSummary,
};
use pp_solar::{find_notch_solar_alignments, SolarAlignmentWindow};
use pp_terrain::HybridTerrain;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnnualAlignmentEntry {
    pub date_str: String,
    pub phase: String,
    pub peak_local_time: String,
    pub sun_azimuth_deg: f64,
    pub sun_elevation_deg: f64,
    pub notch_azimuth_deg: f64,
    pub depth_below_walls_deg: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AstroCalendarReport {
    pub year: i32,
    pub date_str: String,
    pub astro_night: SubjectAstroNightSummary,
    pub notches_detected: usize,
    pub annual_alignments: Vec<AnnualAlignmentEntry>,
}

/// Computes tonight's Lunar Alpenglow + Galactic Core (Milky Way) windows AND the full-year
/// terrain-notch Solar Alignment Calendar for `(lat, lon)` directly from the loaded 3D DEM.
pub fn compute_astro_and_annual_calendar(
    terrain: &HybridTerrain,
    name: &str,
    lat: f64,
    lon: f64,
    date_str: &str,
) -> AstroCalendarReport {
    let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
        .unwrap_or_else(|_| chrono::Utc::now().date_naive());
    let year = naive.year();

    let target_3d = extract_landmark_3d_geometry(terrain, name, lat, lon);
    let astro_night = compute_subject_astro_night_summary(terrain, &target_3d, naive);

    // Finer 0.5° azimuth step and 65 km horizon ray distance capture distant alpine notches cleanly
    let profile = compute_horizon_profile(terrain, lat, lon, 2.0, 0.0, 359.5, 0.5, 65_000.0);
    let notches: Vec<LightNotch> = detect_light_notches(&profile, year, 1.8, 22.0);

    let mut alignments: Vec<AnnualAlignmentEntry> = Vec::new();
    for notch in notches.iter().take(6) {
        let windows: Vec<SolarAlignmentWindow> = find_notch_solar_alignments(
            lat,
            lon,
            year,
            notch.azimuth_deg,
            notch.angular_width_fwhm_deg,
            notch.floor_elevation_deg,
            notch.wall_elevation_deg,
            16,
        );
        for w in windows {
            alignments.push(AnnualAlignmentEntry {
                date_str: w.date,
                phase: w.phase,
                peak_local_time: w.peak_local_solar_time,
                sun_azimuth_deg: w.sun_azimuth_deg,
                sun_elevation_deg: w.sun_elevation_deg,
                notch_azimuth_deg: notch.azimuth_deg,
                depth_below_walls_deg: w.depth_below_walls_deg,
            });
        }
    }

    // Deduplicate by date+phase keeping highest contrast depth, then keep the top 24 windows
    // balanced across H1 (Jan–Jun) and H2 (Jul–Dec) so autumn/winter alignments are NEVER truncated!
    alignments.sort_by(|a, b| {
        a.date_str
            .cmp(&b.date_str)
            .then_with(|| a.phase.cmp(&b.phase))
            .then_with(|| {
                b.depth_below_walls_deg
                    .partial_cmp(&a.depth_below_walls_deg)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    alignments.dedup_by(|a, b| a.date_str == b.date_str && a.phase == b.phase);

    if alignments.len() > 36 {
        let mid_year = format!("{}-07-01", year);
        let (mut h1, mut h2): (Vec<_>, Vec<_>) = alignments
            .into_iter()
            .partition(|a| a.date_str < mid_year);
        h1.sort_by(|a, b| {
            b.depth_below_walls_deg
                .partial_cmp(&a.depth_below_walls_deg)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        h2.sort_by(|a, b| {
            b.depth_below_walls_deg
                .partial_cmp(&a.depth_below_walls_deg)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        h1.truncate(18);
        h2.truncate(18);
        alignments = h1;
        alignments.extend(h2);
        alignments.sort_by(|a, b| a.date_str.cmp(&b.date_str).then_with(|| a.phase.cmp(&b.phase)));
    }

    AstroCalendarReport {
        year,
        date_str: date_str.to_string(),
        astro_night,
        notches_detected: notches.len(),
        annual_alignments: alignments,
    }
}
