//! Zero-key, mobile-ready Live Mountain & Coastal Webcam Client (`ALERTCalifornia` + `PhenoCam`)
//! & Pure-Rust Sky RGB Chromaticity Analyzer (`pp-weather/src/webcams.rs`).

use crate::cache;
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

const ALERTCA_CATALOG_URL: &str =
    "https://cameras.alertcalifornia.org/public-camera-data/all_cameras-v3.json";
const ALERTCA_FRAME_BASE: &str = "https://cameras.alertcalifornia.org/public-camera-data";
const PHENOCAM_CATALOG_URL: &str =
    "https://phenocam.nau.edu/api/cameras/?limit=2000&format=json";
const PHENOCAM_BASE_URL: &str = "https://phenocam.nau.edu";
const UA: &str = "PhotoPlannerDesktop/5.0 (Mountain Webcam Verification)";
const MAX_WEBCAM_CATALOG_BYTES: usize = 16 * 1024 * 1024;
const MAX_WEBCAM_IMAGE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebcamCandidate {
    pub source: String, // "ALERTCalifornia" or "PhenoCam"
    pub id: String,
    pub name: String,
    pub lat: f64,
    pub lon: f64,
    pub elevation_m: f64,
    pub distance_km: f64,
    pub azimuth_deg: Option<f64>,
    pub pitch_deg: Option<f64>,
    pub fov_deg: Option<f64>,
    pub image_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkyChromaticityMetrics {
    pub rb_warmth: f32,
    pub rg_crimson: f32,
    pub saturation_p85: f32,
    pub empirical_alpenglow_score: f32,
    pub sky_label: String,
}

#[derive(Debug, Clone)]
pub struct LoadedWebcamFrame {
    pub camera: WebcamCandidate,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub metrics: SkyChromaticityMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedCamEntry {
    source: String,
    id: String,
    name: String,
    lat: f64,
    lon: f64,
    elevation_m: f64,
    azimuth_deg: Option<f64>,
    pitch_deg: Option<f64>,
    fov_deg: Option<f64>,
    image_url: String,
}

fn haversine_km(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let r = 6371.0;
    let p1 = lat1.to_radians();
    let p2 = lat2.to_radians();
    let dp = (lat2 - lat1).to_radians();
    let dl = (lon2 - lon1).to_radians();
    let a = ((dp * 0.5).sin().powi(2) + p1.cos() * p2.cos() * (dl * 0.5).sin().powi(2)).clamp(0.0, 1.0);
    2.0 * r * a.sqrt().asin()
}

fn load_alertca_catalog(cache_dir: &Path) -> Vec<CachedCamEntry> {
    let key = "alertca_catalog_v1";
    if let Some(cached) = cache::get_json::<Vec<CachedCamEntry>>(cache_dir, key, 24 * 3600) {
        return cached;
    }
    let Ok(resp) = cache::http_client().get(ALERTCA_CATALOG_URL).set("User-Agent", UA).call() else {
        return Vec::new();
    };
    let Ok(bytes) = cache::read_bounded(resp.into_reader(), MAX_WEBCAM_CATALOG_BYTES) else {
        return Vec::new();
    };
    let Ok(json) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return Vec::new();
    };
    let Some(feats) = json.get("features").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(feats.len());
    for feat in feats {
        let Some(coords) = feat
            .get("geometry")
            .and_then(|g| g.get("coordinates"))
            .and_then(|c| c.as_array())
        else {
            continue;
        };
        if coords.len() < 2 {
            continue;
        }
        let lon = coords[0].as_f64().unwrap_or(0.0);
        let lat = coords[1].as_f64().unwrap_or(0.0);
        let elev = coords.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0);
        if lat.abs() < 1.0 || lon.abs() < 1.0 {
            continue;
        }
        let Some(p) = feat.get("properties") else {
            continue;
        };
        let id = p.get("id").and_then(|v| v.as_str()).unwrap_or("").trim();
        if id.is_empty() {
            continue;
        }
        let name = p
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or(id)
            .to_string();
        let az = p.get("az_current").and_then(|v| v.as_f64());
        let tilt = p.get("tilt_current").and_then(|v| v.as_f64());
        let fov = p.get("fov").and_then(|v| v.as_f64());
        let image_url = format!("{}/{}/latest-frame.jpg", ALERTCA_FRAME_BASE, id);
        out.push(CachedCamEntry {
            source: "ALERTCalifornia".to_string(),
            id: id.to_string(),
            name,
            lat,
            lon,
            elevation_m: elev,
            azimuth_deg: az,
            pitch_deg: tilt,
            fov_deg: fov,
            image_url,
        });
    }
    if !out.is_empty() {
        cache::put_json(cache_dir, key, &out);
    }
    out
}

fn load_phenocam_catalog(cache_dir: &Path) -> Vec<CachedCamEntry> {
    let key = "phenocam_catalog_v1";
    if let Some(cached) = cache::get_json::<Vec<CachedCamEntry>>(cache_dir, key, 24 * 3600) {
        return cached;
    }
    let Ok(resp) = cache::http_client().get(PHENOCAM_CATALOG_URL).set("User-Agent", UA).call() else {
        return Vec::new();
    };
    let Ok(bytes) = cache::read_bounded(resp.into_reader(), MAX_WEBCAM_CATALOG_BYTES) else {
        return Vec::new();
    };
    let Ok(json) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return Vec::new();
    };
    let Some(arr) = json.get("results").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in arr {
        let active = item.get("active").and_then(|v| v.as_bool()).unwrap_or(false);
        if !active {
            continue;
        }
        let Some(site) = item.get("Sitename").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(lat) = item.get("Lat").and_then(|v| v.as_f64()) else {
            continue;
        };
        let Some(lon) = item.get("Lon").and_then(|v| v.as_f64()) else {
            continue;
        };
        let elev = item.get("Elev").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let az = item.get("camera_orientation").and_then(|v| v.as_str()).and_then(|s| match s {
            "N" => Some(0.0),
            "NE" => Some(45.0),
            "E" => Some(90.0),
            "SE" => Some(135.0),
            "S" => Some(180.0),
            "SW" => Some(225.0),
            "W" => Some(270.0),
            "NW" => Some(315.0),
            _ => None,
        });
        let image_url = format!("{}/data/latest/{}.jpg", PHENOCAM_BASE_URL, site);
        out.push(CachedCamEntry {
            source: "PhenoCam".to_string(),
            id: site.to_string(),
            name: site.to_string(),
            lat,
            lon,
            elevation_m: elev,
            azimuth_deg: az,
            pitch_deg: Some(-2.0),
            fov_deg: Some(55.0),
            image_url,
        });
    }
    if !out.is_empty() {
        cache::put_json(cache_dir, key, &out);
    }
    out
}

/// Finds up to `limit` nearest active live mountain/coastal webcams within `max_radius_km` of `(lat, lon)`.
pub fn find_nearest_webcams(
    lat: f64,
    lon: f64,
    max_radius_km: f64,
    limit: usize,
    cache_dir: &Path,
) -> Vec<WebcamCandidate> {
    let margin_deg = (max_radius_km / 111.0).clamp(0.5, 5.0);
    let in_alertca_bbox = lat >= 32.0 - margin_deg
        && lat <= 43.0 + margin_deg
        && lon >= -125.0 - margin_deg
        && lon <= -114.0 + margin_deg;

    let (ac, pc) = std::thread::scope(|s| {
        let h_ac = s.spawn(move || {
            if in_alertca_bbox {
                load_alertca_catalog(cache_dir)
            } else {
                Vec::new()
            }
        });
        let h_pc = s.spawn(move || load_phenocam_catalog(cache_dir));
        (
            h_ac.join().unwrap_or_default(),
            h_pc.join().unwrap_or_default(),
        )
    });

    let mut cands: Vec<WebcamCandidate> = ac
        .into_iter()
        .chain(pc)
        .filter_map(|c| {
            let d = haversine_km(lat, lon, c.lat, c.lon);
            if d <= max_radius_km {
                Some(WebcamCandidate {
                    source: c.source,
                    id: c.id,
                    name: c.name,
                    lat: c.lat,
                    lon: c.lon,
                    elevation_m: c.elevation_m,
                    distance_km: (d * 10.0).round() / 10.0,
                    azimuth_deg: c.azimuth_deg,
                    pitch_deg: c.pitch_deg,
                    fov_deg: c.fov_deg,
                    image_url: c.image_url,
                })
            } else {
                None
            }
        })
        .collect();

    cands.sort_by(|a, b| a.distance_km.total_cmp(&b.distance_km));
    cands.truncate(limit);
    cands
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Segments upper sky band using camera pitch & FOV (pitch-aware horizon segmentation), rejects
/// IR/monochrome night-vision feeds and direct sun-glare clipping, and applies a twilight elevation gate.
#[allow(clippy::too_many_arguments)]
pub fn analyze_webcam_sky_chromaticity_full(
    rgba: &[u8],
    width: u32,
    height: u32,
    sun_el_deg: Option<f64>,
    sun_az_deg: Option<f64>,
    cam_az_deg: Option<f64>,
    cam_pitch_deg: Option<f64>,
    cam_fov_deg: Option<f64>,
    is_stale: bool,
) -> SkyChromaticityMetrics {
    if width < 16 || height < 16 || rgba.len() < (width * height * 4) as usize {
        return SkyChromaticityMetrics {
            rb_warmth: 1.0,
            rg_crimson: 1.0,
            saturation_p85: 0.0,
            empirical_alpenglow_score: 0.0,
            sky_label: "No Frame".to_string(),
        };
    }
    if is_stale {
        return SkyChromaticityMetrics {
            rb_warmth: 1.0,
            rg_crimson: 1.0,
            saturation_p85: 0.0,
            empirical_alpenglow_score: 0.0,
            sky_label: "Stale Frame (>90m old)".to_string(),
        };
    }

    if let Some(el) = sun_el_deg {
        if el < -8.0 {
            return SkyChromaticityMetrics {
                rb_warmth: 1.0,
                rg_crimson: 1.0,
                saturation_p85: 0.0,
                empirical_alpenglow_score: 0.0,
                sky_label: "Night / Pre-Twilight".to_string(),
            };
        }
    }

    // Pitch-aware horizon estimation: positive pitch looks up -> horizon sits lower in frame;
    // negative pitch looks down -> horizon sits higher in frame.
    let v_fov = (cam_fov_deg.unwrap_or(55.0) * 0.62).clamp(20.0, 75.0);
    let pitch = cam_pitch_deg.unwrap_or(-2.0).clamp(-35.0, 35.0);
    let horizon_frac = (0.50 + pitch / v_fov).clamp(0.18, 0.72) as f32;
    let y0 = ((height as f32) * 0.06) as u32;
    let y1 = (((height as f32) * (horizon_frac - 0.04).clamp(0.14, 0.45)) as u32).max(y0 + 2);
    let step = (width / 120).max(1);

    // Check if camera points directly into the solar disk (sun-azimuth clipping risk)
    let looking_into_sun = match (sun_az_deg, cam_az_deg, sun_el_deg) {
        (Some(saz), Some(caz), Some(sel)) => {
            let mut daz = (saz - caz).rem_euclid(360.0);
            if daz > 180.0 {
                daz = 360.0 - daz;
            }
            daz <= 16.0 && sel > -1.0 && sel < 25.0
        }
        _ => false,
    };

    let mut pixel_scores = Vec::with_capacity(1200);
    let mut rb_vals = Vec::with_capacity(1200);
    let mut rg_vals = Vec::with_capacity(1200);
    let mut sat_vals = Vec::with_capacity(1200);
    let mut chroma_diff_vals = Vec::with_capacity(1200);
    let mut luma_sum = 0.0f32;
    let mut clipped_count = 0u32;
    let mut count = 0u32;

    for y in (y0..y1).step_by(step as usize) {
        for x in (0..width).step_by(step as usize) {
            let idx = ((y * width + x) * 4) as usize;
            let r_s = rgba[idx] as f32 / 255.0;
            let g_s = rgba[idx + 1] as f32 / 255.0;
            let b_s = rgba[idx + 2] as f32 / 255.0;
            let luma = 0.299 * r_s + 0.587 * g_s + 0.114 * b_s;
            luma_sum += luma;
            count += 1;
            let cmax = r_s.max(g_s).max(b_s);
            let cmin = r_s.min(g_s).min(b_s);
            let sat = if cmax > 1e-4 { (cmax - cmin) / cmax } else { 0.0 };
            chroma_diff_vals.push((r_s - g_s).abs() + (g_s - b_s).abs());

            // Reject blown-out solar glare / clipped highlights when pointing near the sun
            if cmax > 0.97 && (sat < 0.10 || (looking_into_sun && luma > 0.90)) {
                clipped_count += 1;
                continue;
            }
            if luma > 0.08 {
                let r = srgb_to_linear(r_s);
                let g = srgb_to_linear(g_s);
                let b = srgb_to_linear(b_s);
                let rb = (r / (b + 0.02)).sqrt();
                let rg = (r / (g + 0.02)).sqrt();
                let p_warm = ((rb - 1.02) * 52.0).clamp(0.0, 55.0);
                let p_crim = ((rg - 1.04) * 75.0).clamp(0.0, 25.0);
                let p_sat = if rb > 1.05 { (sat * 35.0).clamp(0.0, 20.0) } else { 0.0 };
                pixel_scores.push((p_warm + p_crim + p_sat).clamp(0.0, 100.0));
                rb_vals.push(rb);
                rg_vals.push(rg);
                sat_vals.push(sat);
            }
        }
    }

    let pct = |v: &mut Vec<f32>, p: f32| -> f32 {
        v.sort_by(|a, b| a.total_cmp(b));
        let idx = ((v.len() as f32 - 1.0) * p).round() as usize;
        v[idx.min(v.len() - 1)]
    };

    // Detect monochrome / IR night-vision camera feeds (near-zero inter-channel color difference)
    if !chroma_diff_vals.is_empty() && pct(&mut chroma_diff_vals, 0.95) < 0.028 {
        return SkyChromaticityMetrics {
            rb_warmth: 1.0,
            rg_crimson: 1.0,
            saturation_p85: 0.0,
            empirical_alpenglow_score: 0.0,
            sky_label: "IR / Monochrome Feed".to_string(),
        };
    }

    let mean_luma = if count > 0 { luma_sum / count as f32 } else { 0.0 };
    if pixel_scores.len() < 10 || mean_luma < 0.06 {
        return SkyChromaticityMetrics {
            rb_warmth: 1.0,
            rg_crimson: 1.0,
            saturation_p85: 0.0,
            empirical_alpenglow_score: 0.0,
            sky_label: "Night / Dark Frame".to_string(),
        };
    }

    let rb_p90 = pct(&mut rb_vals, 0.90);
    let rg_p90 = pct(&mut rg_vals, 0.90);
    let sat_p85 = pct(&mut sat_vals, 0.85);
    let mut score = pct(&mut pixel_scores, 0.88);

    // Dampen score if heavy direct solar glare clipped > 30% of the upper sky
    let clip_frac = clipped_count as f32 / count.max(1) as f32;
    if looking_into_sun && clip_frac > 0.25 {
        score *= (1.0 - (clip_frac - 0.25) * 1.1).clamp(0.35, 1.0);
    }

    let off_twilight = sun_el_deg.is_some_and(|el| el > 14.0);
    if off_twilight {
        score = (score * 0.25).min(24.0);
    }

    let sky_label = if off_twilight {
        if sat_p85 < 0.14 {
            "Daytime Overcast / Haze"
        } else {
            "Daytime Sky (Off-Twilight)"
        }
    } else if score >= 62.0 {
        "Active Sunset / Alpenglow Fire"
    } else if score >= 36.0 {
        "Warm Golden Horizon"
    } else if sat_p85 < 0.14 {
        "Neutral Overcast / Fog"
    } else {
        "Crisp Blue Sky"
    };

    SkyChromaticityMetrics {
        rb_warmth: (rb_p90 * 100.0).round() / 100.0,
        rg_crimson: (rg_p90 * 100.0).round() / 100.0,
        saturation_p85: (sat_p85 * 100.0).round() / 100.0,
        empirical_alpenglow_score: score.round(),
        sky_label: sky_label.to_string(),
    }
}

/// Segments upper sky band in linear light with optional solar-elevation twilight gate.
pub fn analyze_webcam_sky_chromaticity_with_sun(
    rgba: &[u8],
    width: u32,
    height: u32,
    sun_el_deg: Option<f64>,
) -> SkyChromaticityMetrics {
    analyze_webcam_sky_chromaticity_full(rgba, width, height, sun_el_deg, None, None, None, None, false)
}

/// Backward-compatible wrapper analyzing upper sky chromaticity without an explicit solar angle.
pub fn analyze_webcam_sky_chromaticity(rgba: &[u8], width: u32, height: u32) -> SkyChromaticityMetrics {
    analyze_webcam_sky_chromaticity_with_sun(rgba, width, height, None)
}

/// Downloads, resizes (<= 640px wide for fast UI upload), decodes, checks HTTP `Last-Modified`
/// freshness, and analyzes a live webcam frame with pitch-aware horizon segmentation.
pub fn fetch_live_webcam_frame(cam: &WebcamCandidate) -> Result<LoadedWebcamFrame> {
    let resp = cache::http_client()
        .get(&cam.image_url)
        .set("User-Agent", UA)
        .call()
        .map_err(|e| anyhow!("Webcam image fetch failed: {}", e))?;
    let is_stale = resp
        .header("Last-Modified")
        .and_then(|lm| chrono::DateTime::parse_from_rfc2822(lm).ok())
        .map(|dt| (chrono::Utc::now() - dt.with_timezone(&chrono::Utc)).num_minutes() > 90)
        .unwrap_or(false);
    let bytes = cache::read_bounded(resp.into_reader(), MAX_WEBCAM_IMAGE_BYTES)
        .map_err(|e| anyhow!("Webcam read error: {}", e))?;

    let dyn_img = image::load_from_memory(&bytes)
        .map_err(|e| anyhow!("Webcam JPEG decode error: {}", e))?;
    let resized = if dyn_img.width() > 640 {
        dyn_img.resize(640, 360, image::imageops::FilterType::Triangle)
    } else {
        dyn_img
    };
    let rgba_img = resized.to_rgba8();
    let (w, h) = rgba_img.dimensions();
    let rgba = rgba_img.into_raw();
    let sp = pp_solar::solar_position(cam.lat, cam.lon, chrono::Utc::now());
    let metrics = analyze_webcam_sky_chromaticity_full(
        &rgba,
        w,
        h,
        Some(sp.apparent_elevation_deg),
        Some(sp.azimuth_deg),
        cam.azimuth_deg,
        cam.pitch_deg,
        cam.fov_deg,
        is_stale,
    );

    Ok(LoadedWebcamFrame {
        camera: cam.clone(),
        width: w,
        height: h,
        rgba,
        metrics,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chromaticity_detects_warm_alpenglow_vs_overcast_ir_and_stale() {
        let mut warm = vec![0u8; 64 * 64 * 4];
        for px in warm.chunks_exact_mut(4) {
            px[0] = 245;
            px[1] = 140;
            px[2] = 75;
            px[3] = 255;
        }
        let m_warm = analyze_webcam_sky_chromaticity(&warm, 64, 64);
        assert!(m_warm.empirical_alpenglow_score >= 60.0);

        let mut grey = vec![0u8; 64 * 64 * 4];
        for px in grey.chunks_exact_mut(4) {
            px[0] = 160;
            px[1] = 162;
            px[2] = 165;
            px[3] = 255;
        }
        let m_grey = analyze_webcam_sky_chromaticity(&grey, 64, 64);
        assert!(m_grey.empirical_alpenglow_score < 20.0);

        // Monochrome IR camera feed must be rejected cleanly
        let mut ir = vec![0u8; 64 * 64 * 4];
        for px in ir.chunks_exact_mut(4) {
            px[0] = 128;
            px[1] = 128;
            px[2] = 128;
            px[3] = 255;
        }
        let m_ir = analyze_webcam_sky_chromaticity(&ir, 64, 64);
        assert_eq!(m_ir.empirical_alpenglow_score, 0.0);
        assert!(m_ir.sky_label.contains("Monochrome"));

        // Stale frame (>90m old) must be rejected cleanly
        let m_stale = analyze_webcam_sky_chromaticity_full(
            &warm,
            64,
            64,
            Some(2.0),
            None,
            None,
            None,
            None,
            true,
        );
        assert_eq!(m_stale.empirical_alpenglow_score, 0.0);
        assert!(m_stale.sky_label.contains("Stale"));
    }
}
