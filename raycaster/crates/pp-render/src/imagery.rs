//! Zero-key Multi-Resolution Satellite Imagery Tile Fetcher & Nested Atlas Stitcher.
//!
//! Fetches high-resolution XYZ orthoimagery tiles in parallel from:
//! - Primary: **ESRI World Imagery** (`server.arcgisonline.com/.../World_Imagery/MapServer/tile/{z}/{y}/{x}`)
//! - Fallback: **USGS The National Map Imagery** (`basemap.nationalmap.gov/.../USGSImageryOnly/MapServer/tile/{z}/{y}/{x}`)
//!
//! Stitches two nested GPU textures with persistent local disk caching:
//! 1. **Near-Field Detail Atlas** (`1536x1536` over inner `5.0 km x 5.0 km`, `~3.2 m/px` — ultra-crisp granite & trees)
//! 2. **Wide-Field Atlas** (`1536x1536` over full `28 km x 28 km`, `~18 m/px`)

use image::{DynamicImage, RgbaImage};
use pp_terrain::{meters_per_deg_lon, METERS_PER_DEG_LAT};
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const NEAR_IMAGERY_SPAN_M: f64 = 4_200.0;
pub const ATLAS_RES: u32 = 2048;

pub struct NestedImageryAtlases {
    pub near_rgba: Vec<u8>,
    pub near_res: u32,
    pub near_span_m: f64,
    pub wide_rgba: Vec<u8>,
    pub wide_res: u32,
    pub wide_span_m: f64,
    pub has_live_imagery: bool,
}

pub fn default_imagery_cache_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("PHOTOPLANNER_CACHE_DIR") {
        let p = PathBuf::from(custom);
        if !p.as_os_str().is_empty() {
            return p.join("imagery");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".cache")
            .join("photoplanner")
            .join("imagery");
    }
    PathBuf::from("data").join("cache").join("imagery")
}

#[inline]
fn latlon_to_tile_f(lat_deg: f64, lon_deg: f64, z: u32) -> (f64, f64) {
    let n = (1u64 << z) as f64;
    let x = (lon_deg + 180.0) / 360.0 * n;
    let lat_rad = lat_deg.clamp(-85.0511, 85.0511).to_radians();
    let y = (1.0 - ((lat_rad.tan() + 1.0 / lat_rad.cos()).ln() / PI)) * 0.5 * n;
    (x, y)
}

fn fetch_single_tile(z: u32, x: u32, y: u32, cache_dir: &Path) -> Option<RgbaImage> {
    let tile_path = cache_dir.join(format!("z{}_{}_{}.jpg", z, x, y));
    if let Ok(bytes) = fs::read(&tile_path) {
        if let Ok(img) = image::load_from_memory(&bytes) {
            return Some(img.to_rgba8());
        }
    }

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(4))
        .timeout_read(Duration::from_secs(8))
        .build();

    let urls = [
        format!(
            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{}/{}/{}",
            z, y, x
        ),
        format!(
            "https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{}/{}/{}",
            z, y, x
        ),
    ];

    for url in &urls {
        if let Ok(resp) = agent
            .get(url)
            .set("User-Agent", "PhotoPlannerDesktop/5.0")
            .call()
        {
            let mut bytes = Vec::new();
            if std::io::Read::read_to_end(&mut resp.into_reader(), &mut bytes).is_ok()
                && bytes.len() > 800
            {
                if let Ok(img) = image::load_from_memory(&bytes) {
                    let _ = fs::create_dir_all(cache_dir);
                    let tmp_path = cache_dir.join(format!("z{}_{}_{}.tmp.{:?}", z, x, y, std::thread::current().id()));
                    if fs::write(&tmp_path, &bytes).is_ok() {
                        let _ = fs::rename(&tmp_path, &tile_path);
                    }
                    return Some(img.to_rgba8());
                }
            }
        }
    }
    None
}

fn stitch_atlas(
    origin_lat: f64,
    origin_lon: f64,
    span_m: f64,
    out_res: u32,
    zoom: u32,
    cache_dir: &Path,
) -> (Vec<u8>, bool) {
    let half = span_m * 0.5;
    let m_per_lon = meters_per_deg_lon(origin_lat).max(100.0);
    let min_lat = origin_lat - half / METERS_PER_DEG_LAT;
    let max_lat = origin_lat + half / METERS_PER_DEG_LAT;
    let min_lon = origin_lon - half / m_per_lon;
    let max_lon = origin_lon + half / m_per_lon;

    let (tx_min_f, ty_min_f) = latlon_to_tile_f(max_lat, min_lon, zoom);
    let (tx_max_f, ty_max_f) = latlon_to_tile_f(min_lat, max_lon, zoom);

    let x0 = tx_min_f.floor().max(0.0) as u32;
    let x1 = tx_max_f.floor().max(0.0) as u32;
    let y0 = ty_min_f.floor().max(0.0) as u32;
    let y1 = ty_max_f.floor().max(0.0) as u32;

    let mut tile_coords = Vec::new();
    for ty in y0..=y1 {
        for tx in x0..=x1 {
            tile_coords.push((tx, ty));
        }
    }

    let fetched: Vec<((u32, u32), RgbaImage)> = tile_coords
        .into_par_iter()
        .filter_map(|(tx, ty)| {
            fetch_single_tile(zoom, tx, ty, cache_dir).map(|img| ((tx, ty), img))
        })
        .collect();

    if fetched.is_empty() {
        return (vec![128u8; (out_res * out_res * 4) as usize], false);
    }

    let tiles: HashMap<(u32, u32), RgbaImage> = fetched.into_iter().collect();
    let res = out_res as usize;
    let mut out = vec![0u8; res * res * 4];

    // Row 0 = South (-half north), Row res-1 = North (+half north) to align with heightmap UVs
    // Col 0 = West (-half east), Col res-1 = East (+half east)
    out.par_chunks_mut(res * 4).enumerate().for_each(|(row, row_buf)| {
        let v = (row as f64 + 0.5) / res as f64;
        let north_m = -half + v * span_m;
        let lat = origin_lat + north_m / METERS_PER_DEG_LAT;
        for col in 0..res {
            let u = (col as f64 + 0.5) / res as f64;
            let east_m = -half + u * span_m;
            let lon = origin_lon + east_m / m_per_lon;
            let (tfx, tfy) = latlon_to_tile_f(lat, lon, zoom);
            let tx = tfx.floor().max(0.0) as u32;
            let ty = tfy.floor().max(0.0) as u32;
            let px = ((tfx - tx as f64).clamp(0.0, 0.9999) * 256.0) as u32;
            let py = ((tfy - ty as f64).clamp(0.0, 0.9999) * 256.0) as u32;
            let o4 = col * 4;
            if let Some(img) = tiles.get(&(tx, ty)) {
                let (w, h) = img.dimensions();
                let p = img.get_pixel(px.min(w - 1), py.min(h - 1));
                row_buf[o4] = p[0];
                row_buf[o4 + 1] = p[1];
                row_buf[o4 + 2] = p[2];
                // Alpha encodes foliage greenness signal `(G - max(R, B))` for realistic 3D forest placement!
                let r = p[0] as f32 / 255.0;
                let g = p[1] as f32 / 255.0;
                let b = p[2] as f32 / 255.0;
                let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                // Conifer forests in NAIP/ESRI imagery are dark, slightly green-biased (`luma 0.08..0.42`)
                let green_excess = (g - r.max(b) * 0.92).max(0.0);
                let dark_canopy = ((0.44 - luma) / 0.34).clamp(0.0, 1.0) * (luma / 0.10).clamp(0.0, 1.0);
                let forest_sig = ((green_excess * 5.2 + dark_canopy * 0.55) * (1.0 - ((luma - 0.45) * 4.0).clamp(0.0, 1.0))).clamp(0.0, 1.0);
                row_buf[o4 + 3] = (forest_sig * 255.0).round() as u8;
            } else {
                row_buf[o4] = 108;
                row_buf[o4 + 1] = 114;
                row_buf[o4 + 2] = 110;
                row_buf[o4 + 3] = 90;
            }
        }
    });

    (out, true)
}

/// Fetches both the high-res Near-Field (`5.2 km`, zoom 14 -> ~3m/px) and Wide-Field (`wide_span_m`, zoom 12)
/// satellite orthoimagery atlases in parallel, with automatic disk caching.
pub fn fetch_nested_imagery(
    origin_lat: f64,
    origin_lon: f64,
    wide_span_m: f64,
    cache_dir: &Path,
) -> NestedImageryAtlases {
    let near_span = NEAR_IMAGERY_SPAN_M.min(wide_span_m * 0.5);
    let ((near_rgba, near_ok), (wide_rgba, wide_ok)) = rayon::join(
        || stitch_atlas(origin_lat, origin_lon, near_span, ATLAS_RES, 15, cache_dir),
        || stitch_atlas(origin_lat, origin_lon, wide_span_m, ATLAS_RES, 12, cache_dir),
    );
    let _ = DynamicImage::new_rgba8(1, 1); // keep import used cleanly
    NestedImageryAtlases {
        near_rgba,
        near_res: ATLAS_RES,
        near_span_m: near_span,
        wide_rgba,
        wide_res: ATLAS_RES,
        wide_span_m,
        has_live_imagery: near_ok || wide_ok,
    }
}
