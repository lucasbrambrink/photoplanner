//! Seamless US-Wide XYZ Terrain & Imagery Tile Pyramid Engine + Offline Backcountry Pack Manager.
//!
//! Designed for zero-friction public-domain streaming today and a **1-line URL swap** to your own
//! Cloudflare R2 / S3 PMTiles CDN tomorrow:
//! - **Elevation XYZ (`Terrarium` 256×256 PNG)**:
//!   - Default: AWS Open Data Mapzen Terrarium (`https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png`)
//!     which embeds real **USGS 3DEP 10 m (`ned13`)** across CONUS and global elevation worldwide.
//!   - Override via `PHOTOPLANNER_TERRAIN_TILE_URL` (any `{z}/{x}/{y}` template, e.g. Cloudflare R2).
//! - **Imagery XYZ (256×256 JPEG/WebP/PNG)**:
//!   - Default: **USGS The National Map Imagery** (public-domain US NAIP + orthoimagery) with
//!     ESRI World Imagery fallback for international coordinates.
//!   - Override via `PHOTOPLANNER_IMAGERY_TILE_URL`.
//! - **3-Tier Cache**: Bounded in-memory LRU cache -> Atomic persistent disk cache -> Parallel Rayon HTTP.
//! - **Offline Backcountry Packs**: Pre-downloads elevation + imagery tile pyramids for a geographic
//!   radius into the local disk cache with a JSON manifest so desktop/mobile works 100% offline.

use anyhow::{anyhow, Result};
use chrono::Utc;
use image::RgbaImage;
use pp_terrain::{meters_per_deg_lon, ElevationSurface, METERS_PER_DEG_LAT};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const DEFAULT_TERRARIUM_URL: &str =
    "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png";
pub const DEFAULT_USGS_IMAGERY_URL: &str =
    "https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}";
pub const FALLBACK_ESRI_IMAGERY_URL: &str =
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}";

const UA: &str = "PhotoPlannerDesktop/5.1 (Tiled Terrain Engine)";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TileSourceConfig {
    pub elevation_url_template: String,
    pub imagery_url_template: String,
    pub imagery_fallback_url_template: Option<String>,
    pub cache_dir: PathBuf,
    pub source_label: String,
}

impl Default for TileSourceConfig {
    fn default() -> Self {
        let custom_elev = std::env::var("PHOTOPLANNER_TERRAIN_TILE_URL")
            .ok()
            .filter(|s| !s.trim().is_empty());
        let custom_img = std::env::var("PHOTOPLANNER_IMAGERY_TILE_URL")
            .ok()
            .filter(|s| !s.trim().is_empty());
        let api_base = std::env::var("PHOTOPLANNER_API_URL")
            .ok()
            .filter(|s| !s.trim().is_empty());

        let (elevation_url_template, imagery_url_template, imagery_fallback_url_template, source_label) =
            if let Some(ref base) = api_base {
                let b = base.trim_end_matches('/');
                (
                    custom_elev.unwrap_or_else(|| format!("{}/v1/tiles/elevation/{{z}}/{{x}}/{{y}}", b)),
                    custom_img.unwrap_or_else(|| format!("{}/v1/tiles/imagery/{{z}}/{{x}}/{{y}}", b)),
                    Some(DEFAULT_USGS_IMAGERY_URL.to_string()),
                    format!("API Tile Edge ({})", b),
                )
            } else if custom_elev.is_some() || custom_img.is_some() {
                (
                    custom_elev.unwrap_or_else(|| DEFAULT_TERRARIUM_URL.to_string()),
                    custom_img.unwrap_or_else(|| DEFAULT_USGS_IMAGERY_URL.to_string()),
                    Some(FALLBACK_ESRI_IMAGERY_URL.to_string()),
                    "Custom R2/CDN Tile Pyramid".to_string(),
                )
            } else {
                (
                    DEFAULT_TERRARIUM_URL.to_string(),
                    DEFAULT_USGS_IMAGERY_URL.to_string(),
                    Some(FALLBACK_ESRI_IMAGERY_URL.to_string()),
                    "Public CDN (AWS 10m Terrarium + USGS NAIP)".to_string(),
                )
            };

        Self {
            elevation_url_template,
            imagery_url_template,
            imagery_fallback_url_template,
            cache_dir: default_tiles_cache_dir(),
            source_label,
        }
    }
}

pub fn default_tiles_cache_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("PHOTOPLANNER_CACHE_DIR") {
        let p = PathBuf::from(custom);
        if !p.as_os_str().is_empty() {
            return p.join("tiles");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".cache")
            .join("photoplanner")
            .join("tiles");
    }
    PathBuf::from("data").join("cache").join("tiles")
}

pub fn format_tile_url(template: &str, z: u32, x: u32, y: u32) -> String {
    template
        .replace("{z}", &z.to_string())
        .replace("{x}", &x.to_string())
        .replace("{y}", &y.to_string())
}

/// Converts WGS84 `(lat_deg, lon_deg)` into continuous Web Mercator XYZ tile coordinates at `zoom`.
#[inline]
pub fn latlon_to_tile_f(lat_deg: f64, lon_deg: f64, zoom: u32) -> (f64, f64) {
    let n = (1u64 << zoom) as f64;
    let x = (lon_deg + 180.0) / 360.0 * n;
    let lat_rad = lat_deg.clamp(-85.05112878, 85.05112878).to_radians();
    let y = (1.0 - ((lat_rad.tan() + 1.0 / lat_rad.cos()).ln() / PI)) * 0.5 * n;
    (x, y)
}

/// Adaptive elevation XYZ zoom level for a given viewport span (in meters).
/// At z12 a tile spans ~7.5 km at 38°N (~29 m/px); at z13 ~3.8 km (~14.5 m/px).
pub fn choose_elevation_zoom(span_m: f64) -> u32 {
    if span_m <= 18_000.0 {
        13
    } else if span_m <= 38_000.0 {
        12
    } else if span_m <= 82_000.0 {
        11
    } else {
        10
    }
}

/// Adaptive `(near_zoom, wide_zoom)` imagery XYZ zoom levels for a given viewport span.
pub fn choose_imagery_zooms(span_m: f64) -> (u32, u32) {
    if span_m <= 32_000.0 {
        (15, 12)
    } else if span_m <= 64_000.0 {
        (14, 11)
    } else {
        (13, 10)
    }
}

/// Decodes a single Terrarium RGB pixel into elevation in meters (`-32768..+32767.996 m`).
#[inline]
pub fn decode_terrarium_rgb(r: u8, g: u8, b: u8) -> f32 {
    (r as f32 * 256.0 + g as f32 + b as f32 / 256.0) - 32768.0
}

#[derive(Debug, Clone)]
pub struct TerrariumTile {
    pub width: u32,
    pub height: u32,
    pub elev_m: Vec<f32>,
}

impl TerrariumTile {
    pub fn decode_from_bytes(bytes: &[u8]) -> Result<Self> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| anyhow!("Terrarium PNG decode failed: {}", e))?
            .to_rgb8();
        let (w, h) = img.dimensions();
        let raw = img.as_raw();
        let mut elev_m = Vec::with_capacity((w * h) as usize);
        for px in raw.as_chunks::<3>().0 {
            let z = decode_terrarium_rgb(px[0], px[1], px[2]);
            elev_m.push(if z.is_finite() { z.clamp(-500.0, 9000.0) } else { 0.0 });
        }
        Ok(Self {
            width: w,
            height: h,
            elev_m,
        })
    }

    /// Bilinearly samples elevation (meters ASL) at normalized tile coordinates `u, v in [0, 1]`.
    #[inline]
    pub fn sample_bilinear(&self, u: f64, v: f64) -> f32 {
        let w = self.width as usize;
        let h = self.height as usize;
        if w == 0 || h == 0 {
            return 0.0;
        }
        let fx = (u.clamp(0.0, 0.999999) * (w - 1) as f64) as f32;
        let fy = (v.clamp(0.0, 0.999999) * (h - 1) as f64) as f32;
        let x0 = (fx.floor() as usize).min(w - 1);
        let y0 = (fy.floor() as usize).min(h - 1);
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let z00 = self.elev_m[y0 * w + x0];
        let z10 = self.elev_m[y0 * w + x1];
        let z01 = self.elev_m[y1 * w + x0];
        let z11 = self.elev_m[y1 * w + x1];
        let z0 = z00 + (z10 - z00) * tx;
        let z1 = z01 + (z11 - z01) * tx;
        z0 + (z1 - z0) * ty
    }
}

struct BoundedCache<K, V> {
    cap: usize,
    map: HashMap<K, V>,
    order: VecDeque<K>,
}

impl<K: Eq + std::hash::Hash + Copy, V: Clone> BoundedCache<K, V> {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(16),
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&self, k: &K) -> Option<V> {
        self.map.get(k).cloned()
    }

    fn insert(&mut self, k: K, v: V) {
        if let std::collections::hash_map::Entry::Occupied(mut e) = self.map.entry(k) {
            e.insert(v);
            return;
        }
        if self.map.len() >= self.cap {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            }
        }
        self.order.push_back(k);
        self.map.insert(k, v);
    }

    fn len(&self) -> usize {
        self.map.len()
    }
}

/// Thread-safe 3-tier XYZ Tile Pyramid Cache (RAM LRU -> Persistent Disk -> Parallel HTTP).
pub struct TilePyramidCache {
    pub config: TileSourceConfig,
    http_agent: ureq::Agent,
    elev_mem: Mutex<BoundedCache<(u32, u32, u32), Arc<TerrariumTile>>>,
    img_mem: Mutex<BoundedCache<(u32, u32, u32), Arc<RgbaImage>>>,
}

impl Default for TilePyramidCache {
    fn default() -> Self {
        Self::new(TileSourceConfig::default())
    }
}

impl TilePyramidCache {
    pub fn new(config: TileSourceConfig) -> Self {
        let http_agent = ureq::AgentBuilder::new()
            .max_idle_connections_per_host(16)
            .timeout_connect(Duration::from_secs(4))
            .timeout_read(Duration::from_secs(9))
            .timeout(Duration::from_secs(14))
            .build();
        Self {
            config,
            http_agent,
            elev_mem: Mutex::new(BoundedCache::new(384)),
            img_mem: Mutex::new(BoundedCache::new(384)),
        }
    }

    pub fn ram_tile_counts(&self) -> (usize, usize) {
        let e = self.elev_mem.lock().map(|g| g.len()).unwrap_or(0);
        let i = self.img_mem.lock().map(|g| g.len()).unwrap_or(0);
        (e, i)
    }

    fn elev_disk_path(&self, z: u32, x: u32, y: u32) -> PathBuf {
        self.config
            .cache_dir
            .join("elevation")
            .join(z.to_string())
            .join(format!("{}_{}.png", x, y))
    }

    fn img_disk_path(&self, z: u32, x: u32, y: u32) -> PathBuf {
        self.config
            .cache_dir
            .join("imagery")
            .join(z.to_string())
            .join(format!("{}_{}.jpg", x, y))
    }

    /// Returns raw elevation PNG bytes (from disk cache or HTTP with retries), writing atomically to disk.
    pub fn fetch_elevation_raw_bytes(&self, z: u32, x: u32, y: u32) -> Option<Vec<u8>> {
        let path = self.elev_disk_path(z, x, y);
        if let Ok(bytes) = fs::read(&path) {
            if bytes.len() > 128 {
                return Some(bytes);
            }
        }
        let url = format_tile_url(&self.config.elevation_url_template, z, x, y);
        for attempt in 0..3u32 {
            match self.http_agent.get(&url).set("User-Agent", UA).call() {
                Ok(resp) => {
                    let mut bytes = Vec::with_capacity(48_000);
                    if std::io::Read::read_to_end(&mut resp.into_reader(), &mut bytes).is_ok()
                        && bytes.len() > 128
                    {
                        if let Some(parent) = path.parent() {
                            let _ = fs::create_dir_all(parent);
                        }
                        let tmp =
                            path.with_extension(format!("tmp.{:?}", std::thread::current().id()));
                        if fs::write(&tmp, &bytes).is_ok() {
                            let _ = fs::rename(&tmp, &path);
                        }
                        return Some(bytes);
                    }
                }
                Err(e) => {
                    if attempt == 2 {
                        eprintln!("[tiles] elev fetch failed after 3 tries {}: {}", url, e);
                    } else {
                        std::thread::sleep(Duration::from_millis(150 * (attempt as u64 + 1)));
                    }
                }
            }
        }
        None
    }

    /// Returns a decoded 256×256 `TerrariumTile` from RAM LRU, disk cache, or upstream XYZ CDN.
    pub fn fetch_elevation_tile(&self, z: u32, x: u32, y: u32) -> Option<Arc<TerrariumTile>> {
        let key = (z, x, y);
        if let Ok(guard) = self.elev_mem.lock() {
            if let Some(hit) = guard.get(&key) {
                return Some(hit);
            }
        }
        let bytes = self.fetch_elevation_raw_bytes(z, x, y)?;
        let decoded = Arc::new(TerrariumTile::decode_from_bytes(&bytes).ok()?);
        if let Ok(mut guard) = self.elev_mem.lock() {
            guard.insert(key, Arc::clone(&decoded));
        }
        Some(decoded)
    }

    /// Returns raw imagery tile bytes (from disk cache or HTTP with fallback & retry).
    pub fn fetch_imagery_raw_bytes(&self, z: u32, x: u32, y: u32) -> Option<Vec<u8>> {
        let path = self.img_disk_path(z, x, y);
        if let Ok(bytes) = fs::read(&path) {
            if bytes.len() > 600 {
                return Some(bytes);
            }
        }
        let mut urls = vec![format_tile_url(&self.config.imagery_url_template, z, x, y)];
        if let Some(ref fb) = self.config.imagery_fallback_url_template {
            urls.push(format_tile_url(fb, z, x, y));
        }
        for url in &urls {
            for attempt in 0..2u32 {
                if let Ok(resp) = self.http_agent.get(url).set("User-Agent", UA).call() {
                    let mut bytes = Vec::with_capacity(32_000);
                    if std::io::Read::read_to_end(&mut resp.into_reader(), &mut bytes).is_ok()
                        && bytes.len() > 600
                    {
                        if let Some(parent) = path.parent() {
                            let _ = fs::create_dir_all(parent);
                        }
                        let tmp =
                            path.with_extension(format!("tmp.{:?}", std::thread::current().id()));
                        if fs::write(&tmp, &bytes).is_ok() {
                            let _ = fs::rename(&tmp, &path);
                        }
                        return Some(bytes);
                    }
                }
                if attempt == 0 {
                    std::thread::sleep(Duration::from_millis(120));
                }
            }
        }
        None
    }

    /// Returns a decoded `RgbaImage` imagery tile from RAM LRU, disk cache, or upstream XYZ CDN.
    pub fn fetch_imagery_tile(&self, z: u32, x: u32, y: u32) -> Option<Arc<RgbaImage>> {
        let key = (z, x, y);
        if let Ok(guard) = self.img_mem.lock() {
            if let Some(hit) = guard.get(&key) {
                return Some(hit);
            }
        }
        let bytes = self.fetch_imagery_raw_bytes(z, x, y)?;
        let img = Arc::new(image::load_from_memory(&bytes).ok()?.to_rgba8());
        if let Ok(mut guard) = self.img_mem.lock() {
            guard.insert(key, Arc::clone(&img));
        }
        Some(img)
    }

    /// Streams & samples a `res × res` row-major f32 elevation heightmap (south-up, west-to-east)
    /// directly from the Terrarium XYZ tile pyramid using Rayon parallelism.
    ///
    /// Guarantees **zero chunk holes**: any tile that fails after retries automatically falls back
    /// to its parent zoom tile `(zoom - 1)` so we never render sea-level cliff artifacts!
    pub fn sample_heightmap_grid(
        &self,
        origin_lat: f64,
        origin_lon: f64,
        span_m: f64,
        res: usize,
        zoom: u32,
    ) -> (Vec<f32>, bool) {
        let half = span_m * 0.5;
        let m_per_lon = meters_per_deg_lon(origin_lat).max(100.0);
        let min_lat = origin_lat - half / METERS_PER_DEG_LAT;
        let max_lat = origin_lat + half / METERS_PER_DEG_LAT;
        let min_lon = origin_lon - half / m_per_lon;
        let max_lon = origin_lon + half / m_per_lon;

        let (tx0_f, ty0_f) = latlon_to_tile_f(max_lat, min_lon, zoom);
        let (tx1_f, ty1_f) = latlon_to_tile_f(min_lat, max_lon, zoom);
        let max_tile = (1u32 << zoom).saturating_sub(1);
        let x0 = (tx0_f.floor() as i64).clamp(0, max_tile as i64) as u32;
        let x1 = (tx1_f.floor() as i64).clamp(0, max_tile as i64) as u32;
        let y0 = (ty0_f.floor() as i64).clamp(0, max_tile as i64) as u32;
        let y1 = (ty1_f.floor() as i64).clamp(0, max_tile as i64) as u32;

        let mut coords = Vec::new();
        for ty in y0..=y1 {
            for tx in x0..=x1 {
                coords.push((tx, ty));
            }
        }
        let fetched: HashMap<(u32, u32), Arc<TerrariumTile>> = coords
            .par_iter()
            .filter_map(|&(tx, ty)| {
                self.fetch_elevation_tile(zoom, tx, ty)
                    .map(|t| ((tx, ty), t))
            })
            .collect();
        if fetched.is_empty() {
            return (vec![0.0; res * res], false);
        }

        // Fetch parent-zoom fallback tiles for any missing tile so zero-elevation holes can never occur
        let parent_zoom = zoom.saturating_sub(1);
        let max_parent_tile = (1u32 << parent_zoom).saturating_sub(1);
        let mut parent_coords: Vec<(u32, u32)> = coords
            .iter()
            .filter(|coord| !fetched.contains_key(coord))
            .map(|&(tx, ty)| (tx / 2, ty / 2))
            .collect();
        parent_coords.sort_unstable();
        parent_coords.dedup();

        let parent_fetched: HashMap<(u32, u32), Arc<TerrariumTile>> = if !parent_coords.is_empty() && zoom > 6 {
            parent_coords
                .into_par_iter()
                .filter_map(|(px, py)| {
                    self.fetch_elevation_tile(parent_zoom, px, py)
                        .map(|t| ((px, py), t))
                })
                .collect()
        } else {
            HashMap::new()
        };

        // Verify every required tile is covered by either exact zoom or parent zoom; never emit chunk holes
        let all_covered = coords
            .iter()
            .all(|&(tx, ty)| fetched.contains_key(&(tx, ty)) || parent_fetched.contains_key(&(tx / 2, ty / 2)));
        if !all_covered {
            eprintln!(
                "[tiles] heightmap z={} incomplete ({}/{} tiles, {} parent fallbacks); deferring to fallback",
                zoom,
                fetched.len(),
                coords.len(),
                parent_fetched.len()
            );
            return (vec![0.0; res * res], false);
        }

        let mut heights = vec![0.0_f32; res * res];
        heights
            .par_chunks_mut(res)
            .enumerate()
            .for_each(|(row, row_slice)| {
                let v = (row as f64 + 0.5) / res as f64;
                let north_m = -half + v * span_m;
                let lat = origin_lat + north_m / METERS_PER_DEG_LAT;
                for (col, cell) in row_slice.iter_mut().enumerate().take(res) {
                    let u = (col as f64 + 0.5) / res as f64;
                    let east_m = -half + u * span_m;
                    let lon = origin_lon + east_m / m_per_lon;
                    let (fx, fy) = latlon_to_tile_f(lat, lon, zoom);
                    let tx = (fx.floor() as i64).clamp(0, max_tile as i64) as u32;
                    let ty = (fy.floor() as i64).clamp(0, max_tile as i64) as u32;
                    if let Some(tile) = fetched.get(&(tx, ty)) {
                        *cell = tile.sample_bilinear(fx - tx as f64, fy - ty as f64);
                    } else if zoom > 6 {
                        let (pfx, pfy) = latlon_to_tile_f(lat, lon, parent_zoom);
                        let ptx = (pfx.floor() as i64).clamp(0, max_parent_tile as i64) as u32;
                        let pty = (pfy.floor() as i64).clamp(0, max_parent_tile as i64) as u32;
                        if let Some(ptile) = parent_fetched.get(&(ptx, pty)) {
                            *cell = ptile.sample_bilinear(pfx - ptx as f64, pfy - pty as f64);
                        }
                    }
                }
            });

        (heights, true)
    }

    /// Stitches an `out_res × out_res` south-up RGBA8 satellite orthoimagery atlas from the shared tile cache,
    /// encoding foliage greenness in the alpha channel for satellite-guided 3D conifer placement.
    pub fn stitch_imagery_atlas(
        &self,
        origin_lat: f64,
        origin_lon: f64,
        span_m: f64,
        out_res: u32,
        zoom: u32,
    ) -> (Vec<u8>, bool) {
        let half = span_m * 0.5;
        let m_per_lon = meters_per_deg_lon(origin_lat).max(100.0);
        let min_lat = origin_lat - half / METERS_PER_DEG_LAT;
        let max_lat = origin_lat + half / METERS_PER_DEG_LAT;
        let min_lon = origin_lon - half / m_per_lon;
        let max_lon = origin_lon + half / m_per_lon;

        let (tx0_f, ty0_f) = latlon_to_tile_f(max_lat, min_lon, zoom);
        let (tx1_f, ty1_f) = latlon_to_tile_f(min_lat, max_lon, zoom);
        let max_tile = (1u32 << zoom).saturating_sub(1);
        let x0 = (tx0_f.floor() as i64).clamp(0, max_tile as i64) as u32;
        let x1 = (tx1_f.floor() as i64).clamp(0, max_tile as i64) as u32;
        let y0 = (ty0_f.floor() as i64).clamp(0, max_tile as i64) as u32;
        let y1 = (ty1_f.floor() as i64).clamp(0, max_tile as i64) as u32;

        let mut coords = Vec::new();
        for ty in y0..=y1 {
            for tx in x0..=x1 {
                coords.push((tx, ty));
            }
        }
        let fetched: HashMap<(u32, u32), Arc<RgbaImage>> = coords
            .par_iter()
            .filter_map(|&(tx, ty)| {
                self.fetch_imagery_tile(zoom, tx, ty)
                    .map(|img| ((tx, ty), img))
            })
            .collect();
        if fetched.len() * 2 < coords.len().max(1) {
            return (vec![128u8; (out_res * out_res * 4) as usize], false);
        }

        let res = out_res as usize;
        let mut out = vec![0u8; res * res * 4];
        out.par_chunks_mut(res * 4)
            .enumerate()
            .for_each(|(row, row_buf)| {
                let v = (row as f64 + 0.5) / res as f64;
                let north_m = -half + v * span_m;
                let lat = origin_lat + north_m / METERS_PER_DEG_LAT;
                for col in 0..res {
                    let u = (col as f64 + 0.5) / res as f64;
                    let east_m = -half + u * span_m;
                    let lon = origin_lon + east_m / m_per_lon;
                    let (tfx, tfy) = latlon_to_tile_f(lat, lon, zoom);
                    let tx = (tfx.floor() as i64).clamp(0, max_tile as i64) as u32;
                    let ty = (tfy.floor() as i64).clamp(0, max_tile as i64) as u32;
                    let px = ((tfx - tx as f64).clamp(0.0, 0.9999) * 256.0) as u32;
                    let py = ((tfy - ty as f64).clamp(0.0, 0.9999) * 256.0) as u32;
                    let o4 = col * 4;
                    if let Some(img) = fetched.get(&(tx, ty)) {
                        let (w, h) = img.dimensions();
                        let p = img.get_pixel(px.min(w - 1), py.min(h - 1));
                        row_buf[o4] = p[0];
                        row_buf[o4 + 1] = p[1];
                        row_buf[o4 + 2] = p[2];
                        let r = p[0] as f32 / 255.0;
                        let g = p[1] as f32 / 255.0;
                        let b = p[2] as f32 / 255.0;
                        let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                        let green_excess = (g - r.max(b) * 0.92).max(0.0);
                        let dark_canopy =
                            ((0.44 - luma) / 0.34).clamp(0.0, 1.0) * (luma / 0.10).clamp(0.0, 1.0);
                        let forest_sig = ((green_excess * 5.2 + dark_canopy * 0.55)
                            * (1.0 - ((luma - 0.45) * 4.0).clamp(0.0, 1.0)))
                        .clamp(0.0, 1.0);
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
}

/// Mobile- & desktop-ready `ElevationSurface` backed directly by the Terrarium 10 m XYZ tile pyramid.
pub struct TerrariumElevationSurface {
    cache: Arc<TilePyramidCache>,
    zoom: u32,
}

impl TerrariumElevationSurface {
    pub fn new(cache: Arc<TilePyramidCache>, zoom: u32) -> Self {
        Self { cache, zoom }
    }
}

impl ElevationSurface for TerrariumElevationSurface {
    fn elevation_m(&self, lat_deg: f64, lon_deg: f64) -> f64 {
        let max_tile = (1u32 << self.zoom).saturating_sub(1);
        let (fx, fy) = latlon_to_tile_f(lat_deg, lon_deg, self.zoom);
        let tx = (fx.floor() as i64).clamp(0, max_tile as i64) as u32;
        let ty = (fy.floor() as i64).clamp(0, max_tile as i64) as u32;
        self.cache
            .fetch_elevation_tile(self.zoom, tx, ty)
            .map(|t| t.sample_bilinear(fx - tx as f64, fy - ty as f64) as f64)
            .unwrap_or(0.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OfflineRegionPackManifest {
    pub id: String,
    pub name: String,
    pub center_lat: f64,
    pub center_lon: f64,
    pub radius_km: f64,
    pub elevation_zooms: Vec<u32>,
    pub imagery_zooms: Vec<u32>,
    pub tile_count: usize,
    pub bytes_on_disk: u64,
    pub created_utc: String,
    #[serde(default)]
    pub trail_count: usize,
    #[serde(default)]
    pub saved_shot_count: usize,
    #[serde(default)]
    pub forecast_cached_utc: Option<String>,
}

pub fn offline_packs_dir(cache_dir: &Path) -> PathBuf {
    cache_dir.join("packs")
}

fn packs_dir(cache_dir: &Path) -> PathBuf {
    offline_packs_dir(cache_dir)
}

/// Writes or updates an existing `OfflineRegionPackManifest` JSON on disk.
pub fn update_offline_pack_manifest(
    cache_dir: &Path,
    manifest: &OfflineRegionPackManifest,
) -> Result<()> {
    let pdir = packs_dir(cache_dir);
    fs::create_dir_all(&pdir)?;
    let mpath = pdir.join(format!("{}.json", manifest.id));
    fs::write(&mpath, serde_json::to_string_pretty(manifest)?)?;
    Ok(())
}

/// Downloads a self-contained offline backcountry tile pyramid (elevation z10–z12 + imagery z11–z13)
/// around `(center_lat, center_lon)` into the persistent disk cache and saves a manifest JSON.
pub fn download_offline_region_pack(
    cache: &TilePyramidCache,
    name: &str,
    center_lat: f64,
    center_lon: f64,
    radius_km: f64,
) -> Result<OfflineRegionPackManifest> {
    let rad_m = radius_km.clamp(5.0, 45.0) * 1000.0;
    let m_per_lon = meters_per_deg_lon(center_lat).max(100.0);
    let min_lat = center_lat - rad_m / METERS_PER_DEG_LAT;
    let max_lat = center_lat + rad_m / METERS_PER_DEG_LAT;
    let min_lon = center_lon - rad_m / m_per_lon;
    let max_lon = center_lon + rad_m / m_per_lon;

    let elev_zooms = vec![10u32, 11, 12];
    let img_zooms = vec![11u32, 12, 13];

    let mut elev_jobs = Vec::new();
    for &z in &elev_zooms {
        let (x0f, y0f) = latlon_to_tile_f(max_lat, min_lon, z);
        let (x1f, y1f) = latlon_to_tile_f(min_lat, max_lon, z);
        let max_t = (1u32 << z).saturating_sub(1);
        let x0 = (x0f.floor() as i64).clamp(0, max_t as i64) as u32;
        let x1 = (x1f.floor() as i64).clamp(0, max_t as i64) as u32;
        let y0 = (y0f.floor() as i64).clamp(0, max_t as i64) as u32;
        let y1 = (y1f.floor() as i64).clamp(0, max_t as i64) as u32;
        for ty in y0..=y1 {
            for tx in x0..=x1 {
                elev_jobs.push((z, tx, ty));
            }
        }
    }

    let mut img_jobs = Vec::new();
    for &z in &img_zooms {
        let (x0f, y0f) = latlon_to_tile_f(max_lat, min_lon, z);
        let (x1f, y1f) = latlon_to_tile_f(min_lat, max_lon, z);
        let max_t = (1u32 << z).saturating_sub(1);
        let x0 = (x0f.floor() as i64).clamp(0, max_t as i64) as u32;
        let x1 = (x1f.floor() as i64).clamp(0, max_t as i64) as u32;
        let y0 = (y0f.floor() as i64).clamp(0, max_t as i64) as u32;
        let y1 = (y1f.floor() as i64).clamp(0, max_t as i64) as u32;
        for ty in y0..=y1 {
            for tx in x0..=x1 {
                img_jobs.push((z, tx, ty));
            }
        }
    }

    let (elev_bytes, elev_cnt): (u64, usize) = elev_jobs
        .into_par_iter()
        .filter_map(|(z, x, y)| cache.fetch_elevation_raw_bytes(z, x, y).map(|b| b.len() as u64))
        .fold(|| (0u64, 0usize), |acc, sz| (acc.0 + sz, acc.1 + 1))
        .reduce(|| (0u64, 0usize), |a, b| (a.0 + b.0, a.1 + b.1));

    let (img_bytes, img_cnt): (u64, usize) = img_jobs
        .into_par_iter()
        .filter_map(|(z, x, y)| cache.fetch_imagery_raw_bytes(z, x, y).map(|b| b.len() as u64))
        .fold(|| (0u64, 0usize), |acc, sz| (acc.0 + sz, acc.1 + 1))
        .reduce(|| (0u64, 0usize), |a, b| (a.0 + b.0, a.1 + b.1));

    let safe_id: String = name
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let manifest = OfflineRegionPackManifest {
        id: format!("{}_{:.2}_{:.2}", safe_id, center_lat, center_lon),
        name: name.to_string(),
        center_lat,
        center_lon,
        radius_km,
        elevation_zooms: elev_zooms,
        imagery_zooms: img_zooms,
        tile_count: elev_cnt + img_cnt,
        bytes_on_disk: elev_bytes + img_bytes,
        created_utc: Utc::now().to_rfc3339(),
        trail_count: 0,
        saved_shot_count: 0,
        forecast_cached_utc: None,
    };

    update_offline_pack_manifest(&cache.config.cache_dir, &manifest)?;
    Ok(manifest)
}

pub fn list_offline_region_packs(cache_dir: &Path) -> Vec<OfflineRegionPackManifest> {
    let pdir = packs_dir(cache_dir);
    let Ok(entries) = fs::read_dir(&pdir) else {
        return Vec::new();
    };
    let mut packs = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("json") {
            if let Ok(raw) = fs::read_to_string(&p) {
                if let Ok(m) = serde_json::from_str::<OfflineRegionPackManifest>(&raw) {
                    packs.push(m);
                }
            }
        }
    }
    packs.sort_by(|a, b| b.created_utc.cmp(&a.created_utc));
    packs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_terrarium_decode_known_elevations() {
        // Sea level = 0.0 m -> 32768 = 128 * 256 + 0 + 0/256
        assert!((decode_terrarium_rgb(128, 0, 0) - 0.0).abs() < 1e-4);
        // Half Dome ~2694.5 m -> 32768 + 2694.5 = 35462.5 -> R=138, G=134, B=128
        assert!((decode_terrarium_rgb(138, 134, 128) - 2694.5).abs() < 1e-3);
        // Death Valley -86.0 m -> 32682 -> R=127, G=170, B=0
        assert!((decode_terrarium_rgb(127, 170, 0) - (-86.0)).abs() < 1e-3);
    }

    #[test]
    fn test_tile_url_template_and_zoom_selection() {
        let r2 = "https://tiles.lightfinder.app/elevation/{z}/{x}/{y}.png";
        assert_eq!(
            format_tile_url(r2, 12, 687, 1583),
            "https://tiles.lightfinder.app/elevation/12/687/1583.png"
        );
        assert_eq!(choose_elevation_zoom(14_000.0), 13);
        assert_eq!(choose_elevation_zoom(28_000.0), 12);
        assert_eq!(choose_elevation_zoom(60_000.0), 11);
        assert_eq!(choose_elevation_zoom(100_000.0), 10);
    }

    #[test]
    fn test_latlon_to_tile_yosemite_z12() {
        let (tx, ty) = latlon_to_tile_f(37.7459, -119.5332, 12);
        assert_eq!(tx.floor() as u32, 687);
        assert_eq!(ty.floor() as u32, 1583);
    }
}
