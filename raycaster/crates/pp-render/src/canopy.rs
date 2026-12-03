//! 3-Tier Canopy Height & Foliage-Occlusion Sightline Engine (`pp-render::canopy`).
//!
//! Distinguishes **Open Sightline**, **Partial Tree Window (±40 ft)**, and **Likely Tree-Blocked**
//! trail sections and camera viewpoints without relying on inaccurate procedural 3D trees:
//!   1. **Tier 1 (Flagship US parks, pre-baked)**: Compact 36-bin per-trail 360° canopy horizon
//!      packs (`data/park_packs/{park_id}_canopy.json`) fused from public-domain USGS 3DEP Airborne
//!      LiDAR EPT (`DSM - DTM` + canopy density) + Meta/WRI 1 m Global CHMv1.
//!   2. **Tier 2 (Global / arbitrary coords & 72-bin Viewfinder bands)**: On-demand Meta/WRI 1 m
//!      Global CHMv1 Cloud-Optimized BigTIFF byte-range streaming via AWS Open Data (`CC-BY 4.0`,
//!      pure Rust `ureq` + `flate2`, disk-cached compact patches).
//!   3. **Tier 3 (Resilient CONUS fallback)**: USFS NLCD 30 m Percent Tree Canopy Cover ArcGIS
//!      ImageServer fallback when AWS S3 is unreachable.

use crate::terrain_data::TerrainSceneData;
use anyhow::{anyhow, Result};
use flate2::read::ZlibDecoder;
use serde::Deserialize;
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

const M_PER_DEG_LAT: f64 = 111_132.92;
const EARTH_RADIUS_MERC: f64 = 6_378_137.0;
const R_EARTH_REFRACTED_M: f64 = 7_349_000.0;

const META_CHM_V1_BASE: &str =
    "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm";
const USFS_NLCD_TCC_EXPORT: &str =
    "https://imagery.geoplatform.gov/iipp/rest/services/Vegetation/USFS_EDW_NLCD_TCC_CONUS/ImageServer/exportImage";

const RING_ENC_MIN_DEG: f32 = -25.0;
const RING_ENC_STEP_DEG: f32 = 0.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CanopyStatus {
    Open,
    Partial,
    Occluded,
    #[default]
    Unknown,
}

impl CanopyStatus {
    pub fn label(self) -> &'static str {
        match self {
            CanopyStatus::Open => "Open Sightline",
            CanopyStatus::Partial => "Partial Tree Window",
            CanopyStatus::Occluded => "Likely Tree-Blocked",
            CanopyStatus::Unknown => "Canopy Unchecked",
        }
    }

    pub fn short_badge(self) -> &'static str {
        match self {
            CanopyStatus::Open => "Open View",
            CanopyStatus::Partial => "Tree Window",
            CanopyStatus::Occluded => "Tree-Screened",
            CanopyStatus::Unknown => "",
        }
    }

    pub fn is_known(self) -> bool {
        !matches!(self, CanopyStatus::Unknown)
    }
}

#[derive(Debug, Clone)]
pub struct CanopyHorizonReport {
    pub lat: f64,
    pub lon: f64,
    pub status: CanopyStatus,
    pub label: String,
    pub detail: String,
    pub source: String,
    pub overhead_canopy_m: f32,
    pub foreground_max_canopy_m: f32,
    pub density_pct: f32,
    pub canopy_elev_center_deg: f32,
    pub canopy_elev_best_12m_deg: f32,
    pub canopy_clearance_deg: f32,
    pub best_12m_clearance_deg: f32,
    pub target_az_deg: f32,
    pub target_el_deg: f32,
    /// 72-bin (5° azimuth) centerline canopy horizon elevation angles (degrees)
    pub ring_center_deg: Vec<f32>,
    /// 72-bin (5° azimuth) best-of-12m-buffer canopy horizon elevation angles (degrees)
    pub ring_best_12m_deg: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct ChmPatch {
    pub width: usize,
    pub height: usize,
    pub chm: Vec<u8>,
    pub density: Option<Vec<u8>>,
    pub min_mx: f64,
    pub max_mx: f64,
    pub min_my: f64,
    pub max_my: f64,
    pub source: String,
}

impl ChmPatch {
    pub fn sample_chm(&self, mx: f64, my: f64) -> f32 {
        self.sample_grid(&self.chm, mx, my)
    }

    pub fn sample_density(&self, mx: f64, my: f64) -> Option<f32> {
        self.density.as_ref().map(|d| self.sample_grid(d, mx, my))
    }

    fn sample_grid(&self, grid: &[u8], mx: f64, my: f64) -> f32 {
        if self.width < 2 || self.height < 2 {
            return 0.0;
        }
        let dx = (self.max_mx - self.min_mx).max(1e-6);
        let dy = (self.max_my - self.min_my).max(1e-6);
        let u = (mx - self.min_mx) / dx * (self.width - 1) as f64;
        let v = (self.max_my - my) / dy * (self.height - 1) as f64;
        if u < -0.5 || u > self.width as f64 - 0.5 || v < -0.5 || v > self.height as f64 - 0.5 {
            return 0.0;
        }
        let ci = u.round().clamp(0.0, (self.width - 1) as f64) as usize;
        let ri = v.round().clamp(0.0, (self.height - 1) as f64) as usize;
        grid.get(ri * self.width + ci).copied().unwrap_or(0) as f32
    }
}

#[derive(Debug, Clone)]
pub struct DecodedCanopySample {
    pub lat: f64,
    pub lon: f64,
    pub overhead_m: f32,
    pub density_pct: f32,
    pub ring_center_deg: Vec<f32>,
    pub ring_best_12m_deg: Vec<f32>,
}

#[derive(Debug)]
pub struct ParkCanopyPack {
    pub park_id: String,
    pub source: String,
    pub samples: Vec<DecodedCanopySample>,
    /// Spatial hash grid (~450 m cells) for instant O(1) lookup from any trail vertex (including live OSM)
    cell_index: HashMap<(i32, i32), Vec<usize>>,
}

#[derive(Deserialize)]
struct RawCanopyPackJson {
    park_id: String,
    #[serde(default)]
    source: String,
    #[serde(default)]
    ring_enc_min_deg: Option<f32>,
    #[serde(default)]
    ring_enc_step_deg: Option<f32>,
    #[serde(default)]
    trails: Vec<RawCanopyTrailJson>,
}

#[derive(Deserialize)]
struct RawCanopyTrailJson {
    #[serde(default)]
    samples: Vec<RawCanopySampleJson>,
}

#[derive(Deserialize)]
struct RawCanopySampleJson {
    lat: f64,
    lon: f64,
    #[serde(default)]
    oh: f32,
    #[serde(default)]
    dn: f32,
    rc: String,
    rb: String,
}

#[derive(Debug, Clone)]
struct MetaCogHeader {
    url: String,
    little_endian: bool,
    width: usize,
    height: usize,
    compression: u64,
    predictor: u64,
    strip_off_loc: u64,
    strip_cnt_loc: u64,
    scale_x: f64,
    scale_y: f64,
    origin_x: f64,
    origin_y: f64,
}

static PARK_PACK_CACHE: OnceLock<Mutex<HashMap<String, Option<Arc<ParkCanopyPack>>>>> =
    OnceLock::new();
static META_HEADER_CACHE: OnceLock<Mutex<HashMap<String, MetaCogHeader>>> = OnceLock::new();
static PATCH_MEM_CACHE: OnceLock<Mutex<HashMap<String, Arc<ChmPatch>>>> = OnceLock::new();

pub fn meters_per_deg_lon(lat: f64) -> f64 {
    111_412.84 * lat.to_radians().cos().max(0.15)
}

pub fn latlon_to_mercator(lat: f64, lon: f64) -> (f64, f64) {
    let lat_c = lat.clamp(-85.0, 85.0);
    let lat_r = lat_c.to_radians();
    let mx = EARTH_RADIUS_MERC * lon.to_radians();
    let my = EARTH_RADIUS_MERC * (std::f64::consts::FRAC_PI_4 + lat_r * 0.5).tan().ln();
    (mx, my)
}

pub fn latlon_to_quadkey(lat: f64, lon: f64, zoom: u32) -> String {
    let lat_r = lat.clamp(-85.0511, 85.0511).to_radians();
    let n = (1u32 << zoom) as f64;
    let tx = (((lon + 180.0) / 360.0) * n).floor().clamp(0.0, n - 1.0) as u32;
    let ty = (((1.0 - lat_r.tan().asinh() / std::f64::consts::PI) * 0.5) * n)
        .floor()
        .clamp(0.0, n - 1.0) as u32;
    let mut out = String::with_capacity(zoom as usize);
    for i in (1..=zoom).rev() {
        let mask = 1u32 << (i - 1);
        let mut d = 0u8;
        if (tx & mask) != 0 {
            d += 1;
        }
        if (ty & mask) != 0 {
            d += 2;
        }
        out.push((b'0' + d) as char);
    }
    out
}

pub fn decode_base64_bytes(s: &str) -> Vec<u8> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for b in s.bytes() {
        if b == b'=' {
            break;
        }
        if let Some(v) = val(b) {
            buf = (buf << 6) | (v as u32);
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                out.push(((buf >> bits) & 0xFF) as u8);
            }
        }
    }
    out
}

pub fn decode_ring_b64(b64: &str, min_deg: f32, step_deg: f32) -> Vec<f32> {
    decode_base64_bytes(b64)
        .into_iter()
        .map(|q| min_deg + q as f32 * step_deg)
        .collect()
}

pub fn default_canopy_cache_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("PHOTOPLANNER_CANOPY_CACHE") {
        if !custom.trim().is_empty() {
            return PathBuf::from(custom);
        }
    }
    if let Some(p) = find_existing_repo_data_dir() {
        return p.join("canopy_cache");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".cache")
            .join("photoplanner")
            .join("canopy_cache");
    }
    PathBuf::from("data/canopy_cache")
}

fn find_existing_repo_data_dir() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("data"));
        candidates.push(cwd.join("../data"));
        candidates.push(cwd.join("../../data"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            // macOS .app bundle Contents/MacOS -> Contents/Resources/data
            candidates.push(dir.join("../Resources/data"));
            candidates.push(dir.join("data"));
            candidates.push(dir.join("../../../data"));
            candidates.push(dir.join("../../../../data"));
        }
    }
    // Compile-time fallback to workspace repo root during `cargo run` / `cargo test`
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    candidates.push(manifest_dir.join("../../../data"));

    candidates
        .into_iter()
        .find(|p| p.join("park_packs").is_dir())
}

pub fn detect_flagship_park_id(lat: f64, lon: f64) -> Option<&'static str> {
    // Bounding centers matching planner/trail_packs.py FLAGSHIP_PARKS
    const PARKS: [(&str, f64, f64, f64); 5] = [
        ("yosemite", 37.7456, -119.5332, 0.45),
        ("sf_coast", 37.5540, -122.4900, 0.42),
        ("zion", 37.2692, -112.9479, 0.35),
        ("grand_teton", 43.7412, -110.8024, 0.45),
        ("olympic", 47.9700, -123.5000, 0.70),
    ];
    for (id, clat, clon, rad) in PARKS {
        if (lat - clat).abs() <= rad && (lon - clon).abs() <= rad * 1.35 {
            return Some(id);
        }
    }
    None
}

impl ParkCanopyPack {
    fn cell_key(lat: f64, lon: f64) -> (i32, i32) {
        ((lat / 0.004).floor() as i32, (lon / 0.005).floor() as i32)
    }

    pub fn load_by_id(park_id: &str) -> Option<Arc<ParkCanopyPack>> {
        let pid = park_id.trim().to_ascii_lowercase();
        let cache = PARK_PACK_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(guard) = cache.lock() {
            if let Some(entry) = guard.get(&pid) {
                return entry.clone();
            }
        }

        let loaded = find_existing_repo_data_dir()
            .map(|d| d.join("park_packs").join(format!("{}_canopy.json", pid)))
            .filter(|p| p.is_file())
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|txt| serde_json::from_str::<RawCanopyPackJson>(&txt).ok())
            .map(|raw| {
                let min_deg = raw.ring_enc_min_deg.unwrap_or(RING_ENC_MIN_DEG);
                let step_deg = raw.ring_enc_step_deg.unwrap_or(RING_ENC_STEP_DEG);
                let mut samples = Vec::new();
                let mut cell_index: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
                for tr in raw.trails {
                    for s in tr.samples {
                        let rc = decode_ring_b64(&s.rc, min_deg, step_deg);
                        let rb = decode_ring_b64(&s.rb, min_deg, step_deg);
                        if rc.len() < 12 || rb.len() < 12 {
                            continue;
                        }
                        let idx = samples.len();
                        let ck = Self::cell_key(s.lat, s.lon);
                        cell_index.entry(ck).or_default().push(idx);
                        samples.push(DecodedCanopySample {
                            lat: s.lat,
                            lon: s.lon,
                            overhead_m: s.oh,
                            density_pct: s.dn,
                            ring_center_deg: rc,
                            ring_best_12m_deg: rb,
                        });
                    }
                }
                Arc::new(ParkCanopyPack {
                    park_id: raw.park_id,
                    source: if raw.source.is_empty() {
                        "usgs_3dep_lidar_2m+meta_wri_chm_1m".to_string()
                    } else {
                        raw.source
                    },
                    samples,
                    cell_index,
                })
            });

        if let Ok(mut guard) = cache.lock() {
            guard.insert(pid, loaded.clone());
        }
        loaded
    }

    pub fn load_for_coord(lat: f64, lon: f64) -> Option<Arc<ParkCanopyPack>> {
        detect_flagship_park_id(lat, lon).and_then(Self::load_by_id)
    }

    /// Finds the nearest pre-baked canopy sample within `max_dist_m` (default ~200 m).
    pub fn lookup_nearest(&self, lat: f64, lon: f64, max_dist_m: f64) -> Option<&DecodedCanopySample> {
        let (cx, cy) = Self::cell_key(lat, lon);
        let m_lon = meters_per_deg_lon(lat);
        let mut best_idx: Option<usize> = None;
        let mut best_d2 = max_dist_m * max_dist_m;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(idxs) = self.cell_index.get(&(cx + dx, cy + dy)) {
                    for &idx in idxs {
                        let s = &self.samples[idx];
                        let dn = (s.lat - lat) * M_PER_DEG_LAT;
                        let de = (s.lon - lon) * m_lon;
                        let d2 = dn * dn + de * de;
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_idx = Some(idx);
                        }
                    }
                }
            }
        }
        best_idx.map(|i| &self.samples[i])
    }

    /// Fast O(1) 3-state canopy classification for a trail vertex looking at `(target_lat, target_lon, target_elev_m)`.
    pub fn classify_vertex(
        &self,
        lat: f64,
        lon: f64,
        elev_m: f32,
        target_lat: f64,
        target_lon: f64,
        target_elev_m: f32,
    ) -> CanopyStatus {
        let Some(s) = self.lookup_nearest(lat, lon, 240.0) else {
            return CanopyStatus::Unknown;
        };
        let dn = (target_lat - lat) * M_PER_DEG_LAT;
        let de = (target_lon - lon) * meters_per_deg_lon(lat);
        let dist_m = de.hypot(dn).max(1.0);
        let az_deg = de.atan2(dn).to_degrees().rem_euclid(360.0) as f32;
        let curv_drop = (dist_m * dist_m) / (2.0 * R_EARTH_REFRACTED_M);
        let target_el_deg =
            (((target_elev_m as f64 - curv_drop) - (elev_m as f64 + 1.8)).atan2(dist_m))
                .to_degrees() as f32;

        let cls = classify_canopy_sightline(
            &s.ring_center_deg,
            &s.ring_best_12m_deg,
            s.overhead_m,
            az_deg,
            target_el_deg,
            s.density_pct,
            None,
            None,
        );
        cls.status
    }
}

fn http_range_get(url: &str, start: u64, end: u64, timeout_s: u64) -> Result<Vec<u8>> {
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(timeout_s))
        .build();
    let resp = agent
        .get(url)
        .set("Range", &format!("bytes={}-{}", start, end))
        .set("User-Agent", "PhotoPlanner-Desktop/1.0 CanopyEngine")
        .call()
        .map_err(|e| anyhow!("HTTP Range GET failed for {}: {}", url, e))?;
    let mut buf = Vec::with_capacity((end.saturating_sub(start) + 1) as usize);
    resp.into_reader().read_to_end(&mut buf)?;
    Ok(buf)
}

fn read_u16(b: &[u8], off: usize, le: bool) -> u16 {
    let arr = [b[off], b[off + 1]];
    if le {
        u16::from_le_bytes(arr)
    } else {
        u16::from_be_bytes(arr)
    }
}

fn read_u64(b: &[u8], off: usize, le: bool) -> u64 {
    let arr: [u8; 8] = b[off..off + 8].try_into().unwrap_or([0; 8]);
    if le {
        u64::from_le_bytes(arr)
    } else {
        u64::from_be_bytes(arr)
    }
}

fn read_f64(b: &[u8], off: usize, le: bool) -> f64 {
    let arr: [u8; 8] = b[off..off + 8].try_into().unwrap_or([0; 8]);
    if le {
        f64::from_le_bytes(arr)
    } else {
        f64::from_be_bytes(arr)
    }
}

fn load_meta_cog_header(quadkey: &str) -> Result<MetaCogHeader> {
    let cache = META_HEADER_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(g) = cache.lock() {
        if let Some(h) = g.get(quadkey) {
            return Ok(h.clone());
        }
    }
    let url = format!("{}/{}.tif", META_CHM_V1_BASE, quadkey);
    let hdr = http_range_get(&url, 0, 1023, 8)?;
    if hdr.len() < 24 || (&hdr[0..2] != b"II" && &hdr[0..2] != b"MM") {
        return Err(anyhow!("Invalid Meta CHM BigTIFF header for {}", quadkey));
    }
    let le = &hdr[0..2] == b"II";
    let magic = read_u16(&hdr, 2, le);
    if magic != 43 {
        return Err(anyhow!("Expected BigTIFF (43), got {}", magic));
    }
    let ifd_off = read_u64(&hdr, 8, le) as usize;
    let n_tags = read_u64(&hdr, ifd_off, le) as usize;
    let mut tags: HashMap<u16, u64> = HashMap::new();
    for i in 0..n_tags {
        let off = ifd_off + 8 + i * 20;
        if off + 20 > hdr.len() {
            break;
        }
        let tag = read_u16(&hdr, off, le);
        let val = read_u64(&hdr, off + 12, le);
        tags.insert(tag, val);
    }

    let width = *tags.get(&256).ok_or_else(|| anyhow!("Missing tag 256"))? as usize;
    let height = *tags.get(&257).ok_or_else(|| anyhow!("Missing tag 257"))? as usize;
    let compression = *tags.get(&259).unwrap_or(&1);
    let predictor = *tags.get(&317).unwrap_or(&1);
    let strip_off_loc = *tags.get(&273).ok_or_else(|| anyhow!("Missing tag 273"))?;
    let strip_cnt_loc = *tags.get(&279).ok_or_else(|| anyhow!("Missing tag 279"))?;
    let scale_loc = *tags.get(&33550).ok_or_else(|| anyhow!("Missing tag 33550"))?;
    let tie_loc = *tags.get(&33922).ok_or_else(|| anyhow!("Missing tag 33922"))?;

    let lo = scale_loc.min(tie_loc);
    let hi = (scale_loc + 24).max(tie_loc + 48) - 1;
    let mb = http_range_get(&url, lo, hi, 8)?;
    let s_off = (scale_loc - lo) as usize;
    let t_off = (tie_loc - lo) as usize;
    let scale_x = read_f64(&mb, s_off, le);
    let scale_y = read_f64(&mb, s_off + 8, le);
    let origin_x = read_f64(&mb, t_off + 24, le);
    let origin_y = read_f64(&mb, t_off + 32, le);

    let info = MetaCogHeader {
        url,
        little_endian: le,
        width,
        height,
        compression,
        predictor,
        strip_off_loc,
        strip_cnt_loc,
        scale_x,
        scale_y,
        origin_x,
        origin_y,
    };
    if let Ok(mut g) = cache.lock() {
        g.insert(quadkey.to_string(), info.clone());
    }
    Ok(info)
}

fn write_patch_disk_cache(path: &Path, patch: &ChmPatch) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut out = Vec::with_capacity(48 + patch.chm.len());
    out.extend_from_slice(b"PPCHM1\0\0");
    out.extend_from_slice(&(patch.width as u32).to_le_bytes());
    out.extend_from_slice(&(patch.height as u32).to_le_bytes());
    out.extend_from_slice(&patch.min_mx.to_le_bytes());
    out.extend_from_slice(&patch.max_mx.to_le_bytes());
    out.extend_from_slice(&patch.min_my.to_le_bytes());
    out.extend_from_slice(&patch.max_my.to_le_bytes());
    out.extend_from_slice(&patch.chm);
    let _ = std::fs::write(path, out);
}

fn read_patch_disk_cache(path: &Path) -> Option<ChmPatch> {
    let b = std::fs::read(path).ok()?;
    if b.len() < 48 || &b[0..8] != b"PPCHM1\0\0" {
        return None;
    }
    let width = u32::from_le_bytes(b[8..12].try_into().ok()?) as usize;
    let height = u32::from_le_bytes(b[12..16].try_into().ok()?) as usize;
    let min_mx = f64::from_le_bytes(b[16..24].try_into().ok()?);
    let max_mx = f64::from_le_bytes(b[24..32].try_into().ok()?);
    let min_my = f64::from_le_bytes(b[32..40].try_into().ok()?);
    let max_my = f64::from_le_bytes(b[40..48].try_into().ok()?);
    if b.len() < 48 + width * height {
        return None;
    }
    Some(ChmPatch {
        width,
        height,
        chm: b[48..48 + width * height].to_vec(),
        density: None,
        min_mx,
        max_mx,
        min_my,
        max_my,
        source: "meta_wri_chm_1m".to_string(),
    })
}

/// Tier 2: Streams a ~2 m canopy height patch centered on `(lat, lon)` from Meta/WRI 1 m Global CHMv1.
pub fn fetch_meta_chm_patch(lat: f64, lon: f64, half_m: f64, step_px: usize) -> Result<Arc<ChmPatch>> {
    let snap_lat = (lat / 0.0012).round() * 0.0012;
    let snap_lon = (lon / 0.0014).round() * 0.0014;
    let key = format!("meta_v1_{:.4}_{:.4}_{}_{}", snap_lat, snap_lon, half_m as i32, step_px);

    let mem_cache = PATCH_MEM_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(g) = mem_cache.lock() {
        if let Some(hit) = g.get(&key) {
            return Ok(Arc::clone(hit));
        }
    }

    let disk_path = default_canopy_cache_dir().join(format!("{}.chm", key));
    if let Some(p) = read_patch_disk_cache(&disk_path) {
        let arc = Arc::new(p);
        if let Ok(mut g) = mem_cache.lock() {
            if g.len() > 128 {
                g.clear();
            }
            g.insert(key, Arc::clone(&arc));
        }
        return Ok(arc);
    }

    let qk = latlon_to_quadkey(snap_lat, snap_lon, 9);
    let info = load_meta_cog_header(&qk)?;
    let (mx, my) = latlon_to_mercator(snap_lat, snap_lon);
    let cos_lat = snap_lat.to_radians().cos().max(0.2);
    let merc_half = (half_m + 130.0) / cos_lat;

    let c0 = ((mx - merc_half - info.origin_x) / info.scale_x)
        .floor()
        .clamp(0.0, (info.width - 1) as f64) as usize;
    let c1 = ((mx + merc_half - info.origin_x) / info.scale_x)
        .ceil()
        .clamp(0.0, (info.width - 1) as f64) as usize;
    let r0 = ((info.origin_y - (my + merc_half)) / info.scale_y)
        .floor()
        .clamp(0.0, (info.height - 1) as f64) as usize;
    let r1 = ((info.origin_y - (my - merc_half)) / info.scale_y)
        .ceil()
        .clamp(0.0, (info.height - 1) as f64) as usize;
    if c1 <= c0 || r1 <= r0 {
        return Err(anyhow!("Patch outside Meta CHM quadkey {}", qk));
    }

    let nrows = r1 - r0 + 1;
    let cnt_bytes = http_range_get(
        &info.url,
        info.strip_cnt_loc + (r0 as u64) * 8,
        info.strip_cnt_loc + ((r1 + 1) as u64) * 8 - 1,
        10,
    )?;
    let off_bytes = http_range_get(
        &info.url,
        info.strip_off_loc + (r0 as u64) * 8,
        info.strip_off_loc + ((r1 + 1) as u64) * 8 - 1,
        10,
    )?;

    let mut cnts = Vec::with_capacity(nrows);
    let mut offs = Vec::with_capacity(nrows);
    for i in 0..nrows {
        cnts.push(read_u64(&cnt_bytes, i * 8, info.little_endian));
        offs.push(read_u64(&off_bytes, i * 8, info.little_endian));
    }

    let b_start = *offs.iter().min().unwrap_or(&0);
    let b_end = offs
        .iter()
        .zip(cnts.iter())
        .map(|(&o, &c)| o + c)
        .max()
        .unwrap_or(b_start + 1)
        - 1;
    let blob = http_range_get(&info.url, b_start, b_end, 14)?;

    let step = step_px.max(1);
    let out_w = (c1 - c0) / step + 1;
    let out_h = (nrows - 1) / step + 1;
    let mut chm = Vec::with_capacity(out_w * out_h);

    for i in (0..nrows).step_by(step) {
        let o = (offs[i] - b_start) as usize;
        let c = cnts[i] as usize;
        let slice = blob.get(o..o + c).ok_or_else(|| anyhow!("Truncated CHM strip"))?;
        let mut row_buf = if info.compression == 8 {
            let mut dec = ZlibDecoder::new(slice);
            let mut v = Vec::with_capacity(info.width);
            dec.read_to_end(&mut v)?;
            v
        } else {
            slice.to_vec()
        };
        if info.predictor == 2 {
            let mut acc = 0u8;
            for px in row_buf.iter_mut() {
                acc = acc.wrapping_add(*px);
                *px = acc;
            }
        }
        for col in (c0..=c1).step_by(step) {
            let v = row_buf.get(col).copied().unwrap_or(0);
            chm.push(if v >= 240 { 0 } else { v });
        }
    }

    let patch = ChmPatch {
        width: out_w,
        height: out_h,
        chm,
        density: None,
        min_mx: info.origin_x + (c0 as f64) * info.scale_x,
        max_mx: info.origin_x + ((c0 + (out_w - 1) * step) as f64) * info.scale_x,
        min_my: info.origin_y - ((r0 + (out_h - 1) * step) as f64) * info.scale_y,
        max_my: info.origin_y - (r0 as f64) * info.scale_y,
        source: "meta_wri_chm_1m".to_string(),
    };
    write_patch_disk_cache(&disk_path, &patch);

    let arc = Arc::new(patch);
    if let Ok(mut g) = mem_cache.lock() {
        if g.len() > 128 {
            g.clear();
        }
        g.insert(key, Arc::clone(&arc));
    }
    Ok(arc)
}

/// Tier 3: Resilient US public-domain USFS NLCD 30 m Tree Canopy Cover fallback.
pub fn fetch_usfs_nlcd_tcc_patch(lat: f64, lon: f64, half_m: f64) -> Result<Arc<ChmPatch>> {
    let m_lon = meters_per_deg_lon(lat);
    let dlat = (half_m + 60.0) / M_PER_DEG_LAT;
    let dlon = (half_m + 60.0) / m_lon;
    let min_lat = lat - dlat;
    let max_lat = lat + dlat;
    let min_lon = lon - dlon;
    let max_lon = lon + dlon;

    let url = format!(
        "{}?bbox={:.6},{:.6},{:.6},{:.6}&bboxSR=4326&imageSR=4326&size=32,32&format=png&f=image",
        USFS_NLCD_TCC_EXPORT, min_lon, min_lat, max_lon, max_lat
    );
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(7))
        .build();
    let resp = agent
        .get(&url)
        .set("User-Agent", "PhotoPlanner-Desktop/1.0 CanopyEngine")
        .call()?;
    let mut bytes = Vec::new();
    resp.into_reader().read_to_end(&mut bytes)?;
    let img = image::load_from_memory(&bytes)?.to_luma8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut chm = Vec::with_capacity(w * h);
    let mut dens = Vec::with_capacity(w * h);
    for px in img.pixels() {
        let tcc = if px.0[0] <= 100 { px.0[0] as f32 } else { 0.0 };
        let est_h = if tcc < 12.0 {
            0.0
        } else {
            ((tcc - 8.0) * 0.34).clamp(3.0, 28.0)
        };
        chm.push(est_h.round() as u8);
        dens.push(tcc.round().clamp(0.0, 100.0) as u8);
    }
    let (min_mx, min_my) = latlon_to_mercator(min_lat, min_lon);
    let (max_mx, max_my) = latlon_to_mercator(max_lat, max_lon);
    Ok(Arc::new(ChmPatch {
        width: w,
        height: h,
        chm,
        density: Some(dens),
        min_mx,
        max_mx,
        min_my,
        max_my,
        source: "usfs_nlcd_tcc_30m".to_string(),
    }))
}

pub fn interp_ring_deg(ring: &[f32], az_deg: f32) -> f32 {
    if ring.is_empty() {
        return -25.0;
    }
    let n = ring.len();
    let pos = (az_deg.rem_euclid(360.0) / 360.0) * n as f32;
    let i0 = (pos.floor() as usize) % n;
    let i1 = (i0 + 1) % n;
    let f = pos - pos.floor();
    ring[i0] * (1.0 - f) + ring[i1] * f
}

/// Core slope-aware directional `4–195 m` CHM raycast (`±4°` fan) + balanced `12 m` lateral scout buffer.
#[allow(clippy::too_many_arguments)]
pub fn compute_canopy_horizon_ring<F>(
    lat: f64,
    lon: f64,
    patch: &ChmPatch,
    elev_fn: F,
    num_bins: usize,
    eye_height_m: f32,
    scout_buffer_m: f64,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, f32, f32)
where
    F: Fn(f64, f64) -> f32,
{
    let cos_lat = lat.to_radians().cos().max(0.2);
    let merc_per_m = 1.0 / cos_lat;
    let m_lon = meters_per_deg_lon(lat);
    let (mx0, my0) = latlon_to_mercator(lat, lon);
    let min_tree_h = 2.5_f32;

    let mut offsets: Vec<(f64, f64)> = vec![(0.0, 0.0)];
    if scout_buffer_m > 0.5 {
        let r_in = scout_buffer_m * 0.5;
        for k in 0..4 {
            let a = (k as f64 * 90.0).to_radians();
            offsets.push((r_in * a.sin(), r_in * a.cos()));
        }
        for k in 0..4 {
            let a = (k as f64 * 90.0 + 45.0).to_radians();
            offsets.push((scout_buffer_m * a.sin(), scout_buffer_m * a.cos()));
        }
    }

    const DISTS: [f64; 13] = [
        4.0, 7.0, 11.0, 16.0, 22.0, 30.0, 40.0, 54.0, 72.0, 96.0, 126.0, 160.0, 195.0,
    ];
    const FAN_OFFSETS: [f64; 3] = [-4.0, 0.0, 4.0];

    // Overhead canopy & local cover density within 13 m
    const OH_OFFS: [(f64, f64); 13] = [
        (0.0, 0.0),
        (4.0, 0.0),
        (-4.0, 0.0),
        (0.0, 4.0),
        (0.0, -4.0),
        (8.0, 8.0),
        (-8.0, 8.0),
        (8.0, -8.0),
        (-8.0, -8.0),
        (13.0, 0.0),
        (-13.0, 0.0),
        (0.0, 13.0),
        (0.0, -13.0),
    ];
    let mut oh_vals: Vec<f32> = OH_OFFS
        .iter()
        .map(|&(oe, on)| patch.sample_chm(mx0 + oe * merc_per_m, my0 + on * merc_per_m))
        .collect();
    let mut inner5 = oh_vals[..5].to_vec();
    inner5.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let overhead_m = inner5[3]; // 75th percentile of inner 5 points

    let density_pct = if patch.density.is_some() {
        let sum: f32 = OH_OFFS
            .iter()
            .map(|&(oe, on)| {
                patch
                    .sample_density(mx0 + oe * merc_per_m, my0 + on * merc_per_m)
                    .unwrap_or(0.0)
            })
            .sum();
        (sum / OH_OFFS.len() as f32).clamp(0.0, 100.0)
    } else {
        let hits = oh_vals.iter().filter(|&&h| h >= min_tree_h).count();
        (hits as f32 / oh_vals.len() as f32) * 100.0
    };
    oh_vals.clear();

    let mut ring_center = vec![-25.0_f32; num_bins];
    let mut ring_best = vec![85.0_f32; num_bins];
    let mut fg_max_m = vec![0.0_f32; num_bins];

    for (idx_off, &(oe, on)) in offsets.iter().enumerate() {
        let lat_o = lat + on / M_PER_DEG_LAT;
        let lon_o = lon + oe / m_lon;
        let mx_o = mx0 + oe * merc_per_m;
        let my_o = my0 + on * merc_per_m;
        let z_cam = elev_fn(lat_o, lon_o) + eye_height_m;

        for b in 0..num_bins {
            let az_center = (b as f64) * (360.0 / num_bins as f64);
            let mut fan_max = [-25.0_f32; 3];
            let mut bin_fg_h = 0.0_f32;

            for (fi, &fo) in FAN_OFFSETS.iter().enumerate() {
                let az_rad = (az_center + fo).rem_euclid(360.0).to_radians();
                let s_az = az_rad.sin();
                let c_az = az_rad.cos();
                let mut ray_max = -25.0_f32;

                for (di, &d) in DISTS.iter().enumerate() {
                    let de = s_az * d;
                    let dn = c_az * d;
                    let ch = patch.sample_chm(mx_o + de * merc_per_m, my_o + dn * merc_per_m);
                    if idx_off == 0 && di < 11 && ch > bin_fg_h {
                        bin_fg_h = ch;
                    }
                    if ch >= min_tree_h {
                        let z_gnd = elev_fn(lat_o + dn / M_PER_DEG_LAT, lon_o + de / m_lon);
                        let el = (((z_gnd + ch - z_cam) as f64).atan2(d)).to_degrees() as f32;
                        if el > ray_max {
                            ray_max = el;
                        }
                    }
                }
                fan_max[fi] = ray_max;
            }
            fan_max.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let bin_el = fan_max[1].clamp(-25.0, 80.0); // median of ±4° fan
            if idx_off == 0 {
                ring_center[b] = bin_el;
                fg_max_m[b] = bin_fg_h;
            }
            if bin_el < ring_best[b] {
                ring_best[b] = bin_el;
            }
        }
    }

    (ring_center, ring_best, fg_max_m, overhead_m, density_pct)
}

#[derive(Debug, Clone)]
pub struct CanopyClassification {
    pub status: CanopyStatus,
    pub label: String,
    pub detail: String,
    pub overhead_canopy_m: f32,
    pub foreground_max_canopy_m: f32,
    pub density_pct: f32,
    pub canopy_elev_center_deg: f32,
    pub canopy_elev_best_12m_deg: f32,
    pub canopy_clearance_deg: f32,
    pub best_12m_clearance_deg: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn classify_canopy_sightline(
    ring_center_deg: &[f32],
    ring_best_12m_deg: &[f32],
    overhead_canopy_m: f32,
    target_az_deg: f32,
    target_el_deg: f32,
    density_pct: f32,
    fg_max_canopy_m: Option<&[f32]>,
    subject_name: Option<&str>,
) -> CanopyClassification {
    let el_c = interp_ring_deg(ring_center_deg, target_az_deg);
    let el_b = interp_ring_deg(ring_best_12m_deg, target_az_deg);
    let fg_h = fg_max_canopy_m
        .map(|g| interp_ring_deg(g, target_az_deg))
        .unwrap_or(overhead_canopy_m)
        .max(overhead_canopy_m);
    let clr_c = target_el_deg - el_c;
    let clr_b = target_el_deg - el_b;
    let subj_txt = subject_name
        .filter(|s| !s.trim().is_empty())
        .map(|s| format!(" toward {}", s))
        .unwrap_or_default();

    let (status, detail) =
        if el_c <= -15.0 || (clr_c >= 0.8 && (overhead_canopy_m < 8.0 || clr_c >= 4.0)) {
            let d = if overhead_canopy_m < 3.0 && fg_h < 4.0 {
                format!("Bare terrain / open meadow{}", subj_txt)
            } else {
                format!(
                    "Sightline clears foreground canopy (+{:.0}° clearance){}",
                    clr_c.max(0.0),
                    subj_txt
                )
            };
            (CanopyStatus::Open, d)
        } else if clr_b >= -2.5 || clr_c >= -4.5 || (density_pct < 38.0 && clr_c >= -12.0) {
            let d = if clr_b >= 0.0 && clr_c < 0.0 {
                format!("Likely gap within ±40 ft along trail (~{:.0} m nearby trees)", fg_h)
            } else if density_pct < 38.0 {
                format!(
                    "Sparse forest ({:.0}% cover) — scout for trunk-level gap",
                    density_pct
                )
            } else {
                format!("Trees border sightline (~{:.0} m canopy) — scout ±40 ft", fg_h)
            };
            (CanopyStatus::Partial, d)
        } else {
            let above = (-clr_c).max(1.0);
            let d = format!(
                "~{:.0} m foreground canopy rises {:.0}° above sightline{}",
                fg_h.max(6.0),
                above,
                subj_txt
            );
            (CanopyStatus::Occluded, d)
        };

    CanopyClassification {
        status,
        label: status.label().to_string(),
        detail,
        overhead_canopy_m,
        foreground_max_canopy_m: fg_h,
        density_pct,
        canopy_elev_center_deg: el_c,
        canopy_elev_best_12m_deg: el_b,
        canopy_clearance_deg: clr_c,
        best_12m_clearance_deg: clr_b,
    }
}

/// Full 3-tier Canopy Waterfall evaluation for the Desktop Viewfinder (Fullscreen & Live GPU PiP)
/// and Spot Inspector, using `TerrainSceneData` bare-earth elevation for exact slope clearance.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_canopy_horizon_for_scene(
    lat: f64,
    lon: f64,
    scene: &TerrainSceneData,
    target_lat: f64,
    target_lon: f64,
    target_elev_m: f32,
    target_name: Option<&str>,
) -> CanopyHorizonReport {
    let m_lon_origin = meters_per_deg_lon(scene.origin_lat).max(100.0);
    let elev_fn = |la: f64, lo: f64| -> f32 {
        let east = (lo - scene.origin_lon) * m_lon_origin;
        let north = (la - scene.origin_lat) * M_PER_DEG_LAT;
        scene.sample_elev_m(east, north)
    };

    let dn = (target_lat - lat) * M_PER_DEG_LAT;
    let de = (target_lon - lon) * meters_per_deg_lon(lat);
    let dist_m = de.hypot(dn).max(1.0);
    let target_az_deg = de.atan2(dn).to_degrees().rem_euclid(360.0) as f32;
    let cam_z = elev_fn(lat, lon) + 1.8;
    let curv_drop = (dist_m * dist_m) / (2.0 * R_EARTH_REFRACTED_M);
    let target_el_deg =
        (((target_elev_m as f64 - curv_drop) - cam_z as f64).atan2(dist_m)).to_degrees() as f32;

    // 1. Try Tier 2 (1 m Meta/WRI Global CHM COG byte-range, cached locally on disk) for full 72-bin viewfinder detail
    let live_patch = fetch_meta_chm_patch(lat, lon, 220.0, 2)
        .or_else(|_| fetch_usfs_nlcd_tcc_patch(lat, lon, 220.0))
        .ok();

    let (ring_c, ring_b, fg_max_opt, oh_m, dens_pct, source_lbl) = if let Some(patch) = live_patch {
        let (rc, rb, fg, oh, dn_pct) =
            compute_canopy_horizon_ring(lat, lon, &patch, &elev_fn, 72, 1.8, 12.0);
        let src = if patch.source.contains("nlcd") {
            "NLCD 30m".to_string()
        } else {
            "CHM 1m".to_string()
        };
        (rc, rb, Some(fg), oh, dn_pct, src)
    } else if let Some(pack) = ParkCanopyPack::load_for_coord(lat, lon) {
        if let Some(s) = pack.lookup_nearest(lat, lon, 260.0) {
            let rc: Vec<f32> = (0..72)
                .map(|b| interp_ring_deg(&s.ring_center_deg, b as f32 * 5.0))
                .collect();
            let rb: Vec<f32> = (0..72)
                .map(|b| interp_ring_deg(&s.ring_best_12m_deg, b as f32 * 5.0))
                .collect();
            let src = if pack.source.contains("3dep_lidar") {
                "3DEP LiDAR 2m".to_string()
            } else {
                "CHM 1m".to_string()
            };
            (rc, rb, None, s.overhead_m, s.density_pct, src)
        } else {
            (
                vec![-25.0; 72],
                vec![-25.0; 72],
                None,
                0.0,
                0.0,
                "Unavailable".to_string(),
            )
        }
    } else {
        (
            vec![-25.0; 72],
            vec![-25.0; 72],
            None,
            0.0,
            0.0,
            "Unavailable".to_string(),
        )
    };

    // Upgrade source label if a Tier 1 3DEP LiDAR park pack also covers this exact spot
    let mut final_source = source_lbl;
    if let Some(pack) = ParkCanopyPack::load_for_coord(lat, lon) {
        if pack.source.contains("3dep_lidar") && pack.lookup_nearest(lat, lon, 140.0).is_some() {
            final_source = "3DEP LiDAR 2m".to_string();
        }
    }

    let cls = classify_canopy_sightline(
        &ring_c,
        &ring_b,
        oh_m,
        target_az_deg,
        target_el_deg,
        dens_pct,
        fg_max_opt.as_deref(),
        target_name,
    );

    CanopyHorizonReport {
        lat,
        lon,
        status: cls.status,
        label: cls.label,
        detail: cls.detail,
        source: final_source,
        overhead_canopy_m: cls.overhead_canopy_m,
        foreground_max_canopy_m: cls.foreground_max_canopy_m,
        density_pct: cls.density_pct,
        canopy_elev_center_deg: cls.canopy_elev_center_deg,
        canopy_elev_best_12m_deg: cls.canopy_elev_best_12m_deg,
        canopy_clearance_deg: cls.canopy_clearance_deg,
        best_12m_clearance_deg: cls.best_12m_clearance_deg,
        target_az_deg,
        target_el_deg,
        ring_center_deg: ring_c,
        ring_best_12m_deg: ring_b,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_patch(lat: f64, lon: f64, chm: Vec<u8>, side: usize) -> ChmPatch {
        let cos_lat = lat.to_radians().cos().max(0.2);
        let (mx0, my0) = latlon_to_mercator(lat, lon);
        let mh = 220.0 / cos_lat;
        ChmPatch {
            width: side,
            height: side,
            chm,
            density: None,
            min_mx: mx0 - mh,
            max_mx: mx0 + mh,
            min_my: my0 - mh,
            max_my: my0 + mh,
            source: "synthetic".to_string(),
        }
    }

    #[test]
    fn test_quadkey_matches_known_parks() {
        assert_eq!(latlon_to_quadkey(37.7456, -119.5332, 9), "023010303");
        assert_eq!(latlon_to_quadkey(37.5600, -122.5100, 9), "023010221");
    }

    #[test]
    fn test_steep_downhill_dropoff_stays_open() {
        let lat = 37.7305;
        let lon = -119.5736;
        let side = 221usize;
        let mut chm = vec![0u8; side * side];
        for r in 0..88 {
            for c in 0..side {
                chm[r * side + c] = 25;
            }
        }
        let patch = synthetic_patch(lat, lon, chm, side);
        let elev_fn = |la: f64, _lo: f64| -> f32 {
            let dn = (la - lat) * M_PER_DEG_LAT;
            2000.0 - (dn * 0.75) as f32
        };
        let (rc, rb, fg, oh, dn_pct) =
            compute_canopy_horizon_ring(lat, lon, &patch, elev_fn, 36, 1.8, 12.0);
        let cls = classify_canopy_sightline(&rc, &rb, oh, 0.0, 1.0, dn_pct, Some(&fg), None);
        assert_eq!(cls.status, CanopyStatus::Open);
    }

    #[test]
    fn test_dense_timber_occluded_and_12m_gap_partial() {
        let lat = 37.4365;
        let lon = -122.3450;
        let side = 221usize;
        let dense = synthetic_patch(lat, lon, vec![28u8; side * side], side);
        let flat = |_: f64, _: f64| -> f32 { 500.0 };
        let (rc, rb, fg, oh, dn_pct) =
            compute_canopy_horizon_ring(lat, lon, &dense, flat, 36, 1.8, 12.0);
        let cls_occ = classify_canopy_sightline(&rc, &rb, oh, 0.0, 3.0, dn_pct, Some(&fg), None);
        assert_eq!(cls_occ.status, CanopyStatus::Occluded);

        // Open granite clearing 6 m east of centerline -> Partial Tree Window!
        let mut split = vec![0u8; side * side];
        for r in 0..side {
            for c in 0..113 {
                split[r * side + c] = 22;
            }
        }
        let split_patch = synthetic_patch(lat, lon, split, side);
        let (rc2, rb2, fg2, oh2, dn2) =
            compute_canopy_horizon_ring(lat, lon, &split_patch, flat, 36, 1.8, 12.0);
        let cls_part =
            classify_canopy_sightline(&rc2, &rb2, oh2, 0.0, 3.0, dn2, Some(&fg2), None);
        assert_eq!(cls_part.status, CanopyStatus::Partial);
    }

    #[test]
    fn test_prebaked_park_packs_load_in_rust() {
        for pid in ["yosemite", "sf_coast", "zion", "grand_teton", "olympic"] {
            let pack = ParkCanopyPack::load_by_id(pid)
                .unwrap_or_else(|| panic!("Expected pre-baked canopy pack for {}", pid));
            assert!(pack.samples.len() > 1000, "park {} too few samples", pid);
        }
    }
}
