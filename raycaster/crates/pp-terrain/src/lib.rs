use anyhow::{Context, Result};
use byteorder::{BigEndian, LittleEndian, ReadBytesExt};
use flate2::read::GzDecoder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Mean WGS84 Earth radius in meters.
pub const EARTH_RADIUS_M: f64 = 6_371_008.8;

/// Combined Earth curvature and standard atmospheric refraction coefficient (k ≈ 0.14):
/// Δz(d) = d² / (2 * R_earth) * (1 - k) ≈ 6.75e-8 * d² (in meters)
pub const CURVATURE_REFRACTION_FACTOR: f64 = 6.75e-8;

/// Metres per degree of latitude (approximate WGS84 meridional scale)
pub const METERS_PER_DEG_LAT: f64 = 111_132.92;

#[inline]
pub fn meters_per_deg_lon(lat_deg: f64) -> f64 {
    111_412.84 * lat_deg.to_radians().cos()
}

/// Effective vertical drop (in meters) of distant terrain due to Earth curvature minus standard atmospheric refraction.
#[inline]
pub fn earth_curvature_refraction_drop_m(distance_m: f64) -> f64 {
    CURVATURE_REFRACTION_FACTOR * distance_m * distance_m
}

/// Effective vertical drop (in meters) of distant terrain using a state-dependent refraction coefficient `k`
/// (`k ≈ 0.13` standard atmosphere; `k ≈ 0.22–0.45` across strong nocturnal/marine thermal inversions).
#[inline]
pub fn earth_curvature_refraction_drop_custom_m(distance_m: f64, refraction_k: f64) -> f64 {
    let k = refraction_k.clamp(-0.05, 0.82);
    (distance_m * distance_m) * (1.0 - k) / (2.0 * EARTH_RADIUS_M)
}

/// Core trait abstracting bare-earth or surface elevation models.
pub trait ElevationSurface: Send + Sync {
    /// Returns elevation in meters at `(lat_deg, lon_deg)`.
    fn elevation_m(&self, lat_deg: f64, lon_deg: f64) -> f64;

    /// Computes local surface unit normal `[nx_east, ny_north, nz_up]` using finite differences at `step_m`.
    fn surface_normal(&self, lat_deg: f64, lon_deg: f64, step_m: f64) -> [f64; 3] {
        let dlat = step_m / METERS_PER_DEG_LAT;
        let dlon = step_m / meters_per_deg_lon(lat_deg).max(1.0);

        let z_e = self.elevation_m(lat_deg, lon_deg + dlon);
        let z_w = self.elevation_m(lat_deg, lon_deg - dlon);
        let z_n = self.elevation_m(lat_deg + dlat, lon_deg);
        let z_s = self.elevation_m(lat_deg - dlat, lon_deg);

        let dz_dx = (z_e - z_w) / (2.0 * step_m);
        let dz_dy = (z_n - z_s) / (2.0 * step_m);

        let nx = -dz_dx;
        let ny = -dz_dy;
        let nz = 1.0;
        let norm = (nx * nx + ny * ny + nz * nz).sqrt();
        [nx / norm, ny / norm, nz / norm]
    }
}

/// Represents a loaded binary SRTM `.hgt` / `.hgt.gz` tile (SRTM1 3601x3601, SRTM3 1201x1201, or compact ocean tile).
///
/// Elevations are stored as signed 16-bit integer meters (`i16`, range `-32768..32767 m`),
/// matching native SRTM precision while cutting per-tile RAM usage by 50% (26 MB vs 52 MB for SRTM1).
#[derive(Debug, Clone)]
pub struct SrtmTile {
    pub tile_name: String,
    pub lat_floor: i32,
    pub lon_floor: i32,
    /// Number of intervals per degree (1200 for SRTM3, 3600 for SRTM1, or 4 for open-ocean sea-level tile)
    pub samples: usize,
    /// Row-major grid of `(samples + 1) * (samples + 1)` heights in integer meters (`i16`)
    pub data: Vec<i16>,
}

impl SrtmTile {
    /// Returns true if this is a lightweight sea-level ocean tile (`samples <= 4`, ~50 bytes).
    #[inline]
    pub fn is_ocean_tile(&self) -> bool {
        self.samples <= 4
    }

    /// Compact sea-level (`0 m`) representation for open-ocean 1°x1° cells (works seamlessly on CPU and Metal GPU).
    pub fn ocean_tile(lat_floor: i32, lon_floor: i32) -> Self {
        let samples = 4usize;
        let side = samples + 1;
        Self {
            tile_name: SrtmCache::tile_name(lat_floor, lon_floor),
            lat_floor,
            lon_floor,
            samples,
            data: vec![0_i16; side * side],
        }
    }

    pub fn load_from_path(path: &Path, lat_floor: i32, lon_floor: i32) -> Result<Self> {
        let raw_bytes = std::fs::read(path)
            .with_context(|| format!("Failed to read HGT tile at {}", path.display()))?;
        let tile_name = SrtmCache::tile_name(lat_floor, lon_floor);
        Self::load_from_bytes(&raw_bytes, tile_name, lat_floor, lon_floor)
    }

    pub fn load_from_bytes(
        raw_bytes: &[u8],
        tile_name: String,
        lat_floor: i32,
        lon_floor: i32,
    ) -> Result<Self> {
        let decompressed: Vec<u8>;
        let bytes: &[u8] = if raw_bytes.len() >= 2 && raw_bytes[0] == 0x1f && raw_bytes[1] == 0x8b {
            let mut decoder = GzDecoder::new(raw_bytes);
            let mut out = Vec::with_capacity(3601 * 3601 * 2);
            decoder
                .read_to_end(&mut out)
                .with_context(|| format!("Failed to gunzip HGT tile {}", tile_name))?;
            decompressed = out;
            &decompressed
        } else {
            raw_bytes
        };

        let samples = if bytes.len() == 3601 * 3601 * 2 {
            3600
        } else if bytes.len() == 1201 * 1201 * 2 {
            1200
        } else {
            anyhow::bail!(
                "Unexpected HGT payload size for {}: {} bytes",
                tile_name,
                bytes.len()
            );
        };

        let side = samples + 1;
        let n_cells = side * side;
        let mut data = Vec::with_capacity(n_cells);
        let mut cursor = Cursor::new(bytes);
        for _ in 0..n_cells {
            data.push(cursor.read_i16::<BigEndian>()?);
        }

        // Repair SRTM void values (-32768) in-place via iterative wavefront flood-fill
        // so large sheer-cliff radar shadow voids (e.g., Half Dome, El Capitan, Glacier Point) are smoothly
        // reconstructed from their surrounding rim elevations instead of becoming sinkholes.
        let mut void_indices = Vec::new();
        let mut valid_sum = 0.0_f64;
        let mut valid_count = 0usize;

        for (idx, &v) in data.iter().enumerate() {
            if v != -32768 {
                valid_sum += v as f64;
                valid_count += 1;
            } else {
                void_indices.push(idx);
            }
        }

        // Iteratively fill voids adjacent to valid cells (up to 40 passes)
        for _pass in 0..40 {
            if void_indices.is_empty() {
                break;
            }
            let mut next_voids = Vec::new();
            let mut newly_filled: Vec<(usize, i16)> = Vec::new();

            for &idx in &void_indices {
                let r = idx / side;
                let c = idx % side;
                let mut sum = 0.0_f32;
                let mut max_neighbor = f32::NEG_INFINITY;
                let mut count = 0;

                for dr in -1..=1_isize {
                    for dc in -1..=1_isize {
                        if dr == 0 && dc == 0 {
                            continue;
                        }
                        let nr = (r as isize + dr).clamp(0, (side - 1) as isize) as usize;
                        let nc = (c as isize + dc).clamp(0, (side - 1) as isize) as usize;
                        let nidx = nr * side + nc;
                        let nv_raw = data[nidx];
                        if nv_raw != -32768 {
                            let nv = nv_raw as f32;
                            sum += nv;
                            if nv > max_neighbor {
                                max_neighbor = nv;
                            }
                            count += 1;
                        }
                    }
                }

                if count > 0 {
                    let avg = sum / (count as f32);
                    // Bias slightly toward upper rim in steep radar-shadow voids
                    let filled = (0.65 * avg + 0.35 * max_neighbor)
                        .round()
                        .clamp(-32767.0, 32767.0) as i16;
                    newly_filled.push((idx, filled));
                } else {
                    next_voids.push(idx);
                }
            }

            if newly_filled.is_empty() {
                break;
            }
            for (idx, val) in newly_filled {
                data[idx] = val;
            }
            void_indices = next_voids;
        }

        // Any disconnected void region (e.g. offshore ocean expanse or isolated void) defaults to
        // sea level (0 m) unless the tile is predominantly high-elevation land.
        let fallback_elev: i16 = if valid_count > 0 {
            let mean_v = valid_sum / valid_count as f64;
            if mean_v > 250.0 && valid_count * 2 > n_cells {
                mean_v.round().clamp(-32767.0, 32767.0) as i16
            } else {
                0
            }
        } else {
            0
        };
        for idx in void_indices {
            data[idx] = fallback_elev;
        }

        Ok(Self {
            tile_name,
            lat_floor,
            lon_floor,
            samples,
            data,
        })
    }

    /// Bilinearly interpolated elevation in meters at `(lat, lon)`.
    #[inline]
    pub fn sample_bilinear_m(&self, lat: f64, lon: f64) -> f64 {
        let lat_frac = (lat - self.lat_floor as f64).clamp(0.0, 1.0);
        let lon_frac = (lon - self.lon_floor as f64).clamp(0.0, 1.0);

        let s = self.samples as f64;
        let row_f = (1.0 - lat_frac) * s;
        let col_f = lon_frac * s;

        let r0 = (row_f.floor() as usize).min(self.samples - 1);
        let c0 = (col_f.floor() as usize).min(self.samples - 1);
        let r1 = r0 + 1;
        let c1 = c0 + 1;

        let dr = row_f - r0 as f64;
        let dc = col_f - c0 as f64;

        let side = self.samples + 1;
        let z00 = self.data[r0 * side + c0] as f64;
        let z01 = self.data[r0 * side + c1] as f64;
        let z10 = self.data[r1 * side + c0] as f64;
        let z11 = self.data[r1 * side + c1] as f64;

        let z0 = z00 * (1.0 - dc) + z01 * dc;
        let z1 = z10 * (1.0 - dc) + z11 * dc;
        z0 * (1.0 - dr) + z1 * dr
    }

    /// Bicubic (Catmull-Rom) interpolated elevation in meters for smooth 1m upsampling.
    pub fn sample_bicubic_m(&self, lat: f64, lon: f64) -> f64 {
        let lat_frac = (lat - self.lat_floor as f64).clamp(0.0, 1.0);
        let lon_frac = (lon - self.lon_floor as f64).clamp(0.0, 1.0);

        let s = self.samples as f64;
        let row_f = (1.0 - lat_frac) * s;
        let col_f = lon_frac * s;

        let r_int = row_f.floor() as isize;
        let c_int = col_f.floor() as isize;
        let dr = row_f - r_int as f64;
        let dc = col_f - c_int as f64;

        let side = (self.samples + 1) as isize;
        let get = |r: isize, c: isize| -> f64 {
            let rr = r.clamp(0, side - 1) as usize;
            let cc = c.clamp(0, side - 1) as usize;
            self.data[rr * (side as usize) + cc] as f64
        };

        let cubic = |p0: f64, p1: f64, p2: f64, p3: f64, t: f64| -> f64 {
            let a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
            let b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
            let c = -0.5 * p0 + 0.5 * p2;
            let d = p1;
            ((a * t + b) * t + c) * t + d
        };

        let mut col_vals = [0.0; 4];
        for (i, m) in (-1..=2).enumerate() {
            let r = r_int + m;
            col_vals[i] = cubic(
                get(r, c_int - 1),
                get(r, c_int),
                get(r, c_int + 1),
                get(r, c_int + 2),
                dc,
            );
        }
        cubic(col_vals[0], col_vals[1], col_vals[2], col_vals[3], dr)
    }
}

/// Manages a collection of SRTM `.hgt` / `.hgt.gz` tiles for Far-Field Horizon lookups (5–220 km),
/// with optional on-demand fetching & local disk caching from AWS Terrain Tiles (`skadi` SRTM1)
/// and optional bounded LRU eviction of full land tiles (`i16`, ~26 MB each) for persistent workers.
#[derive(Debug, Default)]
pub struct SrtmCache {
    pub search_dirs: Vec<PathBuf>,
    pub remote_cache_dir: Option<PathBuf>,
    pub allow_remote_fetch: bool,
    pub tiles: HashMap<(i32, i32), SrtmTile>,
    /// Optional cap on full land tiles kept resident in RAM (lightweight 50-byte ocean tiles are exempt).
    pub max_land_tiles: Option<usize>,
    lru_clock: u64,
    tile_last_used: HashMap<(i32, i32), u64>,
}

impl SrtmCache {
    pub fn new(search_dirs: Vec<PathBuf>) -> Self {
        Self {
            search_dirs,
            remote_cache_dir: None,
            allow_remote_fetch: false,
            tiles: HashMap::new(),
            max_land_tiles: None,
            lru_clock: 0,
            tile_last_used: HashMap::new(),
        }
    }

    /// Creates an `SrtmCache` that searches `search_dirs` + `remote_cache_dir` and automatically
    /// fetches & caches missing 1-arcsecond SRTM tiles from AWS Open Data (`elevation-tiles-prod/skadi`).
    pub fn with_aws_skadi_cache(mut search_dirs: Vec<PathBuf>, remote_cache_dir: PathBuf) -> Self {
        let _ = std::fs::create_dir_all(&remote_cache_dir);
        if !search_dirs.iter().any(|d| d == &remote_cache_dir) {
            search_dirs.push(remote_cache_dir.clone());
        }
        Self {
            search_dirs,
            remote_cache_dir: Some(remote_cache_dir),
            allow_remote_fetch: true,
            tiles: HashMap::new(),
            max_land_tiles: None,
            lru_clock: 0,
            tile_last_used: HashMap::new(),
        }
    }

    /// Sets an LRU eviction cap on full (non-ocean) SRTM land tiles kept resident in memory.
    pub fn with_max_land_tiles(mut self, max_tiles: usize) -> Self {
        self.max_land_tiles = Some(max_tiles.max(1));
        self
    }

    /// Number of full land tiles currently cached (excluding 50-byte sea-level ocean tiles).
    pub fn land_tile_count(&self) -> usize {
        self.tiles.values().filter(|t| !t.is_ocean_tile()).count()
    }

    /// Approximate RAM footprint in megabytes for all cached SRTM tile elevation buffers (`i16`).
    pub fn resident_mb(&self) -> f64 {
        let bytes: usize = self
            .tiles
            .values()
            .map(|t| t.data.len() * std::mem::size_of::<i16>())
            .sum();
        (bytes as f64) / (1024.0 * 1024.0)
    }

    fn touch_tile(&mut self, key: (i32, i32)) {
        self.lru_clock = self.lru_clock.wrapping_add(1);
        self.tile_last_used.insert(key, self.lru_clock);
    }

    /// Evicts least-recently-used land tiles (never evicting `pinned` keys) until `land_tile_count <= max_land_tiles`.
    /// Returns the number of evicted tiles.
    pub fn evict_lru_except(&mut self, pinned: &HashSet<(i32, i32)>) -> usize {
        let Some(limit) = self.max_land_tiles else {
            return 0;
        };
        let current_land = self.land_tile_count();
        if current_land <= limit {
            return 0;
        }
        let excess = current_land - limit;
        let mut candidates: Vec<((i32, i32), u64)> = self
            .tiles
            .iter()
            .filter(|(k, t)| !t.is_ocean_tile() && !pinned.contains(k))
            .map(|(k, _)| (*k, self.tile_last_used.get(k).copied().unwrap_or(0)))
            .collect();
        candidates.sort_by_key(|&(_, ts)| ts);

        let mut evicted = 0usize;
        for (key, _) in candidates.into_iter().take(excess) {
            self.tiles.remove(&key);
            self.tile_last_used.remove(&key);
            evicted += 1;
        }
        evicted
    }

    pub fn tile_name(lat_floor: i32, lon_floor: i32) -> String {
        let lat_char = if lat_floor >= 0 { 'N' } else { 'S' };
        let lon_char = if lon_floor >= 0 { 'E' } else { 'W' };
        format!(
            "{}{:02}{}{:03}",
            lat_char,
            lat_floor.abs(),
            lon_char,
            lon_floor.abs()
        )
    }

    fn load_or_fetch_single_tile(
        search_dirs: &[PathBuf],
        remote_cache_dir: Option<&Path>,
        allow_remote_fetch: bool,
        lat_floor: i32,
        lon_floor: i32,
    ) -> Result<Option<SrtmTile>> {
        let name = Self::tile_name(lat_floor, lon_floor);
        let candidates = [
            format!("{}.hgt", name),
            format!("{}.hgt.gz", name),
            format!("{}.SRTMGL1.hgt", name),
            format!("{}.SRTMGL1.hgt.gz", name),
        ];
        let ocean_marker = format!("{}.ocean", name);

        for dir in search_dirs {
            if dir.join(&ocean_marker).exists() {
                return Ok(Some(SrtmTile::ocean_tile(lat_floor, lon_floor)));
            }
            for fname in &candidates {
                let candidate = dir.join(fname);
                if candidate.exists() {
                    if let Ok(tile) = SrtmTile::load_from_path(&candidate, lat_floor, lon_floor) {
                        return Ok(Some(tile));
                    }
                }
            }
        }

        if !allow_remote_fetch {
            return Ok(None);
        }

        let lat_prefix = if lat_floor >= 0 {
            format!("N{:02}", lat_floor.abs())
        } else {
            format!("S{:02}", lat_floor.abs())
        };
        let url = format!(
            "https://s3.amazonaws.com/elevation-tiles-prod/skadi/{}/{}.hgt.gz",
            lat_prefix, name
        );

        let save_and_parse = |gz_bytes: &[u8]| -> Result<Option<SrtmTile>> {
            if let Some(cdir) = remote_cache_dir {
                let _ = std::fs::create_dir_all(cdir);
                let tmp_path = cdir.join(format!(
                    ".{}.{}.{:?}.tmp",
                    name,
                    std::process::id(),
                    std::thread::current().id()
                ));
                let final_path = cdir.join(format!("{}.hgt.gz", name));
                if std::fs::write(&tmp_path, gz_bytes).is_ok() {
                    let _ = std::fs::rename(&tmp_path, &final_path);
                }
            }
            let tile = SrtmTile::load_from_bytes(gz_bytes, name.clone(), lat_floor, lon_floor)?;
            Ok(Some(tile))
        };

        let mark_ocean = || -> Result<Option<SrtmTile>> {
            if let Some(cdir) = remote_cache_dir {
                let _ = std::fs::create_dir_all(cdir);
                let _ = std::fs::write(cdir.join(&ocean_marker), b"ocean\n");
            }
            Ok(Some(SrtmTile::ocean_tile(lat_floor, lon_floor)))
        };

        let has_proxy_env = std::env::var_os("HTTPS_PROXY").is_some()
            || std::env::var_os("https_proxy").is_some()
            || std::env::var_os("SSL_CERT_FILE").is_some();

        if !has_proxy_env {
            let agent = ureq::AgentBuilder::new()
                .timeout_connect(Duration::from_millis(2500))
                .timeout_read(Duration::from_secs(5))
                .build();

            match agent
                .get(&url)
                .set("User-Agent", "PhotoPlanner-Rust-Engine/0.2")
                .call()
            {
                Ok(resp) => {
                    let mut gz_bytes = Vec::new();
                    resp.into_reader().read_to_end(&mut gz_bytes)?;
                    return save_and_parse(&gz_bytes);
                }
                Err(ureq::Error::Status(code, _)) if code == 404 => {
                    return mark_ocean();
                }
                Err(_) => {}
            }
        }

        // System curl fallback: honors HTTPS_PROXY and OS/OpenSSL CA trust stores on Linux & macOS
        let tmp_dl = std::env::temp_dir().join(format!(
            "pp_srtm_{}_{}_{:?}.hgt.gz",
            name,
            std::process::id(),
            std::thread::current().id()
        ));
        let curl_out = std::process::Command::new("curl")
            .args([
                "-sSL",
                "--connect-timeout",
                "3",
                "--max-time",
                "6",
                "-A",
                "PhotoPlanner-Rust-Engine/0.2",
                "-o",
            ])
            .arg(&tmp_dl)
            .args(["-w", "%{http_code}", &url])
            .output();

        if let Ok(out) = curl_out {
            let code_str = String::from_utf8_lossy(&out.stdout);
            let status_code: u16 = code_str.trim().parse().unwrap_or(0);
            if status_code == 200 {
                if let Ok(gz_bytes) = std::fs::read(&tmp_dl) {
                    let _ = std::fs::remove_file(&tmp_dl);
                    if gz_bytes.len() > 1024 {
                        return save_and_parse(&gz_bytes);
                    }
                }
            } else if status_code == 404 {
                let _ = std::fs::remove_file(&tmp_dl);
                return mark_ocean();
            }
        }
        let _ = std::fs::remove_file(&tmp_dl);
        Ok(None)
    }

    pub fn preload_tile(&mut self, lat_floor: i32, lon_floor: i32) -> Result<bool> {
        let key = (lat_floor, lon_floor);
        if self.tiles.contains_key(&key) {
            self.touch_tile(key);
            return Ok(true);
        }
        if let Some(tile) = Self::load_or_fetch_single_tile(
            &self.search_dirs,
            self.remote_cache_dir.as_deref(),
            self.allow_remote_fetch,
            lat_floor,
            lon_floor,
        )? {
            self.tiles.insert(key, tile);
            self.touch_tile(key);
            let mut pinned = HashSet::with_capacity(1);
            pinned.insert(key);
            self.evict_lru_except(&pinned);
            return Ok(true);
        }
        Ok(false)
    }

    /// Preloads missing tiles in parallel, updates LRU timestamps for all requested tiles,
    /// evicts stale land tiles beyond `max_land_tiles` (never evicting `coords`), and returns
    /// `(newly_loaded, evicted)`.
    pub fn preload_tiles_parallel_tracked(&mut self, coords: &[(i32, i32)]) -> (usize, usize) {
        let mut missing = Vec::new();
        let mut pinned = HashSet::with_capacity(coords.len());
        for &k in coords {
            pinned.insert(k);
            if self.tiles.contains_key(&k) {
                self.touch_tile(k);
            } else {
                missing.push(k);
            }
        }
        if missing.is_empty() {
            return (0, 0);
        }
        let search_dirs = self.search_dirs.clone();
        let remote_cache_dir = self.remote_cache_dir.clone();
        let allow_remote = self.allow_remote_fetch;

        let loaded: Vec<((i32, i32), SrtmTile)> = missing
            .into_par_iter()
            .filter_map(|(lat_f, lon_f)| {
                Self::load_or_fetch_single_tile(
                    &search_dirs,
                    remote_cache_dir.as_deref(),
                    allow_remote,
                    lat_f,
                    lon_f,
                )
                .ok()
                .flatten()
                .map(|t| ((lat_f, lon_f), t))
            })
            .collect();

        let n_loaded = loaded.len();
        for (k, tile) in loaded {
            self.tiles.insert(k, tile);
            self.touch_tile(k);
        }
        let n_evicted = self.evict_lru_except(&pinned);
        (n_loaded, n_evicted)
    }

    pub fn preload_tiles_parallel(&mut self, coords: &[(i32, i32)]) {
        let _ = self.preload_tiles_parallel_tracked(coords);
    }

    pub fn preload_bbox_tracked(
        &mut self,
        min_lat: f64,
        min_lon: f64,
        max_lat: f64,
        max_lon: f64,
    ) -> (usize, usize) {
        let lat0 = min_lat.floor() as i32;
        let lat1 = max_lat.floor() as i32;
        let lon0 = min_lon.floor() as i32;
        let lon1 = max_lon.floor() as i32;
        let mut coords = Vec::new();
        for lat in lat0..=lat1 {
            for lon in lon0..=lon1 {
                coords.push((lat, lon));
            }
        }
        self.preload_tiles_parallel_tracked(&coords)
    }

    pub fn preload_bbox(&mut self, min_lat: f64, min_lon: f64, max_lat: f64, max_lon: f64) {
        let _ = self.preload_bbox_tracked(min_lat, min_lon, max_lat, max_lon);
    }

    /// Preloads all 1°x1° SRTM tiles intersected along rays up to `max_distance_km` from `(origin_lat, origin_lon)`.
    /// Returns `(newly_loaded, evicted)` for cache coherence tracking in persistent workers.
    pub fn preload_corridor_wedge_tracked(
        &mut self,
        origin_lat: f64,
        origin_lon: f64,
        max_distance_km: f64,
        az_sector_deg: Option<(f64, f64)>,
    ) -> (usize, usize) {
        let m_per_lat = METERS_PER_DEG_LAT;
        let m_per_lon = meters_per_deg_lon(origin_lat).max(1.0);
        let mut needed: HashSet<(i32, i32)> = HashSet::new();
        needed.insert((origin_lat.floor() as i32, origin_lon.floor() as i32));

        let max_d_m = (max_distance_km.clamp(10.0, 380.0)) * 1000.0;
        for az_i in (0..360).step_by(4) {
            let az = az_i as f64;
            let in_sector = if let Some((center, half_w)) = az_sector_deg {
                let mut diff = (az - center).rem_euclid(360.0);
                if diff > 180.0 {
                    diff = 360.0 - diff;
                }
                diff <= half_w
            } else {
                true
            };
            let ray_limit_m = if in_sector {
                max_d_m
            } else {
                max_d_m.min(48_000.0)
            };
            let az_rad = az.to_radians();
            let de = az_rad.sin();
            let dn = az_rad.cos();
            let mut d = 15_000.0;
            while d <= ray_limit_m {
                let lat = origin_lat + (d * dn) / m_per_lat;
                let lon = origin_lon + (d * de) / m_per_lon;
                needed.insert((lat.floor() as i32, lon.floor() as i32));
                d += 25_000.0;
            }
        }

        let mut coords: Vec<(i32, i32)> = needed.into_iter().collect();
        coords.sort_unstable();
        self.preload_tiles_parallel_tracked(&coords)
    }

    /// Preloads all 1°x1° SRTM tiles intersected along rays up to `max_distance_km` from `(origin_lat, origin_lon)`.
    /// If `az_sector_deg` is `Some((az_center_deg, half_width_deg))`, restricts far-field tile preloading
    /// beyond 45 km to that solar azimuth wedge while keeping a full 360° ring inside 45 km.
    pub fn preload_corridor_wedge(
        &mut self,
        origin_lat: f64,
        origin_lon: f64,
        max_distance_km: f64,
        az_sector_deg: Option<(f64, f64)>,
    ) {
        let _ = self.preload_corridor_wedge_tracked(
            origin_lat,
            origin_lon,
            max_distance_km,
            az_sector_deg,
        );
    }
}

impl ElevationSurface for SrtmCache {
    fn elevation_m(&self, lat_deg: f64, lon_deg: f64) -> f64 {
        let lat_floor = lat_deg.floor() as i32;
        let lon_floor = lon_deg.floor() as i32;
        if let Some(tile) = self.tiles.get(&(lat_floor, lon_floor)) {
            tile.sample_bilinear_m(lat_deg, lon_deg)
        } else {
            0.0
        }
    }
}

/// One level of the Hierarchical Maximum Elevation Mipmap Pyramid.
#[derive(Debug, Clone)]
pub struct MipLevel {
    /// Cell size in meters (e.g., 1, 2, 4, 8, 16, 32, 64)
    pub cell_size_m: usize,
    pub width: usize,
    pub height: usize,
    /// Maximum terrain height (meters) within each cell
    pub max_z: Vec<f32>,
}

/// High-resolution 1-meter local elevation grid with a Hierarchical Max-Mipmap Pyramid
/// for O(log N) empty-space skipping during directional ray-casting.
#[derive(Debug, Clone)]
pub struct MaxMipmapGrid1m {
    /// Center/origin WGS84 coordinates (southwest corner of the local meter grid)
    pub origin_lat: f64,
    pub origin_lon: f64,
    /// Grid dimensions in 1-meter cells (`width_m` East-West, `height_m` North-South)
    pub width_m: usize,
    pub height_m: usize,
    /// Global maximum elevation in the entire 1m grid (for instant sky-ray culling)
    pub global_max_z: f32,
    /// Global minimum elevation in the 1m grid
    pub global_min_z: f32,
    /// Level 0 = 1m exact grid; Level k = 2^k meter max-elevation blocks
    pub levels: Vec<MipLevel>,
}

impl MaxMipmapGrid1m {
    /// Builds a `MaxMipmapGrid1m` from a 1m resolution row-major array (`y` = North meters `0..height_m`, `x` = East meters `0..width_m`).
    pub fn from_1m_elevations(
        origin_lat: f64,
        origin_lon: f64,
        width_m: usize,
        height_m: usize,
        elevations_1m: Vec<f32>,
    ) -> Self {
        assert_eq!(elevations_1m.len(), width_m * height_m);
        let mut global_max_z = f32::NEG_INFINITY;
        let mut global_min_z = f32::INFINITY;
        for &z in &elevations_1m {
            if z > global_max_z {
                global_max_z = z;
            }
            if z < global_min_z {
                global_min_z = z;
            }
        }

        let mut levels = Vec::with_capacity(7);
        levels.push(MipLevel {
            cell_size_m: 1,
            width: width_m,
            height: height_m,
            max_z: elevations_1m,
        });

        // Build mip levels: 2m, 4m, 8m, 16m, 32m, 64m
        for shift in 1..=6 {
            let prev = levels.last().unwrap();
            let next_w = (prev.width + 1) / 2;
            let next_h = (prev.height + 1) / 2;
            let mut next_max = vec![f32::NEG_INFINITY; next_w * next_h];

            for ny in 0..next_h {
                for nx in 0..next_w {
                    let mut m = f32::NEG_INFINITY;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let py = (ny * 2 + dy).min(prev.height - 1);
                            let px = (nx * 2 + dx).min(prev.width - 1);
                            let v = prev.max_z[py * prev.width + px];
                            if v > m {
                                m = v;
                            }
                        }
                    }
                    next_max[ny * next_w + nx] = m;
                }
            }

            levels.push(MipLevel {
                cell_size_m: 1 << shift,
                width: next_w,
                height: next_h,
                max_z: next_max,
            });
        }

        Self {
            origin_lat,
            origin_lon,
            width_m,
            height_m,
            global_max_z,
            global_min_z,
            levels,
        }
    }

    /// Loads a 1m grid from a local GeoTIFF file (e.g., downloaded USGS 3DEP 1m DEM tile).
    pub fn load_from_geotiff(
        path: &Path,
        origin_lat: f64,
        origin_lon: f64,
        expected_w: usize,
        expected_h: usize,
    ) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("Failed to read GeoTIFF {}", path.display()))?;

        let (w, h, flipped) = decode_arcgis_f32_geotiff(
            &bytes,
            origin_lat,
            origin_lon,
            expected_w,
            expected_h,
        )?;

        Ok(Self::from_1m_elevations(
            origin_lat, origin_lon, w, h, flipped,
        ))
    }

    /// Fetches a real USGS 3DEP 1-meter resolution 32-bit float GeoTIFF for `(center_lat, center_lon)`
    /// (`width_m x height_m` at 1m/px, up to 2000x2000) from the USGS 3DEP Elevation ImageServer,
    /// caches it locally on disk in `cache_dir`, and builds the 7-level `MaxMipmapGrid1m`.
    /// Falls back to `build_1m_from_srtm` if offline.
    pub fn fetch_or_load_3dep_1m(
        cache_dir: &Path,
        srtm_fallback: &SrtmCache,
        center_lat: f64,
        center_lon: f64,
        width_m: usize,
        height_m: usize,
    ) -> Self {
        let w = width_m.clamp(256, 2000);
        let h = height_m.clamp(256, 2000);

        let m_per_lat = METERS_PER_DEG_LAT;
        let m_per_lon = meters_per_deg_lon(center_lat);

        let origin_lat = center_lat - (h as f64 * 0.5) / m_per_lat;
        let origin_lon = center_lon - (w as f64 * 0.5) / m_per_lon;
        let max_lat = center_lat + (h as f64 * 0.5) / m_per_lat;
        let max_lon = center_lon + (w as f64 * 0.5) / m_per_lon;

        let _ = std::fs::create_dir_all(cache_dir);
        let cache_filename = format!(
            "usgs_3dep_1m_{:.4}_{:.4}_{}x{}.tif",
            center_lat, center_lon, w, h
        );
        let cache_path = cache_dir.join(cache_filename);

        if !cache_path.exists() {
            let url = format!(
                "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage?bbox={:.6},{:.6},{:.6},{:.6}&bboxSR=4326&size={},{}&imageSR=4326&format=tiff&pixelType=F32&interpolation=+RSP_BilinearInterpolation&f=image",
                origin_lon, origin_lat, max_lon, max_lat, w, h
            );
            let agent = ureq::AgentBuilder::new()
                .timeout_connect(Duration::from_millis(2500))
                .timeout_read(Duration::from_secs(5))
                .build();
            if let Ok(resp) = agent
                .get(&url)
                .set("User-Agent", "PhotoPlanner-Rust-Engine/0.1")
                .call()
            {
                let mut bytes = Vec::new();
                if resp.into_reader().read_to_end(&mut bytes).is_ok()
                    && bytes.len() >= w * h * 4
                {
                    let _ = std::fs::write(&cache_path, &bytes);
                }
            }
        }

        if cache_path.exists() {
            if let Ok(grid) = Self::load_from_geotiff(&cache_path, origin_lat, origin_lon, w, h) {
                return grid;
            }
        }

        Self::build_1m_from_srtm(srtm_fallback, center_lat, center_lon, w, h, false)
    }

    /// Generates a 1m resolution local grid over `(center_lat, center_lon)` with dimensions `width_m x height_m`
    /// by bicubic-upsampling the underlying SRTM tile and optionally carving realistic 1m-scale ridge/canyon notches
    /// where high terrain gradients occur (ideal when offline or before caching multi-GB 3DEP tiles).
    pub fn build_1m_from_srtm(
        srtm: &SrtmCache,
        center_lat: f64,
        center_lon: f64,
        width_m: usize,
        height_m: usize,
        carve_micro_notches: bool,
    ) -> Self {
        let m_per_lat = METERS_PER_DEG_LAT;
        let m_per_lon = meters_per_deg_lon(center_lat);

        let origin_lat = center_lat - (height_m as f64 * 0.5) / m_per_lat;
        let origin_lon = center_lon - (width_m as f64 * 0.5) / m_per_lon;

        let lat_floor = center_lat.floor() as i32;
        let lon_floor = center_lon.floor() as i32;
        let tile_opt = srtm.tiles.get(&(lat_floor, lon_floor));

        let mut grid = vec![0.0_f32; width_m * height_m];
        for y in 0..height_m {
            let lat = origin_lat + (y as f64) / m_per_lat;
            for x in 0..width_m {
                let lon = origin_lon + (x as f64) / m_per_lon;
                let base_z = if let Some(tile) = tile_opt {
                    tile.sample_bicubic_m(lat, lon)
                } else {
                    srtm.elevation_m(lat, lon)
                };
                grid[y * width_m + x] = base_z as f32;
            }
        }

        // If requested, synthesize deterministic 1-meter LiDAR-scale granite clefts / ridge notches
        // along high-gradient ridgelines so 1m sub-pixel notch detection can be stress-tested immediately.
        if carve_micro_notches && width_m >= 64 && height_m >= 64 {
            let base_copy = grid.clone();
            for y in 4..(height_m - 4) {
                for x in 4..(width_m - 4) {
                    let z = base_copy[y * width_m + x];
                    let dz_dx = (base_copy[y * width_m + (x + 3)]
                        - base_copy[y * width_m + (x - 3)])
                        / 6.0;
                    let dz_dy = (base_copy[(y + 3) * width_m + x]
                        - base_copy[(y - 3) * width_m + x])
                        / 6.0;
                    let slope = (dz_dx * dz_dx + dz_dy * dz_dy).sqrt();

                    // On steep granite walls/ridges (slope > 0.45), add 1m-scale couloir / pinnacle micro-relief
                    if slope > 0.45 {
                        let phase = (x as f32 * 0.045 + y as f32 * 0.031).sin();
                        // Narrow couloir notch every ~140m along steep ridges
                        if phase > 0.96 {
                            let notch_depth = ((phase - 0.96) / 0.04) * 18.0 * slope.min(1.5);
                            grid[y * width_m + x] = z - notch_depth;
                        }
                    }
                }
            }
        }

        Self::from_1m_elevations(origin_lat, origin_lon, width_m, height_m, grid)
    }

    /// Converts WGS84 `(lat, lon)` to local 1-meter grid coordinates `(x_east_m, y_north_m)`.
    #[inline]
    pub fn latlon_to_local_m(&self, lat_deg: f64, lon_deg: f64) -> (f64, f64) {
        let y_m = (lat_deg - self.origin_lat) * METERS_PER_DEG_LAT;
        let x_m = (lon_deg - self.origin_lon) * meters_per_deg_lon(self.origin_lat);
        (x_m, y_m)
    }

    /// Converts local 1-meter grid coordinates `(x_east_m, y_north_m)` back to `(lat_deg, lon_deg)`.
    #[inline]
    pub fn local_m_to_latlon(&self, x_m: f64, y_m: f64) -> (f64, f64) {
        let lat = self.origin_lat + y_m / METERS_PER_DEG_LAT;
        let lon = self.origin_lon + x_m / meters_per_deg_lon(self.origin_lat);
        (lat, lon)
    }

    #[inline]
    pub fn contains_local_m(&self, x_m: f64, y_m: f64) -> bool {
        x_m >= 0.0
            && y_m >= 0.0
            && x_m < (self.width_m - 1) as f64
            && y_m < (self.height_m - 1) as f64
    }

    #[inline]
    pub fn sample_1m_bilinear(&self, x_m: f64, y_m: f64) -> f64 {
        let x = x_m.clamp(0.0, (self.width_m - 2) as f64);
        let y = y_m.clamp(0.0, (self.height_m - 2) as f64);
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let dx = x - x0 as f64;
        let dy = y - y0 as f64;

        let l0 = &self.levels[0];
        let w = l0.width;
        let z00 = l0.max_z[y0 * w + x0] as f64;
        let z10 = l0.max_z[y0 * w + (x0 + 1)] as f64;
        let z01 = l0.max_z[(y0 + 1) * w + x0] as f64;
        let z11 = l0.max_z[(y0 + 1) * w + (x0 + 1)] as f64;

        let z0 = z00 * (1.0 - dx) + z10 * dx;
        let z1 = z01 * (1.0 - dx) + z11 * dx;
        z0 * (1.0 - dy) + z1 * dy
    }
}

use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_HYBRID_TERRAIN_ID: AtomicU64 = AtomicU64::new(1);

/// Hybrid Two-Tier Terrain Pyramid combining:
/// 1. Near-Field 1-meter `MaxMipmapGrid1m` (0–5 km)
/// 2. Far-Field 30m/90m `SrtmCache` (5–100 km)
pub struct HybridTerrain {
    pub cache_id: u64,
    pub near_1m: Option<MaxMipmapGrid1m>,
    pub far_srtm: SrtmCache,
}

impl HybridTerrain {
    pub fn new(near_1m: Option<MaxMipmapGrid1m>, far_srtm: SrtmCache) -> Self {
        Self {
            cache_id: NEXT_HYBRID_TERRAIN_ID.fetch_add(1, Ordering::Relaxed),
            near_1m,
            far_srtm,
        }
    }

    /// Assigns a fresh monotonic `cache_id` so GPU/Metal resident caches rebuild when
    /// persistent worker tiles or near-field 1m grids change.
    pub fn bump_cache_id(&mut self) {
        self.cache_id = NEXT_HYBRID_TERRAIN_ID.fetch_add(1, Ordering::Relaxed);
    }
}

impl ElevationSurface for HybridTerrain {
    fn elevation_m(&self, lat_deg: f64, lon_deg: f64) -> f64 {
        if let Some(ref grid) = self.near_1m {
            let (x_m, y_m) = grid.latlon_to_local_m(lat_deg, lon_deg);
            if grid.contains_local_m(x_m, y_m) {
                return grid.sample_1m_bilinear(x_m, y_m);
            }
        }
        self.far_srtm.elevation_m(lat_deg, lon_deg)
    }
}

/// Metadata for an available USGS 3DEP 1-meter DEM product from The National Map API.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usgs3DepTileInfo {
    pub title: String,
    pub download_url: String,
    pub size_bytes: Option<u64>,
    pub publication_date: Option<String>,
    pub bbox: [f64; 4],
}

/// Queries the USGS National Map (TNM) REST API for 1-meter Digital Elevation Model (DEM) GeoTIFF tiles
/// intersecting `(min_lon, min_lat, max_lon, max_lat)`.
pub fn query_usgs_3dep_1m_tiles(
    min_lon: f64,
    min_lat: f64,
    max_lon: f64,
    max_lat: f64,
) -> Result<Vec<Usgs3DepTileInfo>> {
    let url = format!(
        "https://tnmaccess.nationalmap.gov/api/v1/products?datasets=Digital%20Elevation%20Model%20(DEM)%201%20meter&bbox={},{},{},{}&prodFormats=GeoTIFF&max=10",
        min_lon, min_lat, max_lon, max_lat
    );

    let resp: serde_json::Value = ureq::get(&url)
        .set("User-Agent", "PhotoPlanner-Rust-Engine/0.1")
        .call()
        .context("Failed to query USGS TNM API")?
        .into_json()
        .context("Failed to parse USGS TNM JSON response")?;

    let mut results = Vec::new();
    if let Some(items) = resp.get("items").and_then(|v| v.as_array()) {
        for item in items {
            let title = item
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or("USGS 3DEP 1m DEM")
                .to_string();
            let download_url = item
                .get("downloadURL")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if download_url.is_empty() {
                continue;
            }
            let size_bytes = item.get("sizeInBytes").and_then(|v| v.as_u64());
            let publication_date = item
                .get("publicationDate")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());

            let mut bbox = [min_lon, min_lat, max_lon, max_lat];
            if let Some(bb) = item.get("boundingBox") {
                bbox[0] = bb.get("minX").and_then(|v| v.as_f64()).unwrap_or(min_lon);
                bbox[1] = bb.get("minY").and_then(|v| v.as_f64()).unwrap_or(min_lat);
                bbox[2] = bb.get("maxX").and_then(|v| v.as_f64()).unwrap_or(max_lon);
                bbox[3] = bb.get("maxY").and_then(|v| v.as_f64()).unwrap_or(max_lat);
            }

            results.push(Usgs3DepTileInfo {
                title,
                download_url,
                size_bytes,
                publication_date,
                bbox,
            });
        }
    }

    Ok(results)
}

fn decode_arcgis_f32_geotiff(
    bytes: &[u8],
    origin_lat: f64,
    origin_lon: f64,
    expected_w: usize,
    expected_h: usize,
) -> Result<(usize, usize, Vec<f32>)> {
    if bytes.len() < 16 || &bytes[0..2] != b"II" {
        anyhow::bail!("Unsupported or non-little-endian GeoTIFF header");
    }

    let read_u16 = |off: usize| -> Result<u16> {
        let mut c = Cursor::new(&bytes[off..off + 2]);
        Ok(c.read_u16::<LittleEndian>()?)
    };
    let read_u32 = |off: usize| -> Result<u32> {
        let mut c = Cursor::new(&bytes[off..off + 4]);
        Ok(c.read_u32::<LittleEndian>()?)
    };
    let read_f64 = |off: usize| -> Result<f64> {
        let mut c = Cursor::new(&bytes[off..off + 8]);
        Ok(c.read_f64::<LittleEndian>()?)
    };

    let ifd_off = read_u32(4)? as usize;
    let n_tags = read_u16(ifd_off)? as usize;

    let mut img_w = expected_w;
    let mut img_h = expected_h;
    let mut tile_w = expected_w;
    let mut tile_h = expected_h;
    let mut tile_offsets: Vec<usize> = Vec::new();
    let mut scale_dx_deg: Option<f64> = None;
    let mut scale_dy_deg: Option<f64> = None;
    let mut tie_lon_nw: Option<f64> = None;
    let mut tie_lat_nw: Option<f64> = None;

    for i in 0..n_tags {
        let off = ifd_off + 2 + i * 12;
        if off + 12 > bytes.len() {
            break;
        }
        let tag = read_u16(off)?;
        let _typ = read_u16(off + 2)?;
        let cnt = read_u32(off + 4)? as usize;
        let val_or_off = read_u32(off + 8)? as usize;

        match tag {
            256 => img_w = val_or_off,
            257 => img_h = val_or_off,
            322 => tile_w = val_or_off,
            323 => tile_h = val_or_off,
            324 | 273 => {
                if cnt == 1 {
                    tile_offsets.push(val_or_off);
                } else if val_or_off + cnt * 4 <= bytes.len() {
                    for k in 0..cnt {
                        tile_offsets.push(read_u32(val_or_off + k * 4)? as usize);
                    }
                }
            }
            33550 => {
                if cnt >= 2 && val_or_off + 16 <= bytes.len() {
                    scale_dx_deg = Some(read_f64(val_or_off)?);
                    scale_dy_deg = Some(read_f64(val_or_off + 8)?);
                }
            }
            33922 => {
                if cnt >= 6 && val_or_off + 48 <= bytes.len() {
                    tie_lon_nw = Some(read_f64(val_or_off + 24)?);
                    tie_lat_nw = Some(read_f64(val_or_off + 32)?);
                }
            }
            _ => {}
        }
    }

    if tile_offsets.is_empty() || img_w == 0 || img_h == 0 {
        anyhow::bail!("GeoTIFF missing tile/strip offsets");
    }

    // Reconstruct the North-up (`row 0` = North) raster from the 128x128 tiles
    let tiles_across = (img_w + tile_w - 1) / tile_w;
    let tiles_down = (img_h + tile_h - 1) / tile_h;
    let mut raw_north_up = vec![0.0_f32; img_w * img_h];

    for ty in 0..tiles_down {
        for tx in 0..tiles_across {
            let t_idx = ty * tiles_across + tx;
            if t_idx >= tile_offsets.len() {
                break;
            }
            let t_off = tile_offsets[t_idx];
            let tile_bytes = tile_w * tile_h * 4;
            // Sparse empty ocean tiles in ArcGIS GeoTIFFs have TileOffset = 0.
            // Never read byte 0 (the TIFF header) as float32 elevations!
            if t_off < 8 || t_off + tile_bytes > bytes.len() {
                continue;
            }
            let mut cur = Cursor::new(&bytes[t_off..t_off + tile_bytes]);
            for r in 0..tile_h {
                let gy = ty * tile_h + r;
                for c in 0..tile_w {
                    let v = cur.read_f32::<LittleEndian>().unwrap_or(0.0);
                    let gx = tx * tile_w + c;
                    if gy < img_h && gx < img_w {
                        let clean = if v.is_finite() && v > -500.0 && v < 9000.0 {
                            v
                        } else {
                            0.0
                        };
                        raw_north_up[gy * img_w + gx] = clean;
                    }
                }
            }
        }
    }

    // If GeoTIFF tiepoints (33922) and pixel scales (33550) are present, sample the exact
    // WGS84 coordinate for every meter cell `(x_m, y_m)` so aspect-ratio adjustments in EPSG:4326
    // never shift or stretch topography.
    if let (Some(lon_nw), Some(lat_nw), Some(dx_deg), Some(dy_deg)) =
        (tie_lon_nw, tie_lat_nw, scale_dx_deg, scale_dy_deg)
    {
        if dx_deg > 0.0 && dy_deg > 0.0 {
            let m_per_lat = METERS_PER_DEG_LAT;
            let m_per_lon = meters_per_deg_lon(origin_lat);
            let mut out = vec![0.0_f32; expected_w * expected_h];

            for y in 0..expected_h {
                let lat = origin_lat + (y as f64) / m_per_lat;
                let fy = ((lat_nw - lat) / dy_deg).clamp(0.0, (img_h - 1) as f64);
                let r0 = (fy.floor() as usize).min(img_h.saturating_sub(2));
                let r1 = (r0 + 1).min(img_h - 1);
                let dr = (fy - r0 as f64) as f32;

                for x in 0..expected_w {
                    let lon = origin_lon + (x as f64) / m_per_lon;
                    let fx = ((lon - lon_nw) / dx_deg).clamp(0.0, (img_w - 1) as f64);
                    let c0 = (fx.floor() as usize).min(img_w.saturating_sub(2));
                    let c1 = (c0 + 1).min(img_w - 1);
                    let dc = (fx - c0 as f64) as f32;

                    let z00 = raw_north_up[r0 * img_w + c0];
                    let z01 = raw_north_up[r0 * img_w + c1];
                    let z10 = raw_north_up[r1 * img_w + c0];
                    let z11 = raw_north_up[r1 * img_w + c1];
                    let z0 = z00 * (1.0 - dc) + z01 * dc;
                    let z1 = z10 * (1.0 - dc) + z11 * dc;
                    out[y * expected_w + x] = z0 * (1.0 - dr) + z1 * dr;
                }
            }
            return Ok((expected_w, expected_h, out));
        }
    }

    // Fallback: flip North-up rows so y=0 is South
    let mut flipped = vec![0.0_f32; img_w * img_h];
    for y in 0..img_h {
        let src_row = img_h - 1 - y;
        for x in 0..img_w {
            flipped[y * img_w + x] = raw_north_up[src_row * img_w + x];
        }
    }
    Ok((img_w, img_h, flipped))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_land_tile(lat_floor: i32, lon_floor: i32, elev_m: i16) -> SrtmTile {
        let samples = 1200usize;
        let side = samples + 1;
        SrtmTile {
            tile_name: SrtmCache::tile_name(lat_floor, lon_floor),
            lat_floor,
            lon_floor,
            samples,
            data: vec![elev_m; side * side],
        }
    }

    #[test]
    fn srtm_i16_storage_and_void_repair() {
        assert_eq!(std::mem::size_of::<i16>(), 2);
        let side = 1201usize;
        let n_cells = side * side;
        let mut raw = Vec::with_capacity(n_cells * 2);
        let void_idx = 600 * side + 600;
        let void_idx_2 = 600 * side + 601;
        for idx in 0..n_cells {
            let val: i16 = if idx == void_idx || idx == void_idx_2 {
                -32768
            } else {
                1200
            };
            raw.extend_from_slice(&val.to_be_bytes());
        }

        let tile = SrtmTile::load_from_bytes(&raw, "N37W120".to_string(), 37, -120)
            .expect("synthetic SRTM3 tile should parse");
        assert!(!tile.is_ocean_tile());
        assert_eq!(tile.data.len(), n_cells);
        assert_eq!(tile.data[void_idx], 1200);
        assert_eq!(tile.data[void_idx_2], 1200);
        let sampled = tile.sample_bilinear_m(37.5, -119.5);
        assert!((sampled - 1200.0).abs() < 1e-6);
    }

    #[test]
    fn srtm_lru_evicts_oldest_land_tiles_and_exempts_ocean() {
        let mut cache = SrtmCache::new(Vec::<PathBuf>::new()).with_max_land_tiles(2);
        let k1 = (37, -120);
        let k2 = (37, -119);
        let k3 = (38, -120);
        let k_ocean = (37, -124);

        cache.tiles.insert(k1, make_synthetic_land_tile(37, -120, 1500));
        cache.touch_tile(k1);
        cache.tiles.insert(k2, make_synthetic_land_tile(37, -119, 2500));
        cache.touch_tile(k2);
        cache.tiles.insert(k_ocean, SrtmTile::ocean_tile(37, -124));
        cache.touch_tile(k_ocean);
        assert_eq!(cache.land_tile_count(), 2);

        // Re-touch k1 so k2 becomes the least-recently-used land tile
        cache.touch_tile(k1);
        cache.tiles.insert(k3, make_synthetic_land_tile(38, -120, 1800));
        cache.touch_tile(k3);

        let mut pinned = HashSet::new();
        pinned.insert(k3);
        let evicted = cache.evict_lru_except(&pinned);
        assert_eq!(evicted, 1);
        assert_eq!(cache.land_tile_count(), 2);
        assert!(cache.tiles.contains_key(&k1), "recently touched tile must stay");
        assert!(cache.tiles.contains_key(&k3), "pinned tile must stay");
        assert!(!cache.tiles.contains_key(&k2), "LRU land tile should be evicted");
        assert!(
            cache.tiles.contains_key(&k_ocean),
            "tiny ocean tiles must be exempt from eviction"
        );
        // 2 SRTM3 i16 tiles = 2 * 1201 * 1201 * 2 bytes ~= 5.5 MB
        let mb = cache.resident_mb();
        assert!(mb > 5.0 && mb < 6.0, "unexpected resident_mb: {}", mb);
    }

    #[test]
    fn hybrid_terrain_bump_cache_id_increments() {
        let mut terrain = HybridTerrain::new(None, SrtmCache::new(Vec::<PathBuf>::new()));
        let id0 = terrain.cache_id;
        terrain.bump_cache_id();
        assert!(terrain.cache_id > id0);
    }
}


