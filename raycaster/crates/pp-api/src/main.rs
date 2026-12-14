//! PhotoPlanner Thin Rust Weather, Trails, Geocoding & Tile Edge API Server (`photoplanner-server`).
//!
//! Designed for mobile (iOS/Android) and desktop scale:
//! - Ingests NOAA HRRR 3 km S3, NWS, Open-Meteo, OSM Overpass, and public-domain XYZ tiles **once**
//!   per region/hour on the server and fans compact gzipped JSON / cached PNG+JPEG tiles out in `<50 ms`.
//! - Shares 100% of domain models (`WeatherReport`, `RegionalHuntReport`, `PlaceSearchResult`,
//!   `WebcamCandidate`, `FieldReportSummary`, `TilePyramidCache`) with `pp-desktop` and future mobile apps.

use axum::{
    extract::{Path as AxumPath, Query, State},
    http::{header, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use chrono::{NaiveDate, TimeZone, Utc};
use clap::Parser;
use pp_render::{
    default_srtm_cache_dir, open_terrain_for_location, SubjectLightScript, TerrainSceneData,
    TerrariumElevationSurface, TilePyramidCache,
};
use pp_solar::solar_position;
use pp_terrain::ElevationSurface;
use pp_trails::{
    discover_routes_for_location, discover_trailheads_near, open_default_recreation_db,
    TrailheadPoi,
};
use pp_weather::{
    api_client::{parse_hunt_scope_param_strict, FieldReportPayload},
    cache::{default_cache_dir, validate_iso_date},
    calendar::compute_astro_and_annual_calendar,
    field_card::{submit_local_field_report, summarize_local_field_reports},
    geocode::{merge_and_rank_places, search_places_filtered, PlaceSearchResult},
    hunt::{HuntPhase, HuntScope, RegionalHuntReport},
    parse_archetype_code,
    webcams::find_nearest_webcams,
    DayLightWindow, LightArchetypeId, LightPhase, WeatherEngine, WeatherReport,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tokio::sync::{Notify, Semaphore};
use tower_http::{compression::CompressionLayer, cors::CorsLayer};

#[derive(Parser, Debug)]
#[command(
    name = "photoplanner-server",
    about = "Thin Rust Edge API & Tile Caching Server for PhotoPlanner Desktop & Mobile"
)]
struct Cli {
    /// Listen address (e.g. 0.0.0.0:8787 or 127.0.0.1:8787)
    #[arg(long, default_value = "127.0.0.1:8787")]
    bind: SocketAddr,
    /// Pre-warm Tier-2 HRRR 3 km forecasts for flagship US corridors on startup & every 50 min
    #[arg(long)]
    prewarm: bool,
}

struct LruEntry<V> {
    inserted: Instant,
    last_access: AtomicU64,
    val: Arc<V>,
}

/// Bounded-capacity true-LRU TTL response cache storing `Arc<V>` (zero deep-clone overhead on hits!)
/// with atomic hit/miss telemetry for controlling upstream API costs.
struct TtlCache<V> {
    max_entries: usize,
    ttl_secs: u64,
    access_seq: AtomicU64,
    entries: RwLock<HashMap<String, LruEntry<V>>>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl<V> TtlCache<V> {
    fn new(max_entries: usize, ttl_secs: u64) -> Self {
        Self {
            max_entries: max_entries.max(8),
            ttl_secs,
            access_seq: AtomicU64::new(1),
            entries: RwLock::new(HashMap::new()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    fn get(&self, key: &str) -> Option<Arc<V>> {
        if let Ok(guard) = self.entries.read() {
            if let Some(entry) = guard.get(key) {
                if entry.inserted.elapsed().as_secs() < self.ttl_secs {
                    let seq = self.access_seq.fetch_add(1, Ordering::Relaxed);
                    entry.last_access.store(seq, Ordering::Relaxed);
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    return Some(Arc::clone(&entry.val));
                }
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    fn put(&self, key: String, val: V) -> Arc<V> {
        let arc_v = Arc::new(val);
        let seq = self.access_seq.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut guard) = self.entries.write() {
            if guard.len() >= self.max_entries && !guard.contains_key(&key) {
                // Evict expired entries first; if still full, evict least-recently-used entry
                guard.retain(|_, e| e.inserted.elapsed().as_secs() < self.ttl_secs);
                if guard.len() >= self.max_entries {
                    if let Some(lru_k) = guard
                        .iter()
                        .min_by_key(|(_, e)| e.last_access.load(Ordering::Relaxed))
                        .map(|(k, _)| k.clone())
                    {
                        guard.remove(&lru_k);
                    }
                }
            }
            guard.insert(
                key,
                LruEntry {
                    inserted: Instant::now(),
                    last_access: AtomicU64::new(seq),
                    val: Arc::clone(&arc_v),
                },
            );
        }
        arc_v
    }

    fn stats(&self) -> CacheBucketStats {
        let hits = self.hits.load(Ordering::Relaxed);
        let misses = self.misses.load(Ordering::Relaxed);
        let total = hits + misses;
        CacheBucketStats {
            entries: self.entries.read().map(|g| g.len()).unwrap_or(0),
            max_entries: self.max_entries,
            ttl_secs: self.ttl_secs,
            hits,
            misses,
            hit_rate_pct: if total > 0 {
                ((hits as f64 / total as f64) * 1000.0).round() / 10.0
            } else {
                0.0
            },
        }
    }
}

#[derive(Serialize)]
struct CacheBucketStats {
    entries: usize,
    max_entries: usize,
    ttl_secs: u64,
    hits: u64,
    misses: u64,
    hit_rate_pct: f64,
}

/// Async singleflight gate so concurrent cold-miss requests coalesce onto a single upstream call.
struct AsyncSingleflight {
    inflight: Mutex<HashMap<String, Arc<Notify>>>,
}

impl AsyncSingleflight {
    fn new() -> Self {
        Self {
            inflight: Mutex::new(HashMap::new()),
        }
    }

    /// Returns `Ok(guard)` if caller is the leader, or `Err(notify)` if caller should wait.
    fn try_begin(&self, key: &str) -> Result<SingleflightGuard<'_>, Arc<Notify>> {
        let mut map = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(key) {
            return Err(Arc::clone(existing));
        }
        let n = Arc::new(Notify::new());
        map.insert(key.to_string(), Arc::clone(&n));
        Ok(SingleflightGuard {
            sf: self,
            key: key.to_string(),
            notify: n,
        })
    }
}

struct SingleflightGuard<'a> {
    sf: &'a AsyncSingleflight,
    key: String,
    notify: Arc<Notify>,
}

impl Drop for SingleflightGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut map) = self.sf.inflight.lock() {
            map.remove(&self.key);
        }
        self.notify.notify_waiters();
    }
}

struct AppState {
    started_at: Instant,
    cache_dir: PathBuf,
    trails_cache_dir: PathBuf,
    tile_cache: Arc<TilePyramidCache>,
    forecast_cache: TtlCache<WeatherReport>,
    hunt_cache: TtlCache<RegionalHuntReport>,
    geocode_cache: TtlCache<Vec<PlaceSearchResult>>,
    trails_cache: TtlCache<Vec<pp_trails::TrailRouteRecord>>,
    trailheads_cache: TtlCache<Vec<TrailheadPoi>>,
    webcams_cache: TtlCache<Vec<pp_weather::webcams::WebcamCandidate>>,
    astro_cache: TtlCache<pp_weather::calendar::AstroCalendarReport>,
    vantages_cache: TtlCache<VantagesApiResponse>,
    forecast_sf: AsyncSingleflight,
    tier2_sem: Arc<Semaphore>,
    tier2_inflight: Mutex<HashSet<String>>,
    prewarm_done: RwLock<usize>,
}

// Prewarmer runs every 50 min (3000 s) < FORECAST_TTL_SECS (3900 s) so flagships NEVER expire mid-cycle!
const FORECAST_TTL_SECS: u64 = 3900; // 65 minutes
const PREWARM_INTERVAL_SECS: u64 = 3000; // 50 minutes
const HUNT_TTL_SECS: u64 = 900; // 15 minutes
const GEOCODE_TTL_SECS: u64 = 604_800; // 7 days
const TRAILS_TTL_SECS: u64 = 86_400; // 24 hours (protects OSM Overpass / USGS quotas)
const WEBCAMS_TTL_SECS: u64 = 900; // 15 minutes
const ASTRO_TTL_SECS: u64 = 21_600; // 6 hours
const VANTAGES_TTL_SECS: u64 = 1800; // 30 minutes

fn validate_lat_lon(lat: f64, lon: f64) -> Result<(), (StatusCode, String)> {
    if !lat.is_finite() || !lon.is_finite() || !(-90.0..=90.0).contains(&lat) || !(-180.0..=180.0).contains(&lon) {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("Invalid coordinates: lat={}, lon={}", lat, lon),
        ));
    }
    Ok(())
}

fn validate_elev_m(elev_m: f64) -> Result<f64, (StatusCode, String)> {
    if !elev_m.is_finite() || !(-500.0..=9000.0).contains(&elev_m) {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("Invalid elev_m={} (must be -500..=9000)", elev_m),
        ));
    }
    Ok(elev_m)
}

fn validate_date_param(date: &str) -> Result<(), (StatusCode, String)> {
    if validate_iso_date(date).is_none() {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("Invalid date '{}' (expected YYYY-MM-DD)", date),
        ));
    }
    Ok(())
}

fn validate_tile_coords(z: u32, x: u32, y: u32) -> bool {
    if z > 16 {
        return false;
    }
    let limit = 1u32 << z;
    x < limit && y < limit
}

/// Quantizes `(lat, lon, elev_m, date, hour)` into a cache key (~2.2 km grid + 50 m elevation bands)
/// so mountain summits (e.g. Half Dome 2694 m) and adjacent valleys (1200 m) never collide!
fn quantize_forecast_key(lat: f64, lon: f64, elev_m: f64, date: &str, hour: usize) -> String {
    let qlat = (lat * 50.0).round() / 50.0; // ~2.2 km grid cell
    let qlon = (lon * 50.0).round() / 50.0;
    let qelev = ((elev_m / 50.0).round() as i32) * 50;
    format!("{:.2}_{:.2}_e{}_{}_{:02}", qlat, qlon, qelev, date, hour.min(23))
}

fn json_with_cache_header<T: Serialize>(
    val: T,
    hit: bool,
    max_age_secs: u64,
) -> axum::response::Response {
    let cc = format!("public, max-age={}", max_age_secs);
    (
        StatusCode::OK,
        [
            (
                header::HeaderName::from_static("x-cache"),
                if hit { "HIT".to_string() } else { "MISS".to_string() },
            ),
            (header::CACHE_CONTROL, cc),
        ],
        Json(val),
    )
        .into_response()
}

/// Strips heavy GPU slab/LUT/satellite pixel buffers for lightweight mobile `?compact=1` payloads.
fn make_compact_report(rep: &WeatherReport) -> WeatherReport {
    let mut c = rep.clone();
    c.corridor_lut = None;
    c.corridor_slab = None;
    if let Some(ref mut g) = c.goes_nowcast {
        g.radar_rgba.clear();
        g.radar_dim = 0;
        g.decoded_field = None;
    }
    c
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    version: &'static str,
    uptime_secs: u64,
    tile_source: String,
    cached_forecasts: usize,
    cached_hunts: usize,
    cached_trails: usize,
    upstream_calls_saved: u64,
    ram_tiles_elev: usize,
    ram_tiles_img: usize,
    prewarmed_corridors: usize,
}

#[derive(Serialize)]
struct CacheStatsResponse {
    uptime_secs: u64,
    total_hits: u64,
    total_misses: u64,
    overall_hit_rate_pct: f64,
    forecasts: CacheBucketStats,
    hunts: CacheBucketStats,
    trails: CacheBucketStats,
    geocode: CacheBucketStats,
    webcams: CacheBucketStats,
    astro: CacheBucketStats,
}

async fn handle_health(State(st): State<Arc<AppState>>) -> Json<HealthResponse> {
    let (re, ri) = st.tile_cache.ram_tile_counts();
    let fs = st.forecast_cache.stats();
    let hs = st.hunt_cache.stats();
    let ts = st.trails_cache.stats();
    let saved = fs.hits
        + hs.hits
        + ts.hits
        + st.geocode_cache.stats().hits
        + st.webcams_cache.stats().hits
        + st.astro_cache.stats().hits;
    let pw = st.prewarm_done.read().map(|g| *g).unwrap_or(0);
    Json(HealthResponse {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
        uptime_secs: st.started_at.elapsed().as_secs(),
        tile_source: st.tile_cache.config.source_label.clone(),
        cached_forecasts: fs.entries,
        cached_hunts: hs.entries,
        cached_trails: ts.entries,
        upstream_calls_saved: saved,
        ram_tiles_elev: re,
        ram_tiles_img: ri,
        prewarmed_corridors: pw,
    })
}

async fn handle_stats(State(st): State<Arc<AppState>>) -> Json<CacheStatsResponse> {
    let forecasts = st.forecast_cache.stats();
    let hunts = st.hunt_cache.stats();
    let trails = st.trails_cache.stats();
    let geocode = st.geocode_cache.stats();
    let webcams = st.webcams_cache.stats();
    let astro = st.astro_cache.stats();
    let total_hits =
        forecasts.hits + hunts.hits + trails.hits + geocode.hits + webcams.hits + astro.hits;
    let total_misses = forecasts.misses
        + hunts.misses
        + trails.misses
        + geocode.misses
        + webcams.misses
        + astro.misses;
    let total = total_hits + total_misses;
    Json(CacheStatsResponse {
        uptime_secs: st.started_at.elapsed().as_secs(),
        total_hits,
        total_misses,
        overall_hit_rate_pct: if total > 0 {
            ((total_hits as f64 / total as f64) * 1000.0).round() / 10.0
        } else {
            0.0
        },
        forecasts,
        hunts,
        trails,
        geocode,
        webcams,
        astro,
    })
}

#[derive(Deserialize)]
struct ForecastQuery {
    lat: f64,
    lon: f64,
    elev_m: Option<f64>,
    date: Option<String>,
    hour: Option<usize>,
    compact: Option<bool>,
}

async fn handle_forecast(
    State(st): State<Arc<AppState>>,
    Query(q): Query<ForecastQuery>,
) -> impl IntoResponse {
    if let Err(err) = validate_lat_lon(q.lat, q.lon) {
        return err.into_response();
    }
    let elev_m = match validate_elev_m(q.elev_m.unwrap_or(1500.0)) {
        Ok(e) => e,
        Err(err) => return err.into_response(),
    };
    let date_str = q
        .date
        .unwrap_or_else(|| Utc::now().format("%Y-%m-%d").to_string());
    if let Err(err) = validate_date_param(&date_str) {
        return err.into_response();
    }
    let hour = q.hour.unwrap_or(17).min(23);
    let compact = q.compact.unwrap_or(false);
    let key = quantize_forecast_key(q.lat, q.lon, elev_m, &date_str, hour);

    // 1. Instant RAM cache hit (<2 ms, zero deep clone unless compact mode requested!)
    if let Some(rep) = st.forecast_cache.get(&key) {
        return if compact {
            json_with_cache_header(make_compact_report(&rep), true, 300)
        } else {
            json_with_cache_header(rep.as_ref(), true, 300)
        };
    }

    // 2. Singleflight coalescing: if another request is already computing this key, await it and hit cache!
    let _sf_guard = loop {
        match st.forecast_sf.try_begin(&key) {
            Ok(g) => break g,
            Err(notify) => {
                notify.notified().await;
                if let Some(rep) = st.forecast_cache.get(&key) {
                    return if compact {
                        json_with_cache_header(make_compact_report(&rep), true, 300)
                    } else {
                        json_with_cache_header(rep.as_ref(), true, 300)
                    };
                }
            }
        }
    };

    // 3. Cold miss: compute Tier-1 fast (~300ms), cache & return immediately, then queue bounded Tier-2 HRRR upgrade!
    let cache_dir = st.cache_dir.clone();
    let lat = q.lat;
    let lon = q.lon;
    let d_clone = date_str.clone();
    let res = tokio::task::spawn_blocking(move || {
        let engine = WeatherEngine::new(cache_dir);
        engine.fetch_tier1_fast(lat, lon, elev_m, &d_clone, hour, None)
    })
    .await;

    match res {
        Ok(Ok(rep1)) => {
            let cached = st.forecast_cache.put(key.clone(), rep1);
            // Deduplicated, semaphore-bounded background Tier-2 HRRR 3 km + Corridor LUT upgrade
            let should_spawn = st
                .tier2_inflight
                .lock()
                .map(|mut set| set.insert(key.clone()))
                .unwrap_or(false);
            if should_spawn {
                let st_bg = Arc::clone(&st);
                let rep_bg = (*cached).clone();
                let key_bg = key.clone();
                tokio::spawn(async move {
                    let _permit = st_bg.tier2_sem.clone().acquire_owned().await;
                    let st_inner = Arc::clone(&st_bg);
                    let key_inner = key_bg.clone();
                    let _ = tokio::task::spawn_blocking(move || {
                        let srtm_dir = default_srtm_cache_dir();
                        let terrain = open_terrain_for_location(lat, lon, 28_000.0, &srtm_dir);
                        let engine = WeatherEngine::new(st_inner.cache_dir.clone());
                        let rep2 = engine.upgrade_to_tier2_hrrr(rep_bg, &terrain);
                        st_inner.forecast_cache.put(key_inner, rep2);
                    })
                    .await;
                    if let Ok(mut set) = st_bg.tier2_inflight.lock() {
                        set.remove(&key_bg);
                    }
                });
            }
            if compact {
                json_with_cache_header(make_compact_report(&cached), false, 60)
            } else {
                json_with_cache_header(cached.as_ref(), false, 60)
            }
        }
        Ok(Err(e)) => (StatusCode::BAD_GATEWAY, format!("Forecast error: {}", e)).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Task error: {}", e)).into_response(),
    }
}

#[derive(Deserialize)]
struct HuntQuery {
    lat: f64,
    lon: f64,
    scope: Option<String>,
    date: Option<String>,
    phase: Option<String>,
    archetype: Option<String>,
}

async fn handle_hunt(
    State(st): State<Arc<AppState>>,
    Query(q): Query<HuntQuery>,
) -> impl IntoResponse {
    if let Err(err) = validate_lat_lon(q.lat, q.lon) {
        return err.into_response();
    }
    let date_str = q
        .date
        .unwrap_or_else(|| Utc::now().format("%Y-%m-%d").to_string());
    if let Err(err) = validate_date_param(&date_str) {
        return err.into_response();
    }
    let scope_str = q.scope.unwrap_or_else(|| "radius:150".to_string());
    let scope = match parse_hunt_scope_param_strict(&scope_str) {
        Ok(s) => s,
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };
    let phase = match q.phase.as_deref() {
        Some("sunrise") => HuntPhase::Sunrise,
        Some("sunset") | None => HuntPhase::Sunset,
        Some(other) => {
            return (
                StatusCode::BAD_REQUEST,
                format!("Invalid phase '{}' (expected sunrise|sunset)", other),
            )
                .into_response();
        }
    };
    let target_archetype = match q.archetype.as_deref().map(str::trim).filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("any")) {
        None => None,
        Some(code) => match pp_weather::parse_archetype_code(code) {
            Some(a) => Some(a),
            None => {
                return (
                    StatusCode::BAD_REQUEST,
                    format!(
                        "Invalid archetype '{}' (expected filtered_gold|clearing_storm|atmospheric_diffusion|high_thin_veil|giant_softbox|blue_hour|harsh_sun)",
                        code
                    ),
                )
                    .into_response();
            }
        },
    };
    let arch_key = target_archetype.map(|a| a.code()).unwrap_or("any");
    let key = match scope {
        HuntScope::Region(r) => format!("reg_{}_{}_{:?}_{}", r.code(), date_str, phase, arch_key),
        HuntScope::RadiusMiles(mi) => {
            format!(
                "rad_{}_{:.1}_{:.1}_{}_{:?}_{}",
                mi, q.lat, q.lon, date_str, phase, arch_key
            )
        }
    };

    if let Some(rep) = st.hunt_cache.get(&key) {
        return json_with_cache_header(rep.as_ref(), true, 300);
    }

    let cache_dir = st.cache_dir.clone();
    let lat = q.lat;
    let lon = q.lon;
    let res = tokio::task::spawn_blocking(move || {
        pp_weather::hunt::run_regional_light_hunt_for_archetype(
            lat,
            lon,
            scope,
            &date_str,
            phase,
            target_archetype,
            &cache_dir,
        )
    })
    .await;

    match res {
        Ok(Ok(rep)) => {
            let cached = st.hunt_cache.put(key, rep);
            json_with_cache_header(cached.as_ref(), false, 300)
        }
        Ok(Err(e)) => (StatusCode::BAD_GATEWAY, format!("Hunt error: {}", e)).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Task error: {}", e)).into_response(),
    }
}

#[derive(Deserialize)]
struct GeocodeQuery {
    q: String,
    kind: Option<String>,
    lat: Option<f64>,
    lon: Option<f64>,
}

async fn handle_geocode(
    State(st): State<Arc<AppState>>,
    Query(q): Query<GeocodeQuery>,
) -> impl IntoResponse {
    let trimmed = q.q.trim();
    if trimmed.is_empty() || trimmed.len() > 160 {
        return (StatusCode::BAD_REQUEST, "Query must be 1..=160 characters").into_response();
    }
    let near = match (q.lat, q.lon) {
        (Some(la), Some(lo)) => {
            if let Err(err) = validate_lat_lon(la, lo) {
                return err.into_response();
            }
            Some((la, lo))
        }
        _ => None,
    };
    let kind_norm = q
        .kind
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("all"))
        .map(|s| s.to_lowercase());
    let key = format!(
        "{}_{}_{}",
        trimmed.to_lowercase(),
        kind_norm.as_deref().unwrap_or("all"),
        near.map(|(a, b)| format!("{:.1}_{:.1}", a, b))
            .unwrap_or_default()
    );
    if let Some(list) = st.geocode_cache.get(&key) {
        return json_with_cache_header(list.as_ref(), true, 3600);
    }
    let cache_dir = st.cache_dir.clone();
    let query = trimmed.to_string();
    let kind_c = kind_norm.clone();
    let res = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<PlaceSearchResult>> {
        let mut combined =
            search_places_filtered(&query, kind_c.as_deref(), near, &cache_dir).unwrap_or_default();
        // Fuse instant local TrailBinder / built-in trailhead matches!
        if let Ok(db) = open_default_recreation_db() {
            if let Ok(ths) = db.search_trailheads(&query, 6) {
                for th in ths {
                    combined.push(PlaceSearchResult {
                        name: th.name,
                        admin1: th.nearest_trail_name.unwrap_or_default(),
                        country: "United States".to_string(),
                        lat: th.lat,
                        lon: th.lon,
                        elevation_m: th.elevation_m,
                        kind: "trailhead".to_string(),
                        source: th.source,
                    });
                }
            }
        }
        Ok(merge_and_rank_places(
            combined,
            &query,
            kind_c.as_deref(),
            near,
        ))
    })
    .await;
    match res {
        Ok(Ok(list)) => {
            let cached = st.geocode_cache.put(key, list);
            json_with_cache_header(cached.as_ref(), false, 3600)
        }
        Ok(Err(e)) => (StatusCode::BAD_GATEWAY, format!("Geocode error: {}", e)).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Task error: {}", e)).into_response(),
    }
}

#[derive(Deserialize)]
struct TrailheadsQuery {
    q: Option<String>,
    lat: Option<f64>,
    lon: Option<f64>,
    radius_km: Option<f64>,
}

async fn handle_trailheads(
    State(st): State<Arc<AppState>>,
    Query(q): Query<TrailheadsQuery>,
) -> impl IntoResponse {
    let near = match (q.lat, q.lon) {
        (Some(la), Some(lo)) => {
            if let Err(err) = validate_lat_lon(la, lo) {
                return err.into_response();
            }
            Some((la, lo))
        }
        _ => None,
    };
    let keyword = q
        .q
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    if keyword.is_none() && near.is_none() {
        return (
            StatusCode::BAD_REQUEST,
            "Provide either ?q=<keyword> or ?lat=<lat>&lon=<lon>",
        )
            .into_response();
    }

    let radius_km = q.radius_km.unwrap_or(10.5).clamp(1.0, 25.0);
    let key = format!(
        "th_{}_{}_{:.1}",
        keyword.as_deref().unwrap_or("near").to_lowercase(),
        near.map(|(a, b)| format!("{:.2}_{:.2}", a, b))
            .unwrap_or_default(),
        radius_km
    );
    if let Some(cached) = st.trailheads_cache.get(&key) {
        return json_with_cache_header(cached.as_ref(), true, 3600);
    }

    let cache_dir = st.cache_dir.clone();
    let tcache = st.trails_cache_dir.clone();
    let tile_cache = Arc::clone(&st.tile_cache);
    let res = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<TrailheadPoi>> {
        let db = open_default_recreation_db()?;
        let surf = TerrariumElevationSurface::new(tile_cache, 12);

        if let Some(kw) = keyword {
            let mut out = db.search_trailheads(&kw, 12).unwrap_or_default();
            if let Ok(places) = search_places_filtered(&kw, Some("trailhead"), near, &cache_dir) {
                for p in places {
                    if out.iter().any(|e| {
                        pp_trails::haversine_m(e.lat, e.lon, p.lat, p.lon) < 120.0
                            && e.name.eq_ignore_ascii_case(&p.name)
                    }) {
                        continue;
                    }
                    let elev_m = if p.elevation_m.abs() > 1.0 {
                        p.elevation_m
                    } else {
                        let z = surf.elevation_m(p.lat, p.lon);
                        if z.is_finite() { z } else { 0.0 }
                    };
                    out.push(TrailheadPoi {
                        id: format!("GEO_{:.4}_{:.4}", p.lat, p.lon),
                        name: p.name,
                        kind: p.kind,
                        lat: p.lat,
                        lon: p.lon,
                        elevation_m: elev_m,
                        source: p.source,
                        parking_available: true,
                        nearest_trail_name: if p.admin1.is_empty() {
                            None
                        } else {
                            Some(p.admin1)
                        },
                        nearest_trail_miles: None,
                        nearest_trail_gain_ft: None,
                        estimated_hike_minutes: None,
                    });
                }
            }
            out.truncate(20);
            return Ok(out);
        }

        let (lat, lon) = near.unwrap();
        Ok(discover_trailheads_near(
            &db,
            lat,
            lon,
            radius_km,
            Some(&surf),
            &tcache,
        ))
    })
    .await;

    match res {
        Ok(Ok(list)) => {
            let cached = st.trailheads_cache.put(key, list);
            json_with_cache_header(cached.as_ref(), false, 3600)
        }
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Trailheads error: {}", e)).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Task error: {}", e)).into_response(),
    }
}

#[derive(Deserialize)]
struct TrailsQuery {
    lat: f64,
    lon: f64,
    radius_km: Option<f64>,
}

async fn handle_trails(
    State(st): State<Arc<AppState>>,
    Query(q): Query<TrailsQuery>,
) -> impl IntoResponse {
    if let Err(err) = validate_lat_lon(q.lat, q.lon) {
        return err.into_response();
    }
    let radius_km = q.radius_km.unwrap_or(10.5).clamp(1.0, 30.0);
    let key = format!("{:.2}_{:.2}_{:.1}", q.lat, q.lon, radius_km);
    if let Some(routes) = st.trails_cache.get(&key) {
        return json_with_cache_header(routes.as_ref(), true, 3600);
    }
    let tcache = st.trails_cache_dir.clone();
    let tile_cache = Arc::clone(&st.tile_cache);
    let lat = q.lat;
    let lon = q.lon;
    let res = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        let db = open_default_recreation_db()?;
        let surf = TerrariumElevationSurface::new(tile_cache, 12);
        Ok(discover_routes_for_location(
            &db,
            lat,
            lon,
            radius_km,
            Some(&surf),
            &tcache,
        ))
    })
    .await;
    match res {
        Ok(Ok(routes)) => {
            let cached = st.trails_cache.put(key, routes);
            json_with_cache_header(cached.as_ref(), false, 3600)
        }
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Trails error: {}", e)).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Task error: {}", e)).into_response(),
    }
}

#[derive(Deserialize)]
struct WebcamsQuery {
    lat: f64,
    lon: f64,
}

async fn handle_webcams(
    State(st): State<Arc<AppState>>,
    Query(q): Query<WebcamsQuery>,
) -> impl IntoResponse {
    if let Err(err) = validate_lat_lon(q.lat, q.lon) {
        return err.into_response();
    }
    let key = format!("{:.2}_{:.2}", q.lat, q.lon);
    if let Some(list) = st.webcams_cache.get(&key) {
        return json_with_cache_header(list.as_ref(), true, 300);
    }
    let cache_dir = st.cache_dir.clone();
    let lat = q.lat;
    let lon = q.lon;
    let res =
        tokio::task::spawn_blocking(move || find_nearest_webcams(lat, lon, 90.0, 6, &cache_dir))
            .await;
    match res {
        Ok(list) => {
            let cached = st.webcams_cache.put(key, list);
            json_with_cache_header(cached.as_ref(), false, 300)
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Task error: {}", e)).into_response(),
    }
}

#[derive(Deserialize)]
struct AstroQuery {
    lat: f64,
    lon: f64,
    date: Option<String>,
    name: Option<String>,
}

async fn handle_astro(
    State(st): State<Arc<AppState>>,
    Query(q): Query<AstroQuery>,
) -> impl IntoResponse {
    if let Err(err) = validate_lat_lon(q.lat, q.lon) {
        return err.into_response();
    }
    let date_str = q
        .date
        .unwrap_or_else(|| Utc::now().format("%Y-%m-%d").to_string());
    if let Err(err) = validate_date_param(&date_str) {
        return err.into_response();
    }
    let name = q
        .name
        .unwrap_or_else(|| "Custom Peak".to_string())
        .trim()
        .to_string();
    let key = format!("{:.2}_{:.2}_{}_{}", q.lat, q.lon, date_str, name.to_lowercase());
    if let Some(rep) = st.astro_cache.get(&key) {
        return json_with_cache_header(rep.as_ref(), true, 3600);
    }
    let lat = q.lat;
    let lon = q.lon;
    let res = tokio::task::spawn_blocking(move || {
        let srtm_dir = default_srtm_cache_dir();
        let terrain = open_terrain_for_location(lat, lon, 28_000.0, &srtm_dir);
        compute_astro_and_annual_calendar(&terrain, &name, lat, lon, &date_str)
    })
    .await;
    match res {
        Ok(rep) => {
            let cached = st.astro_cache.put(key, rep);
            json_with_cache_header(cached.as_ref(), false, 3600)
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Task error: {}", e)).into_response(),
    }
}

async fn handle_tile(
    State(st): State<Arc<AppState>>,
    AxumPath((layer, z, x, y)): AxumPath<(String, u32, u32, u32)>,
) -> impl IntoResponse {
    if !validate_tile_coords(z, x, y) {
        return (StatusCode::BAD_REQUEST, "Invalid tile coordinates").into_response();
    }
    if !matches!(layer.as_str(), "elevation" | "imagery") {
        return (StatusCode::BAD_REQUEST, "Invalid tile layer").into_response();
    }
    let tc = Arc::clone(&st.tile_cache);
    let layer_c = layer.clone();
    let res = tokio::task::spawn_blocking(move || match layer_c.as_str() {
        "elevation" => tc
            .fetch_elevation_raw_bytes(z, x, y)
            .map(|b| ("image/png", b)),
        "imagery" => tc
            .fetch_imagery_raw_bytes(z, x, y)
            .map(|b| ("image/jpeg", b)),
        _ => None,
    })
    .await;

    match res {
        Ok(Some((ct, bytes))) => (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, ct),
                (header::CACHE_CONTROL, "public, max-age=604800"),
            ],
            bytes,
        )
            .into_response(),
        Ok(None) => (StatusCode::NOT_FOUND, "Tile not found").into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Tile err: {}", e)).into_response(),
    }
}

#[derive(Deserialize)]
struct FieldReportQuery {
    spot: String,
}

async fn handle_get_field_reports(
    State(st): State<Arc<AppState>>,
    Query(q): Query<FieldReportQuery>,
) -> impl IntoResponse {
    let spot = q.spot.trim().to_string();
    if spot.is_empty() || spot.len() > 160 {
        return (StatusCode::BAD_REQUEST, "Invalid spot parameter").into_response();
    }
    let cache_dir = st.cache_dir.clone();
    let res =
        tokio::task::spawn_blocking(move || summarize_local_field_reports(&cache_dir, &spot)).await;
    match res {
        Ok(Ok(sum)) => (StatusCode::OK, Json(sum)).into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, format!("DB err: {}", e)).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Task err: {}", e)).into_response(),
    }
}

async fn handle_post_field_report(
    State(st): State<Arc<AppState>>,
    Json(p): Json<FieldReportPayload>,
) -> impl IntoResponse {
    if let Err(err) = validate_lat_lon(p.lat, p.lon) {
        return err.into_response();
    }
    if let Err(err) = validate_date_param(&p.date_str) {
        return err.into_response();
    }
    let spot = p.spot_name.trim();
    if spot.is_empty() || spot.len() > 160 {
        return (StatusCode::BAD_REQUEST, "Invalid spot_name").into_response();
    }
    let out_low = p.outcome.trim().to_lowercase();
    let crowd_low = p.crowd.trim().to_lowercase();
    if !matches!(out_low.as_str(), "epic" | "partial" | "bust") {
        return (
            StatusCode::BAD_REQUEST,
            "Invalid outcome (expected epic|partial|bust)",
        )
            .into_response();
    }
    if !matches!(crowd_low.as_str(), "empty" | "moderate" | "packed") {
        return (
            StatusCode::BAD_REQUEST,
            "Invalid crowd (expected empty|moderate|packed)",
        )
            .into_response();
    }

    let cache_dir = st.cache_dir.clone();
    let res = tokio::task::spawn_blocking(move || {
        submit_local_field_report(
            &cache_dir,
            &p.spot_name,
            p.lat,
            p.lon,
            &p.date_str,
            &out_low,
            &crowd_low,
        )
    })
    .await;
    match res {
        Ok(Ok(sum)) => (StatusCode::OK, Json(sum)).into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, format!("DB err: {}", e)).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Task err: {}", e)).into_response(),
    }
}

#[derive(Deserialize)]
struct VantagesQuery {
    lat: f64,
    lon: f64,
    date: Option<String>,
    hour: Option<usize>,
    archetype: Option<String>,
    limit: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ApiVantageSpot {
    rank: usize,
    label: String,
    lat: f64,
    lon: f64,
    elev_m: f32,
    slope_deg: f32,
    prominence_m: f32,
    dist_to_subject_mi: f32,
    bearing_from_subject_deg: f32,
    recommended_focal_mm: u16,
    raking_light_pct: u8,
    lit_face_pct: u8,
    fog_clearance_ft: Option<i32>,
    score: u8,
    matched_archetype: LightArchetypeId,
    light_angle_label: String,
    reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct VantagesApiResponse {
    target_lat: f64,
    target_lon: f64,
    target_elev_m: f32,
    date_str: String,
    local_hour: usize,
    matched_archetype: LightArchetypeId,
    horizon_ring_max_deg: f32,
    #[serde(default)]
    horizon_ring_deg: Vec<f32>,
    light_script: SubjectLightScript,
    vantages: Vec<ApiVantageSpot>,
}

fn score_api_vantage_for_archetype(
    archetype: LightArchetypeId,
    raking: f32,
    lit_frac: f32,
    flatness: f32,
    vis_frac: f32,
    dist_mi: f32,
    prominence_m: f32,
    fog_clearance_ft: Option<i32>,
) -> (u8, String) {
    let mut s = 42.0_f32 + vis_frac * 22.0 + prominence_m.clamp(-10.0, 60.0) * 0.14;
    let reason = match archetype {
        LightArchetypeId::FilteredGold => {
            s += raking * 34.0 + lit_frac * 14.0 - flatness * 12.0;
            if fog_clearance_ft.is_some_and(|ft| ft >= 150) {
                s += 8.0;
            }
            format!(
                "{}% grazing 3D sidelight across subject face ({:.1} mi)",
                (raking * 100.0).round() as u8,
                dist_mi
            )
        }
        LightArchetypeId::ClearingStorm => {
            s += raking * 24.0 + lit_frac * 12.0 + prominence_m.clamp(0.0, 80.0) * 0.12;
            format!(
                "Commanding cross-lit storm overlook ({:.1} mi, {:.0} m prominence)",
                dist_mi, prominence_m
            )
        }
        LightArchetypeId::AtmosphericDiffusion => {
            if let Some(ft) = fog_clearance_ft {
                if ft >= 120 {
                    s += 28.0;
                    format!("Above fog lid (+{} ft) looking over low mist", ft)
                } else {
                    s -= 16.0;
                    format!("Near/inside valley fog layer ({:+} ft vs lid)", ft)
                }
            } else {
                s += prominence_m.clamp(0.0, 90.0) * 0.25;
                format!("Elevated overlook for atmospheric depth ({:.1} mi)", dist_mi)
            }
        }
        LightArchetypeId::GiantSoftbox => {
            if (0.20..=1.65).contains(&dist_mi) {
                s += 24.0;
            } else if dist_mi > 3.5 {
                s -= 12.0;
            }
            format!(
                "Intimate softbox framing ({:.2} mi) — lush even diffuse relief",
                dist_mi
            )
        }
        LightArchetypeId::HighThinVeil => {
            s += raking * 20.0 + lit_frac * 10.0;
            format!(
                "Soft scrim sidelight ({}% rake) with controlled highlights",
                (raking * 100.0).round() as u8
            )
        }
        LightArchetypeId::BlueHour => {
            s += prominence_m.clamp(0.0, 70.0) * 0.20 + vis_frac * 10.0;
            format!(
                "Clean twilight horizon vantage ({:.1} mi, {:.0}% open sightline)",
                dist_mi,
                vis_frac * 100.0
            )
        }
        LightArchetypeId::HarshSun => {
            s += raking * 16.0 - flatness * 16.0;
            format!(
                "Side-angled vantage minimizing midday glare ({:.1} mi)",
                dist_mi
            )
        }
    };
    (s.round().clamp(1.0, 100.0) as u8, reason)
}

async fn handle_vantages(
    State(st): State<Arc<AppState>>,
    Query(q): Query<VantagesQuery>,
) -> impl IntoResponse {
    if let Err(e) = validate_lat_lon(q.lat, q.lon) {
        return e.into_response();
    }
    let date_str = match q.date {
        Some(d) => match validate_iso_date(&d) {
            Some(valid) => valid.format("%Y-%m-%d").to_string(),
            None => return (StatusCode::BAD_REQUEST, format!("Invalid ISO date '{}'", d)).into_response(),
        },
        None => Utc::now().format("%Y-%m-%d").to_string(),
    };
    let hour = q.hour.unwrap_or(17).min(23);
    let limit = q.limit.unwrap_or(6).clamp(1, 12);
    let requested_arch = match q.archetype.as_deref() {
        Some(raw) if !raw.trim().is_empty() => match parse_archetype_code(raw) {
            Some(a) => Some(a),
            None => {
                return (
                    StatusCode::BAD_REQUEST,
                    format!("Unknown archetype '{}'", raw),
                )
                    .into_response()
            }
        },
        _ => None,
    };
    let key = format!(
        "vant_v1:{:.3}:{:.3}:{}:{}:{:?}:{}",
        q.lat, q.lon, date_str, hour, requested_arch, limit
    );
    if let Some(hit) = st.vantages_cache.get(&key) {
        return (StatusCode::OK, Json((*hit).clone())).into_response();
    }

    let st_c = Arc::clone(&st);
    let res = tokio::task::spawn_blocking(move || -> anyhow::Result<VantagesApiResponse> {
        let srtm_dir = default_srtm_cache_dir();
        let terrain = open_terrain_for_location(q.lat, q.lon, 24_000.0, &srtm_dir);
        let tile_surf = TerrariumElevationSurface::new(Arc::clone(&st_c.tile_cache), 11);
        let scene = TerrainSceneData::from_elevation_fn(q.lat, q.lon, 22_000.0, 224, |la, lo| {
            let z = tile_surf.elevation_m(la, lo);
            if z.is_finite() && z.abs() > 0.01 {
                z
            } else {
                terrain.elevation_m(la, lo)
            }
        });
        let target_elev_m = scene.center_elev_m;
        let ring = scene.compute_horizon_ring_360(q.lat, q.lon);
        let horizon_ring_max_deg = ring.iter().copied().fold(0.0_f32, f32::max);

        let engine = WeatherEngine::new(st_c.cache_dir.clone());
        let wx_opt = engine
            .fetch_tier1_fast(q.lat, q.lon, target_elev_m as f64, &date_str, hour, Some(&terrain))
            .ok();
        let utc_off = wx_opt
            .as_ref()
            .map(|r| r.utc_offset_seconds)
            .unwrap_or_else(|| ((q.lon / 15.0).round() as i32) * 3600);
        let matched_arch = requested_arch.unwrap_or_else(|| {
            wx_opt
                .as_ref()
                .and_then(|r| r.verdict.light_archetypes.as_ref().map(|a| a.dominant))
                .unwrap_or(LightArchetypeId::FilteredGold)
        });
        let fog_lid_m: Option<f32> = wx_opt.as_ref().and_then(|r| {
            let has_fog = r.surface.cloud_low_pct >= 55.0
                || r.surface.visibility_m < 8000.0
                || matched_arch == LightArchetypeId::AtmosphericDiffusion;
            if has_fog {
                Some(r.verdict.visual_state.fog_top_m)
            } else {
                None
            }
        });
        let cirrus_likely = wx_opt
            .as_ref()
            .is_some_and(|r| r.hourly.iter().any(|h| h.cloud_high_pct >= 22.0));

        let naive = NaiveDate::parse_from_str(&date_str, "%Y-%m-%d")
            .unwrap_or_else(|_| Utc::now().date_naive());
        let dt_utc = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
            + chrono::Duration::seconds(hour as i64 * 3600 + 1800 - utc_off as i64);
        let sp = solar_position(q.lat, q.lon, dt_utc);
        let sun_az = sp.azimuth_deg as f32;
        let sun_el = (sp.apparent_elevation_deg as f32).max(2.0);

        let raw_vantages = scene.scan_terrain_vantages(q.lat, q.lon, 24);
        let mut ranked: Vec<ApiVantageSpot> = raw_vantages
            .into_iter()
            .map(|c| {
                let fl = scene.evaluate_subject_face_lighting(
                    c.lat,
                    c.lon,
                    q.lat,
                    q.lon,
                    sun_az,
                    sun_el,
                );
                let dist_mi = c.dist_to_subject_mi as f32;
                let fog_clearance_ft =
                    fog_lid_m.map(|lid| ((c.elev_m - lid) * 3.28084).round() as i32);
                let (score, reason) = score_api_vantage_for_archetype(
                    matched_arch,
                    fl.facing_raking_score,
                    fl.lit_face_fraction,
                    fl.frontlit_flatness,
                    c.visibility_fraction,
                    dist_mi,
                    c.prominence_m,
                    fog_clearance_ft,
                );
                let focal = if dist_mi < 0.7 {
                    24
                } else if dist_mi < 1.8 {
                    35
                } else if dist_mi < 3.5 {
                    70
                } else {
                    135
                };
                ApiVantageSpot {
                    rank: 0,
                    label: c.label,
                    lat: c.lat,
                    lon: c.lon,
                    elev_m: c.elev_m,
                    slope_deg: c.slope_deg,
                    prominence_m: c.prominence_m,
                    dist_to_subject_mi: dist_mi,
                    bearing_from_subject_deg: c.bearing_from_subject_deg,
                    recommended_focal_mm: focal,
                    raking_light_pct: (fl.facing_raking_score * 100.0).round().clamp(0.0, 100.0)
                        as u8,
                    lit_face_pct: (fl.lit_face_fraction * 100.0).round().clamp(0.0, 100.0) as u8,
                    fog_clearance_ft,
                    score,
                    matched_archetype: matched_arch,
                    light_angle_label: fl.light_angle_label.to_string(),
                    reason,
                }
            })
            .collect();
        ranked.sort_by(|a, b| b.score.cmp(&a.score));
        ranked.truncate(limit);
        for (i, v) in ranked.iter_mut().enumerate() {
            v.rank = i + 1;
        }

        let (best_vlat, best_vlon) = ranked
            .first()
            .map(|v| (v.lat, v.lon))
            .unwrap_or((q.lat - 0.018, q.lon));
        let light_script = scene.compute_subject_light_script(
            best_vlat,
            best_vlon,
            q.lat,
            q.lon,
            &date_str,
            Some(utc_off),
            cirrus_likely,
        );

        Ok(VantagesApiResponse {
            target_lat: q.lat,
            target_lon: q.lon,
            target_elev_m,
            date_str,
            local_hour: hour,
            matched_archetype: matched_arch,
            horizon_ring_max_deg,
            horizon_ring_deg: ring,
            light_script,
            vantages: ranked,
        })
    })
    .await;

    match res {
        Ok(Ok(resp)) => {
            let arc = st.vantages_cache.put(key, resp);
            (StatusCode::OK, Json((*arc).clone())).into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_GATEWAY, format!("Vantages error: {}", e)).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Task err: {}", e)).into_response(),
    }
}

#[derive(Debug, Clone, Deserialize)]
struct TripStopInput {
    name: String,
    lat: f64,
    lon: f64,
    elev_m: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct TripMatrixRequest {
    stops: Vec<TripStopInput>,
    archetype: Option<String>,
    min_alert_score: Option<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TripWindowEntry {
    stop_name: String,
    lat: f64,
    lon: f64,
    date_str: String,
    phase: LightPhase,
    score: u8,
    dominant_archetype: Option<LightArchetypeId>,
    dominant_archetype_pct: u8,
    headline: String,
    ics_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TripAlert {
    priority: String,
    title: String,
    detail: String,
    stop_name: String,
    date_str: String,
    phase: LightPhase,
    score: u8,
    ics_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TripMatrixResponse {
    target_archetype: Option<LightArchetypeId>,
    min_alert_score: u8,
    best_windows: Vec<TripWindowEntry>,
    alerts: Vec<TripAlert>,
    total_evaluated: usize,
}

fn build_trip_matrix_from_windows(
    raw: Vec<(String, f64, f64, Vec<DayLightWindow>)>,
    target_archetype: Option<LightArchetypeId>,
    min_alert_score: u8,
) -> TripMatrixResponse {
    let mut entries: Vec<TripWindowEntry> = Vec::new();
    for (name, lat, lon, windows) in raw {
        for w in windows {
            let peak_h = if w.peak_hour_local > 0.1 {
                w.peak_hour_local
            } else if w.phase == LightPhase::Sunrise {
                6.5
            } else {
                18.0
            };
            let arch_q = w
                .dominant_archetype
                .map(|a| format!("&archetype={}", a.code()))
                .unwrap_or_default();
            let ics_url = format!(
                "/v1/calendar.ics?name={}&lat={:.5}&lon={:.5}&date={}&hour={:.2}{}",
                url_encode_simple(&name),
                lat,
                lon,
                w.date_str,
                peak_h,
                arch_q
            );
            entries.push(TripWindowEntry {
                stop_name: name.clone(),
                lat,
                lon,
                date_str: w.date_str,
                phase: w.phase,
                score: w.light_score,
                dominant_archetype: w.dominant_archetype,
                dominant_archetype_pct: w.dominant_archetype_pct,
                headline: w.phenomenon,
                ics_url,
            });
        }
    }
    let total_evaluated = entries.len();
    entries.sort_by(|a, b| {
        let bonus = |e: &TripWindowEntry| -> i32 {
            let match_b = match target_archetype {
                Some(t) if e.dominant_archetype == Some(t) => 24 + (e.dominant_archetype_pct as i32 / 5),
                _ => 0,
            };
            e.score as i32 + match_b
        };
        bonus(b).cmp(&bonus(a))
    });

    let mut alerts = Vec::new();
    for e in &entries {
        let arch_hit = target_archetype
            .is_some_and(|t| e.dominant_archetype == Some(t) && e.dominant_archetype_pct >= 50);
        if e.score >= min_alert_score || arch_hit {
            let phase_lbl = match e.phase {
                LightPhase::Sunrise => "Sunrise",
                LightPhase::Sunset => "Sunset",
            };
            let arch_lbl = e
                .dominant_archetype
                .map(|a| format!("{} ({}%)", a.label(), e.dominant_archetype_pct))
                .unwrap_or_else(|| "Prime Light".to_string());
            let priority = if e.score >= 82 {
                "HIGH".to_string()
            } else {
                "MEDIUM".to_string()
            };
            alerts.push(TripAlert {
                priority,
                title: format!("{} {} @ {} — {}", e.date_str, phase_lbl, e.stop_name, arch_lbl),
                detail: format!("{}/100 · {}", e.score, e.headline),
                stop_name: e.stop_name.clone(),
                date_str: e.date_str.clone(),
                phase: e.phase,
                score: e.score,
                ics_url: e.ics_url.clone(),
            });
        }
        if alerts.len() >= 10 {
            break;
        }
    }

    entries.truncate(24);
    TripMatrixResponse {
        target_archetype,
        min_alert_score,
        best_windows: entries,
        alerts,
        total_evaluated,
    }
}

fn url_encode_simple(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else if b == b' ' {
            out.push_str("%20");
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

async fn handle_trip_matrix(
    State(st): State<Arc<AppState>>,
    Json(req): Json<TripMatrixRequest>,
) -> impl IntoResponse {
    if req.stops.is_empty() || req.stops.len() > 12 {
        return (
            StatusCode::BAD_REQUEST,
            "Provide between 1 and 12 trip stops",
        )
            .into_response();
    }
    for stop in &req.stops {
        if let Err(e) = validate_lat_lon(stop.lat, stop.lon) {
            return e.into_response();
        }
    }
    let target_arch = match req.archetype.as_deref() {
        Some(raw) if !raw.trim().is_empty() => match parse_archetype_code(raw) {
            Some(a) => Some(a),
            None => {
                return (
                    StatusCode::BAD_REQUEST,
                    format!("Unknown archetype '{}'", raw),
                )
                    .into_response()
            }
        },
        _ => None,
    };
    let min_alert_score = req.min_alert_score.unwrap_or(72).clamp(20, 98);
    let today_str = Utc::now().format("%Y-%m-%d").to_string();

    let mut handles = Vec::with_capacity(req.stops.len());
    for stop in req.stops {
        let st_c = Arc::clone(&st);
        let d = today_str.clone();
        handles.push(tokio::task::spawn_blocking(move || {
            let elev = stop.elev_m.unwrap_or(1000.0);
            let fk = quantize_forecast_key(stop.lat, stop.lon, elev, &d, 17);
            let windows = if let Some(cached) = st_c.forecast_cache.get(&fk) {
                cached.seven_day_light_windows.clone()
            } else {
                let engine = WeatherEngine::new(st_c.cache_dir.clone());
                match engine.fetch_tier1_fast(stop.lat, stop.lon, elev, &d, 17, None) {
                    Ok(rep) => {
                        let w = rep.seven_day_light_windows.clone();
                        st_c.forecast_cache.put(fk, rep);
                        w
                    }
                    Err(_) => Vec::new(),
                }
            };
            (stop.name, stop.lat, stop.lon, windows)
        }));
    }

    let mut raw = Vec::new();
    for h in handles {
        if let Ok(item) = h.await {
            raw.push(item);
        }
    }
    let resp = build_trip_matrix_from_windows(raw, target_arch, min_alert_score);
    (StatusCode::OK, Json(resp)).into_response()
}

#[derive(Deserialize)]
struct CalendarIcsQuery {
    name: String,
    lat: f64,
    lon: f64,
    date: String,
    hour: Option<f32>,
    archetype: Option<String>,
    focal_mm: Option<u16>,
    note: Option<String>,
}

fn render_shoot_ics(
    name: &str,
    lat: f64,
    lon: f64,
    date_str: &str,
    local_hour: f32,
    archetype_label: &str,
    focal_mm: u16,
    note: Option<&str>,
) -> String {
    let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
        .unwrap_or_else(|_| Utc::now().date_naive());
    let approx_off_s = ((lon / 15.0).round() as i64) * 3600;
    let peak_min = (local_hour.rem_euclid(24.0) * 60.0).round() as i64;
    let base_utc = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap());
    let start_utc = base_utc + chrono::Duration::seconds((peak_min - 15) * 60 - approx_off_s);
    let end_utc = base_utc + chrono::Duration::seconds((peak_min + 30) * 60 - approx_off_s);
    let stamp = Utc::now().format("%Y%m%dT%H%M%SZ").to_string();
    let uid = format!(
        "pp-{}-{:.4}-{:.4}@photoplanner.app",
        date_str, lat, lon
    );
    let safe_name = name.replace(['\r', '\n'], " ");
    let mut desc = format!(
        "Target Light: {}\\nRecommended Lens: {}mm\\nGPS: {:.5}, {:.5}\\nMaps: https://maps.google.com/?q={:.5},{:.5}",
        archetype_label, focal_mm, lat, lon, lat, lon
    );
    if let Some(extra) = note {
        let clean = extra.replace(['\r', '\n'], " ");
        if !clean.is_empty() {
            desc.push_str(&format!("\\nNotes: {}", clean));
        }
    }
    format!(
        "BEGIN:VCALENDAR\r\n\
         VERSION:2.0\r\n\
         PRODID:-//PhotoPlanner//3D Light Engine//EN\r\n\
         CALSCALE:GREGORIAN\r\n\
         BEGIN:VEVENT\r\n\
         UID:{uid}\r\n\
         DTSTAMP:{stamp}\r\n\
         DTSTART:{}\r\n\
         DTEND:{}\r\n\
         SUMMARY:Photo Shoot: {safe_name} ({archetype_label})\r\n\
         LOCATION:{safe_name} ({lat:.5}, {lon:.5})\r\n\
         GEO:{lat:.5};{lon:.5}\r\n\
         DESCRIPTION:{desc}\r\n\
         BEGIN:VALARM\r\n\
         TRIGGER:-PT45M\r\n\
         ACTION:DISPLAY\r\n\
         DESCRIPTION:Head out for {safe_name} ({archetype_label})!\r\n\
         END:VALARM\r\n\
         END:VEVENT\r\n\
         END:VCALENDAR\r\n",
        start_utc.format("%Y%m%dT%H%M%SZ"),
        end_utc.format("%Y%m%dT%H%M%SZ"),
    )
}

async fn handle_calendar_ics(Query(q): Query<CalendarIcsQuery>) -> impl IntoResponse {
    if let Err(e) = validate_lat_lon(q.lat, q.lon) {
        return e.into_response();
    }
    let valid_date = match validate_iso_date(&q.date) {
        Some(d) => d.format("%Y-%m-%d").to_string(),
        None => {
            return (
                StatusCode::BAD_REQUEST,
                format!("Invalid ISO date '{}'", q.date),
            )
                .into_response()
        }
    };
    let hour = q.hour.unwrap_or(17.5).clamp(0.0, 23.95);
    let arch_lbl = q
        .archetype
        .as_deref()
        .and_then(parse_archetype_code)
        .map(|a| a.label())
        .unwrap_or("Golden Light");
    let focal = q.focal_mm.unwrap_or(50).clamp(14, 600);
    let body = render_shoot_ics(
        &q.name,
        q.lat,
        q.lon,
        &valid_date,
        hour,
        arch_lbl,
        focal,
        q.note.as_deref(),
    );
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "text/calendar; charset=utf-8"),
            (
                header::CONTENT_DISPOSITION,
                "attachment; filename=\"photoplanner-shoot.ics\"",
            ),
        ],
        body,
    )
        .into_response()
}

const FIELD_PWA_HTML: &str = include_str!("../../../../mobile/pwa/index.html");
const FIELD_PWA_JS: &str = include_str!("../../../../mobile/pwa/app.js");
const FIELD_PWA_MANIFEST: &str = include_str!("../../../../mobile/pwa/manifest.json");
const FIELD_PWA_SW: &str = include_str!("../../../../mobile/pwa/sw.js");

fn desktop_sync_dir() -> PathBuf {
    if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join(".cache").join("photoplanner")
    } else {
        std::env::temp_dir().join("photoplanner_cache")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct DesktopSyncState {
    #[serde(default)]
    trip_stops: Vec<serde_json::Value>,
    #[serde(default)]
    saved_shots: Vec<serde_json::Value>,
}

fn load_desktop_sync_state(dir: &std::path::Path) -> DesktopSyncState {
    let stops = std::fs::read_to_string(dir.join("trip_stops.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<Vec<serde_json::Value>>(&s).ok())
        .unwrap_or_default();
    let shots = std::fs::read_to_string(dir.join("saved_shots.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<Vec<serde_json::Value>>(&s).ok())
        .unwrap_or_default();
    DesktopSyncState {
        trip_stops: stops,
        saved_shots: shots,
    }
}

async fn handle_get_sync_state() -> impl IntoResponse {
    let state = load_desktop_sync_state(&desktop_sync_dir());
    (StatusCode::OK, Json(state))
}

async fn handle_post_sync_state(Json(body): Json<DesktopSyncState>) -> impl IntoResponse {
    let dir = desktop_sync_dir();
    let _ = std::fs::create_dir_all(&dir);
    if !body.trip_stops.is_empty() {
        if let Ok(j) = serde_json::to_string_pretty(&body.trip_stops) {
            let _ = std::fs::write(dir.join("trip_stops.json"), j);
        }
    }
    if !body.saved_shots.is_empty() {
        if let Ok(j) = serde_json::to_string_pretty(&body.saved_shots) {
            let _ = std::fs::write(dir.join("saved_shots.json"), j);
        }
    }
    (StatusCode::OK, Json(load_desktop_sync_state(&dir)))
}

async fn handle_field_html() -> impl IntoResponse {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
        FIELD_PWA_HTML,
    )
}

async fn handle_field_js() -> impl IntoResponse {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/javascript; charset=utf-8")],
        FIELD_PWA_JS,
    )
}

async fn handle_field_manifest() -> impl IntoResponse {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/manifest+json")],
        FIELD_PWA_MANIFEST,
    )
}

async fn handle_field_sw() -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "application/javascript; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        FIELD_PWA_SW,
    )
}

fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/health", get(handle_health))
        .route("/v1/stats", get(handle_stats))
        .route("/v1/forecast", get(handle_forecast))
        .route("/v1/hunt", get(handle_hunt))
        .route("/v1/vantages", get(handle_vantages))
        .route("/v1/trip-matrix", post(handle_trip_matrix))
        .route("/v1/calendar.ics", get(handle_calendar_ics))
        .route(
            "/v1/sync/state",
            get(handle_get_sync_state).post(handle_post_sync_state),
        )
        .route("/field", get(handle_field_html))
        .route("/field/", get(handle_field_html))
        .route("/field/app.js", get(handle_field_js))
        .route("/field/manifest.json", get(handle_field_manifest))
        .route("/field/sw.js", get(handle_field_sw))
        .route("/v1/geocode", get(handle_geocode))
        .route("/v1/trails", get(handle_trails))
        .route("/v1/trailheads", get(handle_trailheads))
        .route("/v1/webcams", get(handle_webcams))
        .route("/v1/astro", get(handle_astro))
        .route("/v1/tiles/:layer/:z/:x/:y", get(handle_tile))
        .route(
            "/v1/field-reports",
            get(handle_get_field_reports).post(handle_post_field_report),
        )
        .layer(CompressionLayer::new())
        .layer(CorsLayer::permissive())
        .with_state(state)
}

/// Computes local date string and exact local golden-hour integer (`0..23`) for a flagship coordinate
/// using real `pp_solar::solar_position` (instead of UTC date and hardcoded 17:00/07:00!).
fn local_golden_date_and_hour(lat: f64, lon: f64, prefer_sunrise: bool) -> (String, usize) {
    let approx_off_h = (lon / 15.0).round() as i64;
    let local_now = Utc::now() + chrono::Duration::hours(approx_off_h);
    let date = local_now.date_naive();
    let date_str = date.format("%Y-%m-%d").to_string();

    let mut best_hr = if prefer_sunrise { 7usize } else { 17usize };
    let mut best_err = f64::INFINITY;
    for h in 0usize..24usize {
        let Some(ndt) = NaiveDate::from_ymd_opt(
            chrono::Datelike::year(&date),
            chrono::Datelike::month(&date),
            chrono::Datelike::day(&date),
        )
        .and_then(|d| d.and_hms_opt(0, 0, 0)) else {
            break;
        };
        let utc_dt = Utc.from_utc_datetime(&ndt)
            + chrono::Duration::seconds((h as i64 - approx_off_h) * 3600 + 1800);
        let sp0 = solar_position(lat, lon, utc_dt);
        let sp1 = solar_position(lat, lon, utc_dt + chrono::Duration::minutes(15));
        let rising = sp1.apparent_elevation_deg >= sp0.apparent_elevation_deg;
        if rising != prefer_sunrise {
            continue;
        }
        let err = (sp0.apparent_elevation_deg - 2.5).abs();
        if err < best_err {
            best_err = err;
            best_hr = h;
        }
    }
    (date_str, best_hr)
}

async fn run_hourly_hrrr_prewarmer(state: Arc<AppState>) {
    // (name, lat, lon, elev_m, prefer_sunrise)
    const FLAGSHIPS: &[(&str, f64, f64, f64, bool)] = &[
        ("Half Dome", 37.7459, -119.5332, 2694.0, false),
        ("Mt. Tamalpais", 37.9235, -122.5965, 784.0, false),
        ("Grand Teton", 43.7412, -110.8024, 4199.0, true),
        ("Mt. Rainier", 46.8523, -121.7603, 4392.0, false),
        ("Moab", 38.7436, -109.4993, 1460.0, false),
        ("Mt. Whitney", 36.5785, -118.2923, 4421.0, true),
    ];

    loop {
        for &(name, lat, lon, elev, prefer_sr) in FLAGSHIPS {
            let (d, hr) = local_golden_date_and_hour(lat, lon, prefer_sr);
            let st_c = Arc::clone(&state);
            let _ = tokio::task::spawn_blocking(move || {
                let srtm_dir = default_srtm_cache_dir();
                let terrain = open_terrain_for_location(lat, lon, 28_000.0, &srtm_dir);
                let engine = WeatherEngine::new(st_c.cache_dir.clone());
                if let Ok(rep1) = engine.fetch_tier1_fast(lat, lon, elev, &d, hr, Some(&terrain)) {
                    let rep2 = engine.upgrade_to_tier2_hrrr(rep1, &terrain);
                    let key = quantize_forecast_key(lat, lon, elev, &d, hr);
                    st_c.forecast_cache.put(key, rep2);
                    if let Ok(mut p) = st_c.prewarm_done.write() {
                        *p += 1;
                    }
                    println!(
                        "[PREWARM] Cached Tier-2 HRRR corridor for {} ({} {:02}:00 local)",
                        name, d, hr
                    );
                }
            })
            .await;
        }
        tokio::time::sleep(Duration::from_secs(PREWARM_INTERVAL_SECS)).await;
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    println!("PhotoPlanner Edge API shutting down gracefully...");
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let cache_dir = default_cache_dir();
    let trails_cache_dir = cache_dir.join("trails");

    let state = Arc::new(AppState {
        started_at: Instant::now(),
        cache_dir,
        trails_cache_dir,
        tile_cache: Arc::new(TilePyramidCache::default()),
        forecast_cache: TtlCache::new(1024, FORECAST_TTL_SECS),
        hunt_cache: TtlCache::new(512, HUNT_TTL_SECS),
        geocode_cache: TtlCache::new(2048, GEOCODE_TTL_SECS),
        trails_cache: TtlCache::new(512, TRAILS_TTL_SECS),
        trailheads_cache: TtlCache::new(512, TRAILS_TTL_SECS),
        webcams_cache: TtlCache::new(512, WEBCAMS_TTL_SECS),
        astro_cache: TtlCache::new(512, ASTRO_TTL_SECS),
        vantages_cache: TtlCache::new(512, VANTAGES_TTL_SECS),
        forecast_sf: AsyncSingleflight::new(),
        tier2_sem: Arc::new(Semaphore::new(4)),
        tier2_inflight: Mutex::new(HashSet::new()),
        prewarm_done: RwLock::new(0),
    });

    if cli.prewarm {
        tokio::spawn(run_hourly_hrrr_prewarmer(Arc::clone(&state)));
    }

    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(cli.bind).await?;
    println!(
        "PhotoPlanner Thin Rust Edge API Server listening on http://{} (prewarm={})",
        cli.bind, cli.prewarm
    );
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quantize_forecast_key_groups_nearby_points_and_separates_elevations() {
        let k1 = quantize_forecast_key(37.7459, -119.5332, 2694.0, "2026-11-30", 17);
        let k2 = quantize_forecast_key(37.7481, -119.5310, 2705.0, "2026-11-30", 17);
        assert_eq!(k1, k2);
        // Yosemite Valley floor (1200 m) MUST NOT collide with Half Dome summit (2694 m)!
        let k_valley = quantize_forecast_key(37.7459, -119.5332, 1200.0, "2026-11-30", 17);
        assert_ne!(k1, k_valley);
        let k3 = quantize_forecast_key(37.9235, -122.5965, 784.0, "2026-11-30", 17);
        assert_ne!(k1, k3);
    }

    #[test]
    fn test_ttl_cache_bounds_capacity_lru_and_tracks_hit_rate() {
        let c: TtlCache<u32> = TtlCache::new(8, 300);
        assert!(c.get("missing").is_none());
        for i in 0..8u32 {
            c.put(format!("k{}", i), i);
        }
        // Touch k0 so it becomes most-recently-used and survives eviction!
        assert_eq!(c.get("k0").as_deref(), Some(&0));
        c.put("k8".into(), 8);
        let st = c.stats();
        assert!(st.entries <= 8, "Cache must remain bounded at max_entries=8, got {}", st.entries);
        assert_eq!(c.get("k0").as_deref(), Some(&0), "Hot LRU entry k0 must survive eviction");
        assert!(c.get("k1").is_none(), "Coldest LRU entry k1 should be evicted first");
        assert_eq!(c.get("k8").as_deref(), Some(&8));
    }

    #[test]
    fn test_tile_coordinate_bounds_validation() {
        assert!(validate_tile_coords(0, 0, 0));
        assert!(!validate_tile_coords(0, 1, 0));
        assert!(validate_tile_coords(12, 4095, 4095));
        assert!(!validate_tile_coords(12, 4096, 0));
        assert!(!validate_tile_coords(17, 0, 0));
    }

    #[test]
    fn test_make_compact_report_preserves_new_forecast_signals() {
        let mut pt = pp_weather::HourlySurfacePoint::default();
        pt.time_iso = "2026-12-11T17:00".into();
        pt.cloud_high_pct = 45.0;
        let consensus = pp_weather::ModelConsensus::default();
        let mut verdict = pp_weather::synthesize_verdict(
            &pt, 1500.0, None, None, &consensus, None, None, None, None, None,
        );
        verdict.light_phase_mode = pp_weather::LightPhaseMode::SunriseGolden;
        verdict.bimodal_split = Some(pp_weather::BimodalRegimeSplit {
            high_regime_prob_pct: 60,
            high_regime_trans_pct: 78.0,
            low_regime_prob_pct: 40,
            low_regime_trans_pct: 22.0,
            headline: "Split models: 60% open (~78%) vs 40% blocked (~22%)".into(),
        });
        let rep = WeatherReport {
            lat: 37.82,
            lon: -122.48,
            target_elev_m: 280.0,
            date_str: "2026-12-11".into(),
            local_hour: 17,
            utc_offset_seconds: -8 * 3600,
            sun_azimuth_deg: 242.0,
            sun_elevation_deg: 3.5,
            tier: 1,
            fetch_ms: 150,
            used_nested_grid: false,
            hrrr_cycle: None,
            hrrr_bracket_count: 0,
            surface: pt,
            hourly: Vec::new(),
            daily_outlook: Vec::new(),
            seven_day_light_windows: Vec::new(),
            consensus,
            nws: None,
            corridor_ray: None,
            sky_dome_fire: None,
            corridor_lut: None,
            corridor_stations: Vec::new(),
            tropospheric_hourly: Vec::new(),
            corridor_slab: None,
            goes_nowcast: None,
            metar: None,
            hrrr_surface: None,
            hrrr_valid_hour: None,
            hourly_gate_trans_pct: vec![75.0; 24],
            hourly_sunrise_gate_trans_pct: vec![88.0; 24],
            hourly_sunset_gate_trans_pct: vec![32.0; 24],
            hourly_corridor_blocker_km: Vec::new(),
            raob: None,
            consensus_diagnostics: None,
            source_attributions: vec!["NOAA GFS (Public Domain)".into()],
            terrain_horizon_ring_deg: vec![4.5; 360],
            orographic_adjustment: None,
            verdict,
        };
        let compact = make_compact_report(&rep);
        let json = serde_json::to_string(&compact).expect("serialize compact report");
        let parsed: WeatherReport = serde_json::from_str(&json).expect("deserialize compact report");
        assert_eq!(parsed.verdict.light_phase_mode, pp_weather::LightPhaseMode::SunriseGolden);
        assert!(parsed.verdict.bimodal_split.is_some());
        assert_eq!(parsed.verdict.bimodal_split.as_ref().unwrap().high_regime_prob_pct, 60);
        assert!(parsed.verdict.light_archetypes.is_some());
        let arch = parsed.verdict.light_archetypes.as_ref().unwrap();
        let arch_sum: u16 = arch.ranked.iter().map(|e| e.prob_pct as u16).sum();
        assert_eq!(arch_sum, 100);
        assert_eq!(parsed.terrain_horizon_ring_deg.len(), 360);
        assert_eq!(parsed.hourly_sunrise_gate_trans_pct[17], 88.0);
        assert_eq!(parsed.hourly_sunset_gate_trans_pct[17], 32.0);
        assert_eq!(parsed.source_attributions.len(), 1);
        assert_eq!(
            pp_weather::parse_archetype_code("giant_softbox"),
            Some(pp_weather::LightArchetypeId::GiantSoftbox)
        );
    }

    #[test]
    fn test_vantage_api_scoring_prefers_raking_and_above_fog_lid() {
        let (s_rake, _) = score_api_vantage_for_archetype(
            LightArchetypeId::FilteredGold,
            0.85,
            0.90,
            0.10,
            0.95,
            2.1,
            35.0,
            Some(300),
        );
        let (s_flat, _) = score_api_vantage_for_archetype(
            LightArchetypeId::FilteredGold,
            0.12,
            0.85,
            0.90,
            0.95,
            2.1,
            35.0,
            None,
        );
        assert!(
            s_rake > s_flat + 20,
            "Raking sidelight ({s_rake}) must strongly outscore flat frontlight ({s_flat})"
        );

        let (s_above_fog, r_above) = score_api_vantage_for_archetype(
            LightArchetypeId::AtmosphericDiffusion,
            0.40,
            0.50,
            0.20,
            0.90,
            2.0,
            30.0,
            Some(420),
        );
        let (s_in_fog, _) = score_api_vantage_for_archetype(
            LightArchetypeId::AtmosphericDiffusion,
            0.40,
            0.50,
            0.20,
            0.90,
            2.0,
            30.0,
            Some(-180),
        );
        assert!(s_above_fog > s_in_fog + 30);
        assert!(r_above.contains("Above fog lid"));
    }

    #[test]
    fn test_trip_matrix_ranking_and_alert_filtering() {
        let mk_win = |d: &str, phase: LightPhase, score: u8, arch: LightArchetypeId, pct: u8| {
            DayLightWindow {
                date_str: d.to_string(),
                day_label: "Tue".to_string(),
                phase,
                peak_hour_local: if phase == LightPhase::Sunrise { 6.5 } else { 17.5 },
                window_start_h: 6.0,
                window_end_h: 7.0,
                light_score: score,
                horizon_gate_open_pct: 80.0,
                local_low_pct: 15.0,
                local_mid_pct: 20.0,
                local_high_pct: 40.0,
                precip_prob_pct: 10.0,
                precip_mm_hr: 0.0,
                snowfall_cm_hr: 0.0,
                temp_f: 55.0,
                wind_mph: 8.0,
                phenomenon: format!("{} window", arch.label()),
                causal_reason: "Test window".to_string(),
                is_bust: false,
                dominant_archetype: Some(arch),
                dominant_archetype_pct: pct,
                terrain_horizon_el_deg: None,
            }
        };
        let raw = vec![
            (
                "Half Dome".to_string(),
                37.7459,
                -119.5332,
                vec![
                    mk_win("2026-12-15", LightPhase::Sunset, 88, LightArchetypeId::ClearingStorm, 76),
                    mk_win("2026-12-16", LightPhase::Sunrise, 52, LightArchetypeId::HarshSun, 60),
                ],
            ),
            (
                "Muir Woods".to_string(),
                37.8970,
                -122.5811,
                vec![mk_win(
                    "2026-12-15",
                    LightPhase::Sunrise,
                    74,
                    LightArchetypeId::GiantSoftbox,
                    85,
                )],
            ),
        ];
        // When targeting GiantSoftbox, Muir Woods should jump to #1 and fire an alert!
        let matrix = build_trip_matrix_from_windows(
            raw,
            Some(LightArchetypeId::GiantSoftbox),
            80,
        );
        assert_eq!(matrix.total_evaluated, 3);
        assert_eq!(matrix.best_windows[0].stop_name, "Muir Woods");
        assert!(matrix.alerts.len() >= 2, "Both 88/100 storm and target softbox should alert");
        assert!(matrix.alerts[0].ics_url.starts_with("/v1/calendar.ics?"));
    }

    #[test]
    fn test_ics_calendar_generation_rfc5545_valid() {
        let ics = render_shoot_ics(
            "Half Dome Glacier Point",
            37.7304,
            -119.5736,
            "2026-12-15",
            17.25,
            "Clearing Storm",
            70,
            Some("First light 6:52 AM"),
        );
        assert!(ics.starts_with("BEGIN:VCALENDAR\r\n"));
        assert!(ics.contains("BEGIN:VEVENT\r\n"));
        assert!(ics.contains("GEO:37.73040;-119.57360\r\n"));
        assert!(ics.contains("TRIGGER:-PT45M\r\n"));
        assert!(ics.contains("Clearing Storm"));
        assert!(ics.contains("70mm"));
        assert!(ics.ends_with("END:VCALENDAR\r\n"));
    }

    #[test]
    fn test_desktop_sync_state_and_embedded_field_pwa() {
        assert!(FIELD_PWA_HTML.contains("PhotoPlanner"));
        assert!(FIELD_PWA_JS.contains("/v1/sync/state"));
        assert!(FIELD_PWA_SW.contains("photoplanner-field-v1"));
        let manifest: serde_json::Value =
            serde_json::from_str(FIELD_PWA_MANIFEST).expect("manifest.json must be valid JSON");
        assert_eq!(manifest["start_url"], "/field");

        let tmp = std::env::temp_dir().join(format!(
            "pp_api_sync_test_{}",
            Utc::now().timestamp_nanos_opt().unwrap_or(7)
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(
            tmp.join("trip_stops.json"),
            r#"[{"id":"s1","name":"Half Dome","region":"Yosemite","lat":37.7459,"lon":-119.5332,"elev_m":2694}]"#,
        )
        .unwrap();
        let st = load_desktop_sync_state(&tmp);
        assert_eq!(st.trip_stops.len(), 1);
        assert_eq!(st.trip_stops[0]["name"], "Half Dome");
        let _ = std::fs::remove_dir_all(&tmp);

        let v_resp = VantagesApiResponse {
            target_lat: 37.7459,
            target_lon: -119.5332,
            target_elev_m: 2694.0,
            date_str: "2026-12-15".to_string(),
            local_hour: 16,
            matched_archetype: LightArchetypeId::FilteredGold,
            horizon_ring_max_deg: 8.5,
            horizon_ring_deg: vec![4.2; 360],
            light_script: SubjectLightScript {
                date_str: "2026-12-15".to_string(),
                first_light_h: Some(7.2),
                morning_raking_peak_h: Some(7.7),
                morning_raking_pct: 84,
                afternoon_raking_peak_h: Some(16.4),
                afternoon_raking_pct: 91,
                last_direct_light_h: Some(16.9),
                post_cutoff_alpenglow_h: Some(17.2),
                east_ridge_el_deg: 6.1,
                west_ridge_el_deg: 5.8,
                summary: "Test script".to_string(),
                moments: Vec::new(),
            },
            vantages: Vec::new(),
        };
        let v_json = serde_json::to_string(&v_resp).expect("serialize VantagesApiResponse");
        let v_back: VantagesApiResponse = serde_json::from_str(&v_json).expect("deserialize VantagesApiResponse");
        assert_eq!(v_back.horizon_ring_deg.len(), 360);
    }
}
