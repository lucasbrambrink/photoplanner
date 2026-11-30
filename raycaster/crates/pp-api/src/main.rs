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
    routing::get,
    Json, Router,
};
use chrono::Utc;
use clap::Parser;
use pp_render::{
    default_srtm_cache_dir, open_terrain_for_location, TerrariumElevationSurface, TilePyramidCache,
};
use pp_trails::{discover_routes_for_location, open_default_recreation_db};
use pp_weather::{
    api_client::{parse_hunt_scope_param, FieldReportPayload},
    cache::default_cache_dir,
    calendar::compute_astro_and_annual_calendar,
    field_card::{submit_local_field_report, summarize_local_field_reports},
    geocode::search_places,
    hunt::{run_regional_light_hunt, HuntPhase, RegionalHuntReport},
    webcams::find_nearest_webcams,
    WeatherEngine, WeatherReport,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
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
    /// Pre-warm Tier-2 HRRR 3 km forecasts for flagship US corridors on startup & hourly
    #[arg(long)]
    prewarm: bool,
}

struct AppState {
    started_at: Instant,
    cache_dir: PathBuf,
    trails_cache_dir: PathBuf,
    tile_cache: Arc<TilePyramidCache>,
    forecast_cache: RwLock<HashMap<String, (Instant, WeatherReport)>>,
    hunt_cache: RwLock<HashMap<String, (Instant, RegionalHuntReport)>>,
    prewarm_done: RwLock<usize>,
}

const FORECAST_TTL_SECS: u64 = 1200; // 20 minutes
const HUNT_TTL_SECS: u64 = 900; // 15 minutes

fn quantize_forecast_key(lat: f64, lon: f64, date: &str, hour: usize) -> String {
    let qlat = (lat * 50.0).round() / 50.0; // ~2.2 km grid cell
    let qlon = (lon * 50.0).round() / 50.0;
    format!("{:.2}_{:.2}_{}_{:02}", qlat, qlon, date, hour.min(23))
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    version: &'static str,
    uptime_secs: u64,
    tile_source: String,
    cached_forecasts: usize,
    cached_hunts: usize,
    ram_tiles_elev: usize,
    ram_tiles_img: usize,
    prewarmed_corridors: usize,
}

async fn handle_health(State(st): State<Arc<AppState>>) -> Json<HealthResponse> {
    let (re, ri) = st.tile_cache.ram_tile_counts();
    let fc = st.forecast_cache.read().map(|g| g.len()).unwrap_or(0);
    let hc = st.hunt_cache.read().map(|g| g.len()).unwrap_or(0);
    let pw = st.prewarm_done.read().map(|g| *g).unwrap_or(0);
    Json(HealthResponse {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
        uptime_secs: st.started_at.elapsed().as_secs(),
        tile_source: st.tile_cache.config.source_label.clone(),
        cached_forecasts: fc,
        cached_hunts: hc,
        ram_tiles_elev: re,
        ram_tiles_img: ri,
        prewarmed_corridors: pw,
    })
}

#[derive(Deserialize)]
struct ForecastQuery {
    lat: f64,
    lon: f64,
    elev_m: Option<f64>,
    date: Option<String>,
    hour: Option<usize>,
}

async fn handle_forecast(
    State(st): State<Arc<AppState>>,
    Query(q): Query<ForecastQuery>,
) -> impl IntoResponse {
    let date_str = q
        .date
        .unwrap_or_else(|| Utc::now().format("%Y-%m-%d").to_string());
    let hour = q.hour.unwrap_or(17).min(23);
    let elev_m = q.elev_m.unwrap_or(1500.0);
    let key = quantize_forecast_key(q.lat, q.lon, &date_str, hour);

    // 1. Instant RAM cache hit (<2 ms!)
    if let Ok(guard) = st.forecast_cache.read() {
        if let Some((ts, rep)) = guard.get(&key) {
            if ts.elapsed().as_secs() < FORECAST_TTL_SECS {
                return (StatusCode::OK, Json(rep.clone())).into_response();
            }
        }
    }

    // 2. Cold miss: compute Tier-1 fast (~250ms), cache & return immediately, then upgrade to Tier-2 HRRR async!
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
            if let Ok(mut guard) = st.forecast_cache.write() {
                guard.insert(key.clone(), (Instant::now(), rep1.clone()));
            }
            // Background Tier-2 HRRR 3 km + Corridor LUT upgrade so subsequent calls hit Tier-2 in <2 ms!
            let st_bg = Arc::clone(&st);
            let rep_bg = rep1.clone();
            tokio::task::spawn_blocking(move || {
                let srtm_dir = default_srtm_cache_dir();
                let terrain = open_terrain_for_location(lat, lon, 28_000.0, &srtm_dir);
                let engine = WeatherEngine::new(st_bg.cache_dir.clone());
                let rep2 = engine.upgrade_to_tier2_hrrr(rep_bg, &terrain);
                if let Ok(mut guard) = st_bg.forecast_cache.write() {
                    guard.insert(key, (Instant::now(), rep2));
                }
            });
            (StatusCode::OK, Json(rep1)).into_response()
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
}

async fn handle_hunt(
    State(st): State<Arc<AppState>>,
    Query(q): Query<HuntQuery>,
) -> impl IntoResponse {
    let date_str = q
        .date
        .unwrap_or_else(|| Utc::now().format("%Y-%m-%d").to_string());
    let scope_str = q.scope.unwrap_or_else(|| "radius:150".to_string());
    let scope = parse_hunt_scope_param(&scope_str);
    let phase = match q.phase.as_deref() {
        Some("sunrise") => HuntPhase::Sunrise,
        _ => HuntPhase::Sunset,
    };
    let key = format!(
        "{:.1}_{:.1}_{}_{}_{:?}",
        q.lat, q.lon, scope_str, date_str, phase
    );

    if let Ok(guard) = st.hunt_cache.read() {
        if let Some((ts, rep)) = guard.get(&key) {
            if ts.elapsed().as_secs() < HUNT_TTL_SECS {
                return (StatusCode::OK, Json(rep.clone())).into_response();
            }
        }
    }

    let cache_dir = st.cache_dir.clone();
    let lat = q.lat;
    let lon = q.lon;
    let res = tokio::task::spawn_blocking(move || {
        run_regional_light_hunt(lat, lon, scope, &date_str, phase, &cache_dir)
    })
    .await;

    match res {
        Ok(Ok(rep)) => {
            if let Ok(mut guard) = st.hunt_cache.write() {
                guard.insert(key, (Instant::now(), rep.clone()));
            }
            (StatusCode::OK, Json(rep)).into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_GATEWAY, format!("Hunt error: {}", e)).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Task error: {}", e)).into_response(),
    }
}

#[derive(Deserialize)]
struct GeocodeQuery {
    q: String,
}

async fn handle_geocode(
    State(st): State<Arc<AppState>>,
    Query(q): Query<GeocodeQuery>,
) -> impl IntoResponse {
    let cache_dir = st.cache_dir.clone();
    let query = q.q;
    let res = tokio::task::spawn_blocking(move || search_places(&query, &cache_dir)).await;
    match res {
        Ok(Ok(list)) => (StatusCode::OK, Json(list)).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_GATEWAY, format!("Geocode error: {}", e)).into_response(),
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
    let radius_km = q.radius_km.unwrap_or(10.5).clamp(1.0, 30.0);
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
        Ok(Ok(routes)) => (StatusCode::OK, Json(routes)).into_response(),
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
    let cache_dir = st.cache_dir.clone();
    let lat = q.lat;
    let lon = q.lon;
    let res =
        tokio::task::spawn_blocking(move || find_nearest_webcams(lat, lon, 90.0, 6, &cache_dir))
            .await;
    match res {
        Ok(list) => (StatusCode::OK, Json(list)).into_response(),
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

async fn handle_astro(Query(q): Query<AstroQuery>) -> impl IntoResponse {
    let date_str = q
        .date
        .unwrap_or_else(|| Utc::now().format("%Y-%m-%d").to_string());
    let name = q.name.unwrap_or_else(|| "Custom Peak".to_string());
    let lat = q.lat;
    let lon = q.lon;
    let res = tokio::task::spawn_blocking(move || {
        let srtm_dir = default_srtm_cache_dir();
        let terrain = open_terrain_for_location(lat, lon, 28_000.0, &srtm_dir);
        compute_astro_and_annual_calendar(&terrain, &name, lat, lon, &date_str)
    })
    .await;
    match res {
        Ok(rep) => (StatusCode::OK, Json(rep)).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Task error: {}", e)).into_response(),
    }
}

async fn handle_tile(
    State(st): State<Arc<AppState>>,
    AxumPath((layer, z, x, y)): AxumPath<(String, u32, u32, u32)>,
) -> impl IntoResponse {
    if z > 16 {
        return (StatusCode::BAD_REQUEST, "Invalid zoom").into_response();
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
    let cache_dir = st.cache_dir.clone();
    let spot = q.spot;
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
    let cache_dir = st.cache_dir.clone();
    let res = tokio::task::spawn_blocking(move || {
        submit_local_field_report(
            &cache_dir,
            &p.spot_name,
            p.lat,
            p.lon,
            &p.date_str,
            &p.outcome,
            &p.crowd,
        )
    })
    .await;
    match res {
        Ok(Ok(sum)) => (StatusCode::OK, Json(sum)).into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, format!("DB err: {}", e)).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Task err: {}", e)).into_response(),
    }
}

fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/health", get(handle_health))
        .route("/v1/forecast", get(handle_forecast))
        .route("/v1/hunt", get(handle_hunt))
        .route("/v1/geocode", get(handle_geocode))
        .route("/v1/trails", get(handle_trails))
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

async fn run_hourly_hrrr_prewarmer(state: Arc<AppState>) {
    const FLAGSHIPS: &[(&str, f64, f64, f64, usize)] = &[
        ("Half Dome", 37.7459, -119.5332, 2694.0, 17),
        ("Mt. Tamalpais", 37.9235, -122.5965, 784.0, 17),
        ("Grand Teton", 43.7412, -110.8024, 4199.0, 7),
        ("Mt. Rainier", 46.8523, -121.7603, 4392.0, 17),
        ("Moab", 38.7436, -109.4993, 1460.0, 17),
        ("Mt. Whitney", 36.5785, -118.2923, 4421.0, 7),
    ];

    loop {
        let date_str = Utc::now().format("%Y-%m-%d").to_string();
        for &(name, lat, lon, elev, hr) in FLAGSHIPS {
            let st_c = Arc::clone(&state);
            let d = date_str.clone();
            let _ = tokio::task::spawn_blocking(move || {
                let srtm_dir = default_srtm_cache_dir();
                let terrain = open_terrain_for_location(lat, lon, 28_000.0, &srtm_dir);
                let engine = WeatherEngine::new(st_c.cache_dir.clone());
                if let Ok(rep1) = engine.fetch_tier1_fast(lat, lon, elev, &d, hr, Some(&terrain)) {
                    let rep2 = engine.upgrade_to_tier2_hrrr(rep1, &terrain);
                    let key = quantize_forecast_key(lat, lon, &d, hr);
                    if let Ok(mut g) = st_c.forecast_cache.write() {
                        g.insert(key, (Instant::now(), rep2));
                    }
                    if let Ok(mut p) = st_c.prewarm_done.write() {
                        *p += 1;
                    }
                    println!("[PREWARM] Cached Tier-2 HRRR corridor for {} ({})", name, d);
                }
            })
            .await;
        }
        tokio::time::sleep(Duration::from_secs(3600)).await;
    }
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
        forecast_cache: RwLock::new(HashMap::new()),
        hunt_cache: RwLock::new(HashMap::new()),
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
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quantize_forecast_key_groups_nearby_points() {
        let k1 = quantize_forecast_key(37.7459, -119.5332, "2026-11-30", 17);
        let k2 = quantize_forecast_key(37.7481, -119.5310, "2026-11-30", 17);
        assert_eq!(k1, k2);
        let k3 = quantize_forecast_key(37.9235, -122.5965, "2026-11-30", 17);
        assert_ne!(k1, k3);
    }
}
