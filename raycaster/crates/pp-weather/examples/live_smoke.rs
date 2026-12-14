//! Live end-to-end smoke test against real NOAA S3 (GOES-18/19 ABI L2 HDF5, HRRR, NBM, NAM, GFS,
//! GEFS-Aerosols), ECMWF AWS S3 (IFS, AIFS), ECCC HRDPS, MET Norway, NOAA SPC RAOB, METAR, NWS,
//! and Regional Hunt across 4 contrasting US climate regimes.
//!
//! Run with:
//!   cargo run --manifest-path raycaster/Cargo.toml -p pp-weather --example live_smoke

use chrono::{Duration, Utc};
use pp_weather::{
    fetch_commercial_ensemble_members_at_elev, fetch_goes_nowcast, fetch_hrrr_s3_corridor,
    fetch_nearest_metar, fetch_nearest_raob, fetch_nws_active_alerts,
    hunt::{run_regional_light_hunt, HuntPhase, HuntScope},
    WeatherEngine,
};
use std::path::PathBuf;
use std::time::Instant;

struct SmokeSite {
    name: &'static str,
    lat: f64,
    lon: f64,
    elev_m: f64,
    local_sunset_hour: usize,
    is_coastal: bool,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("--diag-h5") {
        for path in &args[2..] {
            println!("=== HDF5 DIAG: {} ===", path);
            let bytes = std::fs::read(path).expect("read file");
            match pp_weather::hdf5_mini::Hdf5File::open(&bytes) {
                Ok(h5) => {
                    let mut names = h5.root_dataset_names();
                    names.sort();
                    println!("  root datasets ({}): {:?}", names.len(), names);
                    for ds_name in ["x", "y", "HT", "Phase", "COD", "goes_imager_projection"] {
                        if names.iter().any(|n| n == ds_name) {
                            match h5.read_dataset_attrs(ds_name) {
                                Ok(a) => println!("  attrs({}): {:?}", ds_name, a.keys().collect::<Vec<_>>()),
                                Err(e) => println!("  attrs({}) ERR: {}", ds_name, e),
                            }
                            if ds_name != "goes_imager_projection" {
                                match h5.read_dataset(ds_name) {
                                    Ok(ds) => {
                                        let sc = ds.scaled_values();
                                        let finite = sc.iter().filter(|v| v.is_finite()).count();
                                        println!(
                                            "  read_dataset({}) OK: dims={:?} raw_len={} finite={}/{} sample={:?}",
                                            ds_name,
                                            ds.dims,
                                            ds.raw_values.len(),
                                            finite,
                                            sc.len(),
                                            &sc[..sc.len().min(5)]
                                        );
                                    }
                                    Err(e) => println!("  read_dataset({}) ERR: {}", ds_name, e),
                                }
                            }
                        }
                    }
                }
                Err(e) => println!("  Hdf5File::open ERR: {}", e),
            }
        }
        return;
    }

    let is_global = args.iter().any(|a| a == "--global");
    let cache_dir = PathBuf::from(if is_global {
        "/tmp/pp_live_smoke_global_cache"
    } else {
        "/tmp/pp_live_smoke_cache"
    });
    let _ = std::fs::remove_dir_all(&cache_dir);
    let _ = std::fs::create_dir_all(&cache_dir);
    let now_utc = Utc::now();
    let target_utc = now_utc + Duration::hours(2);
    let date_str = now_utc.format("%Y-%m-%d").to_string();

    println!(
        "=== PhotoPlanner Live S3 & Feed Smoke Test ({}) ===",
        if is_global { "GLOBAL / SAFARI" } else { "US CONUS" }
    );
    println!("UTC now:    {}", now_utc.to_rfc3339());
    println!("Target UTC: {} (date={})", target_utc.to_rfc3339(), date_str);
    println!();

    let us_sites = [
        SmokeSite {
            name: "Marin Headlands (CA Coastal)",
            lat: 37.8270,
            lon: -122.4994,
            elev_m: 280.0,
            local_sunset_hour: 16,
            is_coastal: true,
        },
        SmokeSite {
            name: "Half Dome (CA Alpine)",
            lat: 37.7459,
            lon: -119.5332,
            elev_m: 2694.0,
            local_sunset_hour: 16,
            is_coastal: false,
        },
        SmokeSite {
            name: "Cathedral Rock (AZ Desert)",
            lat: 34.8194,
            lon: -111.7927,
            elev_m: 1514.0,
            local_sunset_hour: 17,
            is_coastal: false,
        },
        SmokeSite {
            name: "Cadillac Mountain (ME Atlantic)",
            lat: 44.3526,
            lon: -68.2252,
            elev_m: 466.0,
            local_sunset_hour: 15,
            is_coastal: true,
        },
    ];
    let global_sites = [
        SmokeSite {
            name: "Masai Mara / Serengeti (Kenya Safari)",
            lat: -1.4931,
            lon: 35.1439,
            elev_m: 1610.0,
            local_sunset_hour: 18,
            is_coastal: false,
        },
        SmokeSite {
            name: "Seceda / Dolomites (Italy Alps)",
            lat: 46.6003,
            lon: 11.7244,
            elev_m: 2519.0,
            local_sunset_hour: 16,
            is_coastal: false,
        },
        SmokeSite {
            name: "Torres del Paine (Patagonia, Chile)",
            lat: -50.9423,
            lon: -73.4068,
            elev_m: 850.0,
            local_sunset_hour: 21,
            is_coastal: false,
        },
        SmokeSite {
            name: "Kirkjufell (Snæfellsnes, Iceland)",
            lat: 64.9245,
            lon: -23.3122,
            elev_m: 463.0,
            local_sunset_hour: 15,
            is_coastal: true,
        },
    ];
    let sites: &[SmokeSite] = if is_global { &global_sites } else { &us_sites };

    let engine = WeatherEngine::new(cache_dir.clone());

    for site in sites {
        println!("------------------------------------------------------------");
        println!(
            "SITE: {} ({:.4}, {:.4}, {:.0} m)",
            site.name, site.lat, site.lon, site.elev_m
        );

        // 1. Direct GOES-18 / GOES-19 ABI L2 S3 HDF5 nowcast (+30 min lead)
        let t0 = Instant::now();
        let goes_target = now_utc + Duration::minutes(30);
        match fetch_goes_nowcast(
            site.lat,
            site.lon,
            site.elev_m as f32,
            goes_target,
            245.0,
            4.0,
            10.0,
            12.0,
            270.0,
            &[],
            &cache_dir,
        ) {
            Some(g) => {
                let cth_0 = g.corridor_now.first().map(|s| s.cloud_top_alt_m);
                let is_l2 = g
                    .decoded_field
                    .as_ref()
                    .is_some_and(|f| f.is_direct_abi_l2);
                println!(
                    "  [GOES OK {:.1}s] sat={:?} src='{}' direct_l2={} age={}m gate_trans={:.1}% ovh=({:.0}/{:.0}/{:.0}%) cth0={:?}m flow=({:.1},{:.1})m/s optflow={}",
                    t0.elapsed().as_secs_f32(),
                    g.satellite,
                    g.data_source,
                    is_l2,
                    g.scan_age_minutes,
                    g.gate_transmittance_pct,
                    g.overhead_low_pct,
                    g.overhead_mid_pct,
                    g.overhead_high_pct,
                    cth_0,
                    g.motion.east_ms,
                    g.motion.north_ms,
                    g.motion.used_optical_flow,
                );
            }
            None => {
                println!("  [GOES MISS {:.1}s] returned None", t0.elapsed().as_secs_f32());
            }
        }

        // 2. Direct HRRR 3 km S3 GRIB2
        let t0 = Instant::now();
        match fetch_hrrr_s3_corridor(site.lat, site.lon, target_utc, &cache_dir) {
            Ok(h) => {
                println!(
                    "  [HRRR OK {:.1}s] cycle={} wrfprs={} temp={:.1}C cloud=({:.0}/{:.0}/{:.0}%) aod={:.2} base={:.0}m",
                    t0.elapsed().as_secs_f32(),
                    h.cycle_tag,
                    h.origin_surface.has_wrfprs_sounding,
                    h.origin_surface.temp_c,
                    h.origin_surface.low_cloud_pct,
                    h.origin_surface.mid_cloud_pct,
                    h.origin_surface.high_cloud_pct,
                    h.origin_surface.aod_550,
                    h.origin_surface.cloud_base_m,
                );
            }
            Err(e) => {
                println!("  [HRRR ERR {:.1}s] {}", t0.elapsed().as_secs_f32(), e);
            }
        }

        // 3. Direct commercial ensemble providers (NBM, NAM, GFS, IFS, AIFS, HRDPS, MET Norway)
        let t0 = Instant::now();
        let members = fetch_commercial_ensemble_members_at_elev(
            site.lat,
            site.lon,
            245.0,
            target_utc,
            Some(site.elev_m),
            true,
            &cache_dir,
        );
        let names: Vec<String> = members
            .iter()
            .map(|m| {
                format!(
                    "{}(tot={:.0}%,g={:.0}/{:.0}/{:.0}%,p={:.1}mm,aod={:?})",
                    m.family.label(),
                    m.cloud_total_pct,
                    m.gate_low_pct,
                    m.gate_mid_pct,
                    m.gate_high_pct,
                    m.precip_mm_hr,
                    m.aod_550.map(|a| (a * 100.0).round() / 100.0)
                )
            })
            .collect();
        println!(
            "  [PROVIDERS {:.1}s] {} members: {}",
            t0.elapsed().as_secs_f32(),
            members.len(),
            names.join(", ")
        );

        // 4. RAOB upper-air sounding
        let t0 = Instant::now();
        match fetch_nearest_raob(site.lat, site.lon, site.is_coastal, now_utc, &cache_dir) {
            Some(r) => {
                println!(
                    "  [RAOB OK {:.1}s] stn={} dist={:.0}km age={:.1}h levels={} inv_top={:?}m moist_cap={}",
                    t0.elapsed().as_secs_f32(),
                    r.station_id,
                    r.distance_km,
                    r.age_hours,
                    r.levels.len(),
                    r.inversion_top_asl_m,
                    r.is_moist_capping_inversion,
                );
            }
            None => {
                println!("  [RAOB MISS {:.1}s]", t0.elapsed().as_secs_f32());
            }
        }

        // 5. METAR + NWS Alerts
        let metar = fetch_nearest_metar(site.lat, site.lon, site.elev_m, &cache_dir);
        let alerts = fetch_nws_active_alerts(site.lat, site.lon, &cache_dir);
        println!(
            "  [OBS] METAR={} | NWS alerts={}",
            metar
                .as_ref()
                .map(|m| format!(
                    "{}({:.0}km,sky={:.0}%,vis={:?}mi,ceil_cap={:?},ts={})",
                    m.station_id,
                    m.distance_km,
                    m.sky_cover_pct,
                    m.visibility_mi,
                    m.ceilometer_max_agl_ft,
                    m.is_thunderstorm
                ))
                .unwrap_or_else(|| "None".into()),
            alerts.len()
        );

        // 6. Full Tier 1 Engine (verdict + phase mode + bimodal + 24h scrub parity)
        let t0 = Instant::now();
        match engine.fetch_tier1_fast(
            site.lat,
            site.lon,
            site.elev_m,
            &date_str,
            site.local_sunset_hour,
            None,
        ) {
            Ok(rep) => {
                let (_, scrub_same) = rep.verdict_for_hour(rep.local_hour);
                let (_, scrub_night) = rep.verdict_for_hour(2);
                let arch_str = rep
                    .verdict
                    .light_archetypes
                    .as_ref()
                    .map(|a| {
                        let top3: Vec<String> = a
                            .top_n(3)
                            .iter()
                            .map(|e| format!("{} {}%", e.id.short_label(), e.prob_pct))
                            .collect();
                        format!("{} ({})", a.dominant.label(), top3.join(", "))
                    })
                    .unwrap_or_else(|| "None".into());
                println!(
                    "  [ENGINE T1 OK {:.1}s] score={} (p10={:.0} p50={:.0} p90={:.0}) phase={:?} arch=[{}] bimodal={} | center_parity={} night_phase={:?} sources={}",
                    t0.elapsed().as_secs_f32(),
                    rep.verdict.light_quality_score,
                    rep.verdict.light_p10_pct,
                    rep.verdict.light_p50_pct,
                    rep.verdict.light_p90_pct,
                    rep.verdict.light_phase_mode,
                    arch_str,
                    rep.verdict.bimodal_split.is_some(),
                    scrub_same.light_quality_score == rep.verdict.light_quality_score,
                    scrub_night.light_phase_mode,
                    rep.source_attributions.len(),
                );
            }
            Err(e) => {
                println!("  [ENGINE T1 ERR {:.1}s] {}", t0.elapsed().as_secs_f32(), e);
            }
        }
    }

    // 7. Regional Hunt live test (Masai Mara in --global mode, Boulder/Denver in US mode)
    println!("------------------------------------------------------------");
    let (h_lat, h_lon, h_label) = if is_global {
        (-1.4931, 35.1439, "Masai Mara / Serengeti (dynamic 100 mi)")
    } else {
        (40.0150, -105.2705, "Boulder / Front Range (100 mi)")
    };
    let t0 = Instant::now();
    match run_regional_light_hunt(
        h_lat,
        h_lon,
        HuntScope::RadiusMiles(100),
        &date_str,
        HuntPhase::Sunset,
        &cache_dir,
    ) {
        Ok(hunt) => {
            println!(
                "[HUNT OK {:.1}s] {} · scope={} spots={}",
                t0.elapsed().as_secs_f32(),
                h_label,
                hunt.scope_label,
                hunt.spots.len()
            );
            for s in hunt.spots.iter().take(5) {
                let arch_lbl = s
                    .dominant_archetype
                    .map(|a| format!("{} {}%", a.short_label(), s.dominant_archetype_pct))
                    .unwrap_or_else(|| "-".into());
                println!(
                    "  - {} ({:.0} mi): score={:.0} gate={:.0}% aod={:.2} arch=[{}] alert={:?} | {}",
                    s.name,
                    s.distance_miles,
                    s.score,
                    s.corridor_gate_open_pct,
                    s.aod_550,
                    arch_lbl,
                    s.active_alert,
                    s.phenomenon,
                );
            }
        }
        Err(e) => {
            println!("[HUNT ERR {:.1}s] {}", t0.elapsed().as_secs_f32(), e);
        }
    }
}
