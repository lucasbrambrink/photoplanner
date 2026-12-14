//! 3D Wind × Terrain Orographic Cloud & Leeward Foehn Clearing Physics (`orographic.rs`).
//!
//! Couples 700–850 hPa NWP wind vectors directly against the local `HybridTerrain` DEM along an
//! upwind-to-downwind transect (`-12 km .. +8 km`) to quantify:
//! - **Windward Orographic Cap Clouds**: moist upslope mechanical lifting ($w = \mathbf{v} \cdot \nabla z > 0$)
//! - **Leeward Foehn Subsidence Clearing**: dry adiabatic descent opening horizon light gaps behind ridges
//! - **Standing Lenticular Wave Clouds**: brisk cross-barrier flow ($Fr \in [0.65, 2.2]$) creating sculpted
//!   mid/high alpenglow wave-cloud canvases over prominent peaks (Rainier, Teton, Dolomites, Torres del Paine).

use pp_terrain::{ElevationSurface, HybridTerrain};
use serde::{Deserialize, Serialize};

fn step_latlon_km(lat_deg: f64, lon_deg: f64, bearing_deg: f64, dist_km: f64) -> (f64, f64) {
    let r = 6371.0_f64;
    let delta = dist_km / r;
    let theta = bearing_deg.to_radians();
    let phi1 = lat_deg.to_radians();
    let lam1 = lon_deg.to_radians();
    let sin_phi2 = phi1.sin() * delta.cos() + phi1.cos() * delta.sin() * theta.cos();
    let phi2 = sin_phi2.clamp(-1.0, 1.0).asin();
    let y = theta.sin() * delta.sin() * phi1.cos();
    let x = delta.cos() - phi1.sin() * phi2.sin();
    let lam2 = lam1 + y.atan2(x);
    (phi2.to_degrees(), ((lam2.to_degrees() + 540.0) % 360.0) - 180.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OrographicRegime {
    Neutral,
    WindwardCapCloud,
    LeewardFoehnGap,
    StandingLenticularWave,
}

impl OrographicRegime {
    pub fn label(self) -> &'static str {
        match self {
            Self::Neutral => "Neutral Terrain Flow",
            Self::WindwardCapCloud => "Windward Orographic Cap",
            Self::LeewardFoehnGap => "Leeward Foehn Clearing",
            Self::StandingLenticularWave => "Standing Lenticular Wave",
        }
    }
}

/// Bounded physical downscaling adjustments from 3D Wind × Terrain interaction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrographicAdjustment {
    pub regime: OrographicRegime,
    /// Estimated upslope vertical velocity `w = v · ∇z` (`m/s`, positive = forced ascent, negative = Foehn descent)
    pub vertical_vel_ms: f32,
    /// Upwind ridge barrier relief relative to target (`m`, positive = upwind ridge higher than target)
    pub upwind_barrier_m: f32,
    /// Dimensionless Froude number `Fr = U / (N * H)`
    pub froude_number: f32,
    /// Bounded local low-cloud percentage adjustment (`-26 ..= +24 pp`)
    pub low_cloud_delta_pct: f32,
    /// Bounded local mid-cloud percentage adjustment (`-14 ..= +18 pp`)
    pub mid_cloud_delta_pct: f32,
    /// Bounded high-cloud / lenticular canvas adjustment (`0 ..= +12 pp`)
    pub high_cloud_delta_pct: f32,
    /// Bounded horizon light-gate transmittance boost (`-12 ..= +18 pp`)
    pub gate_boost_pct: f32,
    /// Concise human-readable meteorological note (None when Neutral)
    pub summary: Option<String>,
}

impl Default for OrographicAdjustment {
    fn default() -> Self {
        Self {
            regime: OrographicRegime::Neutral,
            vertical_vel_ms: 0.0,
            upwind_barrier_m: 0.0,
            froude_number: 1.0,
            low_cloud_delta_pct: 0.0,
            mid_cloud_delta_pct: 0.0,
            high_cloud_delta_pct: 0.0,
            gate_boost_pct: 0.0,
            summary: None,
        }
    }
}

/// Pure physics solver operating on an upwind-to-downwind elevation profile `(dist_km, elev_m)`.
/// Positive `dist_km` is UPWIND (into the oncoming wind); negative is DOWNWIND.
pub fn evaluate_orographic_from_profile(
    target_elev_m: f64,
    wind_speed_kmh: f64,
    rh_pct: f64,
    upwind_samples_km_elev: &[(f64, f64)],
) -> OrographicAdjustment {
    let wind_ms = (wind_speed_kmh / 3.6).clamp(0.0, 60.0);
    if wind_ms < 3.5 || upwind_samples_km_elev.is_empty() {
        return OrographicAdjustment::default();
    }

    // Separate upwind (d > 0) vs local slope into the wind
    let mut max_upwind_elev = target_elev_m;
    let mut near_upwind_elev = target_elev_m;
    let mut near_upwind_d_m = 3000.0_f64;
    let mut far_upwind_elev = target_elev_m;
    let mut far_upwind_d_m = 8000.0_f64;
    for &(d_km, z_m) in upwind_samples_km_elev {
        if d_km > 0.2 {
            if z_m > max_upwind_elev {
                max_upwind_elev = z_m;
            }
            if (d_km - 3.0).abs() < (near_upwind_d_m / 1000.0 - 3.0).abs() || near_upwind_d_m == 3000.0 {
                near_upwind_elev = z_m;
                near_upwind_d_m = (d_km * 1000.0).max(500.0);
            }
            if d_km >= 6.0 && d_km <= 12.5 {
                far_upwind_elev = z_m;
                far_upwind_d_m = (d_km * 1000.0).max(4000.0);
            }
        }
    }

    // Slope experienced by an air parcel arriving at target:
    // positive if parcel had to climb UP to reach target (windward); negative if it descended from higher upwind barrier (leeward Foehn)
    let slope_near = (target_elev_m - near_upwind_elev) / near_upwind_d_m;
    let slope_far = (target_elev_m - far_upwind_elev) / far_upwind_d_m;
    let eff_slope = (0.65 * slope_near + 0.35 * slope_far).clamp(-0.35, 0.35);
    let w_ms = (wind_ms * eff_slope) as f32;

    let upwind_barrier_m = (max_upwind_elev - target_elev_m).max(0.0) as f32;
    let relief_scale_m = upwind_barrier_m
        .max((target_elev_m - far_upwind_elev).max(0.0) as f32)
        .max(180.0);
    // Typical moist-alpine Brunt-Vaisala stability N ~ 0.011 s^-1
    let froude = (wind_ms as f32) / (0.011 * relief_scale_m);
    let rh = rh_pct.clamp(10.0, 100.0) as f32;

    // 1. Leeward Foehn Subsidence Clearing (strong cross-ridge flow descending from higher upwind barrier)
    if upwind_barrier_m >= 240.0 && wind_ms >= 6.5 && w_ms <= -0.18 && froude >= 0.42 {
        let strength = (((-w_ms - 0.15) / 1.1).clamp(0.2, 1.0))
            * ((upwind_barrier_m / 900.0).clamp(0.35, 1.0));
        let low_d = -(8.0 + 18.0 * strength).clamp(6.0, 26.0);
        let mid_d = -(4.0 + 10.0 * strength).clamp(3.0, 14.0);
        let high_d = if wind_ms >= 10.0 && froude >= 0.65 && rh >= 42.0 {
            (5.0 + 7.0 * strength).clamp(4.0, 12.0)
        } else {
            0.0
        };
        let gate_b = (6.0 + 12.0 * strength).clamp(5.0, 18.0);
        return OrographicAdjustment {
            regime: OrographicRegime::LeewardFoehnGap,
            vertical_vel_ms: w_ms,
            upwind_barrier_m,
            froude_number: froude,
            low_cloud_delta_pct: low_d,
            mid_cloud_delta_pct: mid_d,
            high_cloud_delta_pct: high_d,
            gate_boost_pct: gate_b,
            summary: Some(format!(
                "Leeward Foehn clearing behind +{:.0}m upwind barrier (w={:+.2} m/s, Fr={:.2}) — drying low clouds & opening horizon gap",
                upwind_barrier_m, w_ms, froude
            )),
        };
    }

    // 2. Windward Orographic Cap Cloud (moist forced upslope ascent onto peak/ridge)
    if w_ms >= 0.22 && rh >= 68.0 {
        let moist_f = ((rh - 62.0) / 34.0).clamp(0.2, 1.0);
        let lift_f = ((w_ms - 0.18) / 1.2).clamp(0.2, 1.0);
        let str_f = moist_f * lift_f;
        let low_d = (8.0 + 16.0 * str_f).clamp(6.0, 24.0);
        let mid_d = (5.0 + 13.0 * str_f).clamp(4.0, 18.0);
        let gate_b = -(4.0 + 8.0 * str_f).clamp(3.0, 12.0);
        return OrographicAdjustment {
            regime: OrographicRegime::WindwardCapCloud,
            vertical_vel_ms: w_ms,
            upwind_barrier_m,
            froude_number: froude,
            low_cloud_delta_pct: low_d,
            mid_cloud_delta_pct: mid_d,
            high_cloud_delta_pct: 0.0,
            gate_boost_pct: gate_b,
            summary: Some(format!(
                "Windward orographic lift (w={:+.2} m/s, RH {:.0}%) — heightened summit cap-cloud & mist risk",
                w_ms, rh
            )),
        };
    }

    // 3. Standing Lenticular Wave (brisk flow over prominent peak/ridge in subsaturated mid-level air)
    if wind_ms >= 10.5
        && (0.65..=2.4).contains(&froude)
        && relief_scale_m >= 420.0
        && (42.0..=72.0).contains(&rh)
    {
        let wave_str = (((wind_ms as f32 - 9.5) / 12.0).clamp(0.25, 1.0))
            * ((relief_scale_m / 1100.0).clamp(0.4, 1.0));
        let mid_d = (6.0 + 8.0 * wave_str).clamp(5.0, 14.0);
        let high_d = (4.0 + 8.0 * wave_str).clamp(4.0, 12.0);
        return OrographicAdjustment {
            regime: OrographicRegime::StandingLenticularWave,
            vertical_vel_ms: w_ms,
            upwind_barrier_m,
            froude_number: froude,
            low_cloud_delta_pct: 0.0,
            mid_cloud_delta_pct: mid_d,
            high_cloud_delta_pct: high_d,
            gate_boost_pct: 4.0 * wave_str,
            summary: Some(format!(
                "Standing lenticular wave regime ({:.0} km/h cross-ridge flow, Fr={:.2}) — prime sculpted alpenglow wave clouds",
                wind_speed_kmh, froude
            )),
        };
    }

    OrographicAdjustment {
        regime: OrographicRegime::Neutral,
        vertical_vel_ms: w_ms,
        upwind_barrier_m,
        froude_number: froude,
        ..Default::default()
    }
}

/// Evaluates 3D Wind × Terrain orographic cloud/Foehn physics using the loaded `HybridTerrain` DEM.
/// `wind_dir_from_deg` is meteorological wind direction (degrees clockwise from North FROM which wind blows).
pub fn evaluate_orographic_terrain(
    terrain: &HybridTerrain,
    lat: f64,
    lon: f64,
    target_elev_m: f64,
    wind_speed_kmh: f64,
    wind_dir_from_deg: f64,
    rh_pct: f64,
) -> OrographicAdjustment {
    let mut samples: Vec<(f64, f64)> = Vec::with_capacity(6);
    for d_km in [1.5_f64, 3.0, 5.5, 8.0, 11.0] {
        let (slat, slon) = step_latlon_km(lat, lon, wind_dir_from_deg, d_km);
        let z = terrain.elevation_m(slat, slon);
        if z.is_finite() {
            samples.push((d_km, z));
        }
    }
    evaluate_orographic_from_profile(target_elev_m, wind_speed_kmh, rh_pct, &samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_orographic_windward_cap_vs_leeward_foehn_and_lenticular() {
        // 1. Windward slope climbing from 900m valley to 2600m peak under moist 45 km/h flow -> Cap Cloud
        let windward = evaluate_orographic_from_profile(
            2600.0,
            45.0,
            84.0,
            &[(1.5, 2200.0), (3.0, 1800.0), (6.0, 1250.0), (9.0, 900.0)],
        );
        assert_eq!(windward.regime, OrographicRegime::WindwardCapCloud);
        assert!(windward.low_cloud_delta_pct >= 8.0);
        assert!(windward.vertical_vel_ms > 0.5);

        // 2. Leeward valley (1200m) downwind of 3000m barrier under 50 km/h cross-ridge wind -> Foehn Gap
        let leeward = evaluate_orographic_from_profile(
            1200.0,
            50.0,
            58.0,
            &[(1.5, 1950.0), (3.0, 2650.0), (6.0, 3000.0), (9.0, 2200.0)],
        );
        assert_eq!(leeward.regime, OrographicRegime::LeewardFoehnGap);
        assert!(leeward.low_cloud_delta_pct <= -8.0);
        assert!(leeward.gate_boost_pct >= 5.0);

        // 3. Standing lenticular wave over prominent 2600m isolated peak with brisk dry-ish 55 km/h flow
        let lenti = evaluate_orographic_from_profile(
            2600.0,
            55.0,
            55.0,
            &[(2.0, 2100.0), (5.0, 1650.0), (9.0, 1200.0)],
        );
        assert_eq!(lenti.regime, OrographicRegime::StandingLenticularWave);
        assert!(lenti.mid_cloud_delta_pct >= 5.0);
        assert!(lenti.high_cloud_delta_pct >= 4.0);
    }
}
