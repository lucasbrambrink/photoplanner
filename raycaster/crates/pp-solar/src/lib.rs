use chrono::{DateTime, Datelike, NaiveDate, TimeZone, Timelike, Utc};
use serde::{Deserialize, Serialize};

/// Angular radius of the solar disc in degrees (~16 arcminutes = 0.2666°).
pub const SOLAR_DISC_RADIUS_DEG: f64 = 0.2666;

/// Angular radius of the lunar disc in degrees (~15.5 arcminutes = 0.258°).
pub const LUNAR_DISC_RADIUS_DEG: f64 = 0.2583;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SolarPosition {
    /// Degrees clockwise from True North [0.0, 360.0)
    pub azimuth_deg: f64,
    /// Geometric elevation above mathematical horizon in degrees [-90.0, 90.0]
    pub geometric_elevation_deg: f64,
    /// Apparent elevation including standard atmospheric refraction in degrees
    pub apparent_elevation_deg: f64,
    /// True if apparent elevation is between -1.0° and +6.0° (Golden Hour)
    pub is_golden_hour: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LunarPosition {
    /// Degrees clockwise from True North [0.0, 360.0)
    pub azimuth_deg: f64,
    /// Topocentric geometric elevation above mathematical horizon in degrees [-90.0, 90.0]
    pub geometric_elevation_deg: f64,
    /// Apparent elevation including topocentric parallax and atmospheric refraction in degrees
    pub apparent_elevation_deg: f64,
    /// Illuminated fraction of the lunar disc [0.0, 1.0]
    pub illuminated_fraction: f64,
    /// Lunar phase elongation angle [0.0, 360.0): 0° = New, 90° = First Quarter, 180° = Full, 270° = Third Quarter
    pub phase_angle_deg: f64,
    /// Human-readable lunar phase label (e.g. "Waxing Crescent", "Full Moon")
    pub phase_name: String,
    /// Earth-Moon center distance in kilometers
    pub distance_km: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GalacticCorePosition {
    /// Azimuth of Sagittarius A* (Galactic Center) in degrees clockwise from True North [0.0, 360.0)
    pub azimuth_deg: f64,
    /// Geometric elevation in degrees [-90.0, 90.0]
    pub geometric_elevation_deg: f64,
    /// Apparent elevation including atmospheric refraction in degrees
    pub apparent_elevation_deg: f64,
    /// True when the Galactic Core is above the mathematical flat horizon (apparent_elevation_deg > 0.0)
    pub is_above_horizon: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolarAlignmentWindow {
    pub date: String,
    pub start_utc: DateTime<Utc>,
    pub peak_utc: DateTime<Utc>,
    pub end_utc: DateTime<Utc>,
    /// Local solar time string (approximate or timezone-shifted for display)
    pub peak_local_solar_time: String,
    pub sun_azimuth_deg: f64,
    pub sun_elevation_deg: f64,
    /// Clearance above the notch floor in degrees
    pub clearance_above_floor_deg: f64,
    /// Depth below the flanking notch walls in degrees (measures beam collimation/contrast)
    pub depth_below_walls_deg: f64,
    /// Event phase ("Sunrise" or "Sunset")
    pub phase: String,
}

/// Computes high-precision solar azimuth and elevation for a given WGS84 coordinate and UTC timestamp.
/// Based on the NOAA / Meeus Astronomical Algorithms equations with Bennett atmospheric refraction.
pub fn solar_position(lat_deg: f64, lon_deg: f64, dt: DateTime<Utc>) -> SolarPosition {
    let jd = julian_day(dt);
    let jc = (jd - 2451545.0) / 36525.0; // Julian century from J2000.0

    // Geometric mean longitude of the sun (deg)
    let l0 = (280.46646 + jc * (36000.76983 + jc * 0.0003032)).rem_euclid(360.0);
    // Geometric mean anomaly of the sun (deg)
    let m = 357.52911 + jc * (35999.05029 - 0.0001537 * jc);
    let m_rad = m.to_radians();

    // Eccentricity of Earth's orbit
    let e = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc);

    // Sun equation of center
    let c = m_rad.sin() * (1.914602 - jc * (0.004817 + 0.000014 * jc))
        + (2.0 * m_rad).sin() * (0.019993 - 0.000101 * jc)
        + (3.0 * m_rad).sin() * 0.000289;

    // Sun true longitude & apparent longitude
    let true_long = l0 + c;
    let omega = 125.04 - 1934.136 * jc;
    let lambda = true_long - 0.00569 - 0.00478 * omega.to_radians().sin();

    // Obliquity of the ecliptic
    let mean_obliq = 23.0
        + (26.0 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60.0) / 60.0;
    let obliq_corr = mean_obliq + 0.00256 * omega.to_radians().cos();

    let lambda_rad = lambda.to_radians();
    let obliq_rad = obliq_corr.to_radians();

    // Solar declination
    let sin_dec = obliq_rad.sin() * lambda_rad.sin();
    let dec_rad = sin_dec.asin();

    // Equation of time (minutes)
    let y = (obliq_rad / 2.0).tan().powi(2);
    let l0_rad = l0.to_radians();
    let eq_time_min = 4.0
        * (y * (2.0 * l0_rad).sin() - 2.0 * e * m_rad.sin()
            + 4.0 * e * y * m_rad.sin() * (2.0 * l0_rad).cos()
            - 0.5 * y * y * (4.0 * l0_rad).sin()
            - 1.25 * e * e * (2.0 * m_rad).sin())
        .to_degrees();

    // True solar time
    let utc_minutes =
        dt.hour() as f64 * 60.0 + dt.minute() as f64 + dt.second() as f64 / 60.0;
    let true_solar_time_min = (utc_minutes + eq_time_min + 4.0 * lon_deg).rem_euclid(1440.0);

    // Hour angle (degrees)
    let hour_angle_deg = if true_solar_time_min / 4.0 < 0.0 {
        true_solar_time_min / 4.0 + 180.0
    } else {
        true_solar_time_min / 4.0 - 180.0
    };
    let ha_rad = hour_angle_deg.to_radians();
    let lat_rad = lat_deg.to_radians();

    // Solar zenith angle
    let cos_zenith = (lat_rad.sin() * dec_rad.sin()
        + lat_rad.cos() * dec_rad.cos() * ha_rad.cos())
    .clamp(-1.0, 1.0);
    let zenith_rad = cos_zenith.acos();
    let zenith_deg = zenith_rad.to_degrees();
    let geom_elev_deg = 90.0 - zenith_deg;

    // Singularity-free horizontal azimuth via atan2(East, North) (accurate near zenith & poles)
    let east = -dec_rad.cos() * ha_rad.sin();
    let north = lat_rad.cos() * dec_rad.sin() - lat_rad.sin() * dec_rad.cos() * ha_rad.cos();
    let azimuth_deg = if east.abs() > 1e-12 || north.abs() > 1e-12 {
        east.atan2(north).to_degrees().rem_euclid(360.0)
    } else if dec_rad > lat_rad {
        0.0
    } else {
        180.0
    };

    // Atmospheric refraction correction (NOAA/Bennett standard sea-level formula)
    let refraction_deg = atmospheric_refraction_deg(geom_elev_deg);
    let apparent_elev_deg = geom_elev_deg + refraction_deg;

    SolarPosition {
        azimuth_deg,
        geometric_elevation_deg: geom_elev_deg,
        apparent_elevation_deg: apparent_elev_deg,
        is_golden_hour: (-1.0..=6.5).contains(&apparent_elev_deg),
    }
}

/// Atmospheric refraction in degrees as a function of geometric elevation, scaled by local
/// atmospheric pressure (`hPa`) and temperature (`°C`) per Bennett / Saemundsson standard scaling.
pub fn atmospheric_refraction_deg_with_atm(
    geom_elev_deg: f64,
    pressure_hpa: f64,
    temp_c: f64,
) -> f64 {
    if geom_elev_deg > 85.0 {
        return 0.0;
    }
    let te = geom_elev_deg.to_radians().tan();
    let r_arcsec = if geom_elev_deg > 5.0 {
        58.1 / te - 0.07 / te.powi(3) + 0.000086 / te.powi(5)
    } else if geom_elev_deg > -0.575 {
        1735.0
            + geom_elev_deg
                * (-518.2
                    + geom_elev_deg
                        * (103.4 + geom_elev_deg * (-12.79 + geom_elev_deg * 0.711)))
    } else if geom_elev_deg > -5.0 {
        // Smooth continuation into twilight without blowing up at tan(0)
        (-20.774 / te).clamp(0.0, 2200.0)
    } else {
        0.0
    };
    let p_scale = (pressure_hpa.clamp(150.0, 1080.0) / 1013.25)
        * (283.15 / (temp_c.clamp(-65.0, 55.0) + 273.15));
    (r_arcsec / 3600.0) * p_scale
}

/// Atmospheric refraction in degrees at altitude `elev_m` (ASL) and temperature `temp_c` (°C),
/// using barometric pressure scaling for high-altitude peaks.
pub fn atmospheric_refraction_deg_at_elev(geom_elev_deg: f64, elev_m: f64, temp_c: f64) -> f64 {
    let h = elev_m.clamp(-400.0, 12_000.0);
    let pressure_hpa = 1013.25 * (1.0 - 2.25577e-5 * h).max(0.1).powf(5.25588);
    atmospheric_refraction_deg_with_atm(geom_elev_deg, pressure_hpa, temp_c)
}

/// Standard sea-level atmospheric refraction in degrees as a function of geometric elevation.
pub fn atmospheric_refraction_deg(geom_elev_deg: f64) -> f64 {
    atmospheric_refraction_deg_with_atm(geom_elev_deg, 1013.25, 10.0)
}

fn julian_day(dt: DateTime<Utc>) -> f64 {
    let mut y = dt.year() as i64;
    let mut m = dt.month() as i64;
    let d = dt.day() as f64
        + (dt.hour() as f64 + dt.minute() as f64 / 60.0 + dt.second() as f64 / 3600.0) / 24.0;

    if m <= 2 {
        y -= 1;
        m += 12;
    }
    let a = y / 100;
    let b = 2 - a + (a / 4);
    (365.25 * (y + 4716) as f64).floor()
        + (30.6001 * (m + 1) as f64).floor()
        + d
        + b as f64
        - 1524.5
}

/// Returns the annual (sunrise_min_az, sunrise_max_az, sunset_min_az, sunset_max_az)
/// for a given latitude, expanded by 18 degrees to account for high terrain horizons.
/// Above the Arctic/Antarctic circles (`|lat| >= 66.5°`), spans full 0..180° / 180..360° for midnight sun.
pub fn annual_solar_azimuth_windows(lat_deg: f64) -> ((f64, f64), (f64, f64)) {
    if lat_deg.abs() >= 66.5 {
        return ((0.0, 180.0), (180.0, 360.0));
    }
    let lat_rad = lat_deg.to_radians();
    let max_dec_rad = 23.44_f64.to_radians();
    let cos_az = (max_dec_rad.sin() / lat_rad.cos().max(1e-6)).clamp(-1.0, 1.0);
    let solstice_offset = (90.0 - cos_az.acos().to_degrees()).abs() + 18.0; // +18° margin for high mountain horizons
    let sr_min = (90.0 - solstice_offset).max(0.0);
    let sr_max = (90.0 + solstice_offset).min(180.0);
    let ss_min = (270.0 - solstice_offset).max(180.0);
    let ss_max = (270.0 + solstice_offset).min(360.0);
    ((sr_min, sr_max), (ss_min, ss_max))
}

/// Searches across a given year (or range of days) to find exact timestamps when the sun
/// passes through a terrain Light Notch defined by `(notch_az_deg, notch_width_deg, floor_elev_deg, wall_elev_deg)`.
#[allow(clippy::too_many_arguments)]
pub fn find_notch_solar_alignments(
    lat_deg: f64,
    lon_deg: f64,
    year: i32,
    notch_az_deg: f64,
    notch_width_deg: f64,
    floor_elev_deg: f64,
    wall_elev_deg: f64,
    max_results: usize,
) -> Vec<SolarAlignmentWindow> {
    let mut alignments = Vec::new();
    let half_w = (notch_width_deg / 2.0).max(0.25);
    let is_sunrise = notch_az_deg < 180.0;

    // Approximate UTC offset in hours from longitude for search window centering
    let approx_tz_hours = (lon_deg / 15.0).round() as i64;

    // Include leap day 366 and full half-day search windows so high latitudes (Alaska/Norway) are covered
    for day_of_year in 1..=366 {
        let Some(date) = NaiveDate::from_yo_opt(year, day_of_year) else {
            continue;
        };

        let (start_local_hr, end_local_hr) = if lat_deg.abs() >= 52.0 {
            if is_sunrise { (0, 13) } else { (11, 24) }
        } else if is_sunrise {
            (3, 12)
        } else {
            (13, 22)
        };

        let base_dt = Utc.from_utc_datetime(&date.and_hms_opt(0, 0, 0).unwrap());
        let search_start =
            base_dt + chrono::Duration::hours(start_local_hr - approx_tz_hours);
        let search_end = base_dt + chrono::Duration::hours(end_local_hr - approx_tz_hours);

        // Coarse check every 6 minutes first
        let mut hit_coarse = false;
        let mut t = search_start;
        while t <= search_end {
            let pos = solar_position(lat_deg, lon_deg, t);
            let az_diff = (pos.azimuth_deg - notch_az_deg + 540.0).rem_euclid(360.0) - 180.0;
            if az_diff.abs() <= half_w + 1.5
                && pos.apparent_elevation_deg >= floor_elev_deg - 1.5
                && pos.apparent_elevation_deg <= wall_elev_deg + 1.5
            {
                hit_coarse = true;
                break;
            }
            t += chrono::Duration::minutes(6);
        }

        if !hit_coarse {
            continue;
        }

        // Fine 1-minute sweep
        let mut window_start: Option<DateTime<Utc>> = None;
        let mut window_end: Option<DateTime<Utc>> = None;
        let mut best_sample: Option<(DateTime<Utc>, SolarPosition, f64)> = None;

        let mut t = search_start;
        while t <= search_end {
            let pos = solar_position(lat_deg, lon_deg, t);
            let az_diff = (pos.azimuth_deg - notch_az_deg + 540.0).rem_euclid(360.0) - 180.0;

            // Sun upper limb clears notch floor, and sun center is still below flanking notch walls
            let clears_floor =
                pos.apparent_elevation_deg + SOLAR_DISC_RADIUS_DEG >= floor_elev_deg;
            let below_walls = pos.apparent_elevation_deg <= wall_elev_deg;

            if az_diff.abs() <= half_w && clears_floor && below_walls {
                if window_start.is_none() {
                    window_start = Some(t);
                }
                window_end = Some(t);

                let score = (half_w - az_diff.abs())
                    + (wall_elev_deg - pos.apparent_elevation_deg).min(2.0);
                if best_sample.as_ref().is_none_or(|b| score > b.2) {
                    best_sample = Some((t, pos, score));
                }
            }
            t += chrono::Duration::minutes(1);
        }

        if let (Some(ws), Some(we), Some((peak_t, peak_pos, _))) =
            (window_start, window_end, best_sample)
        {
            let local_t = peak_t + chrono::Duration::hours(approx_tz_hours);
            alignments.push(SolarAlignmentWindow {
                date: date.format("%Y-%m-%d").to_string(),
                start_utc: ws,
                peak_utc: peak_t,
                end_utc: we,
                peak_local_solar_time: local_t.format("%H:%M").to_string(),
                sun_azimuth_deg: (peak_pos.azimuth_deg * 100.0).round() / 100.0,
                sun_elevation_deg: (peak_pos.apparent_elevation_deg * 100.0).round() / 100.0,
                clearance_above_floor_deg: ((peak_pos.apparent_elevation_deg - floor_elev_deg)
                    * 100.0)
                    .round()
                    / 100.0,
                depth_below_walls_deg: ((wall_elev_deg - peak_pos.apparent_elevation_deg) * 100.0)
                    .round()
                    / 100.0,
                phase: if is_sunrise {
                    "Sunrise".to_string()
                } else {
                    "Sunset".to_string()
                },
            });

            if alignments.len() >= max_results {
                break;
            }
        }
    }

    alignments
}

/// Computes high-precision lunar azimuth, topocentric elevation, illuminated fraction,
/// and lunar phase name for a given WGS84 coordinate and UTC timestamp.
/// Uses Jean Meeus (*Astronomical Algorithms*, Ch. 47 & 48) periodic series + topocentric parallax.
pub fn lunar_position(lat_deg: f64, lon_deg: f64, dt: DateTime<Utc>) -> LunarPosition {
    let jd = julian_day(dt);
    let t = (jd - 2451545.0) / 36525.0; // Julian centuries since J2000.0

    // Moon's mean longitude L' (deg)
    let l_prime = (218.3164477
        + 481267.88123421 * t
        - 0.0015786 * t * t
        + t * t * t / 538841.0)
        .rem_euclid(360.0);

    // Mean elongation of the Moon D (deg)
    let d = (297.8501921
        + 445267.1114034 * t
        - 0.0018819 * t * t
        + t * t * t / 545868.0)
        .rem_euclid(360.0);

    // Sun's mean anomaly M (deg)
    let m = (357.5291092
        + 35999.0502909 * t
        - 0.0001536 * t * t
        + t * t * t / 24490000.0)
        .rem_euclid(360.0);

    // Moon's mean anomaly M' (deg)
    let m_prime = (134.9633964
        + 477198.8675055 * t
        + 0.0087414 * t * t
        + t * t * t / 69699.0)
        .rem_euclid(360.0);

    // Moon's argument of latitude F (deg)
    let f = (93.2720950
        + 483202.0175233 * t
        - 0.0036539 * t * t
        - t * t * t / 3526000.0)
        .rem_euclid(360.0);

    let d_rad = d.to_radians();
    let m_rad = m.to_radians();
    let mp_rad = m_prime.to_radians();
    let f_rad = f.to_radians();

    // Principal periodic terms for lunar ecliptic longitude (deg)
    let delta_lon = 6.288774 * mp_rad.sin()
        + 1.274027 * (2.0 * d_rad - mp_rad).sin()
        + 0.658314 * (2.0 * d_rad).sin()
        + 0.213618 * (2.0 * mp_rad).sin()
        - 0.185116 * m_rad.sin()
        - 0.114332 * (2.0 * f_rad).sin()
        + 0.058793 * (2.0 * d_rad - 2.0 * mp_rad).sin()
        + 0.057066 * (2.0 * d_rad - m_rad - mp_rad).sin()
        + 0.053322 * (2.0 * d_rad + mp_rad).sin()
        + 0.045758 * (2.0 * d_rad - m_rad).sin()
        - 0.040923 * (m_rad - mp_rad).sin()
        - 0.034720 * d_rad.sin()
        - 0.030383 * (m_rad + mp_rad).sin()
        + 0.015327 * (2.0 * d_rad - 2.0 * f_rad).sin();

    // Principal periodic terms for lunar ecliptic latitude (deg)
    let delta_lat = 5.128122 * f_rad.sin()
        + 0.280602 * (mp_rad + f_rad).sin()
        + 0.277693 * (mp_rad - f_rad).sin()
        + 0.173237 * (2.0 * d_rad - f_rad).sin()
        + 0.055413 * (2.0 * d_rad - mp_rad + f_rad).sin()
        + 0.046271 * (2.0 * d_rad - mp_rad - f_rad).sin()
        + 0.032573 * (2.0 * d_rad + f_rad).sin()
        + 0.017198 * (2.0 * mp_rad + f_rad).sin();

    // Principal periodic terms for Earth-Moon distance (km)
    let distance_km = 385000.56
        - 20905.355 * mp_rad.cos()
        - 3699.111 * (2.0 * d_rad - mp_rad).cos()
        - 2955.968 * (2.0 * d_rad).cos()
        - 569.925 * (2.0 * mp_rad).cos()
        + 246.158 * (2.0 * d_rad - 2.0 * mp_rad).cos()
        - 152.138 * (2.0 * d_rad - m_rad - mp_rad).cos()
        - 170.733 * (2.0 * d_rad + mp_rad).cos()
        - 204.586 * (2.0 * d_rad - m_rad).cos();

    let lambda_moon = (l_prime + delta_lon).rem_euclid(360.0);
    let beta_moon = delta_lat;

    // Obliquity of the ecliptic
    let eps_deg = 23.4392911 - 0.0130042 * t;
    let eps_rad = eps_deg.to_radians();
    let lam_rad = lambda_moon.to_radians();
    let bet_rad = beta_moon.to_radians();

    // Ecliptic -> Geocentric Equatorial (RA alpha, Dec delta)
    let sin_dec = bet_rad.sin() * eps_rad.cos() + bet_rad.cos() * eps_rad.sin() * lam_rad.sin();
    let dec_rad = sin_dec.clamp(-1.0, 1.0).asin();
    let y = lam_rad.sin() * eps_rad.cos() - bet_rad.tan() * eps_rad.sin();
    let x = lam_rad.cos();
    let ra_deg = y.atan2(x).to_degrees().rem_euclid(360.0);

    // Greenwich Mean Sidereal Time (GMST) & Local Sidereal Time (LST) in degrees
    let gmst_deg = (280.46061837
        + 360.98564736629 * (jd - 2451545.0)
        + 0.000387933 * t * t)
        .rem_euclid(360.0);
    let lst_deg = (gmst_deg + lon_deg).rem_euclid(360.0);

    // Local Hour Angle H
    let ha_deg = (lst_deg - ra_deg + 540.0).rem_euclid(360.0) - 180.0;
    let ha_rad = ha_deg.to_radians();
    let lat_rad = lat_deg.to_radians();

    // Geocentric elevation & singularity-free azimuth
    let sin_alt_geo =
        (lat_rad.sin() * dec_rad.sin() + lat_rad.cos() * dec_rad.cos() * ha_rad.cos()).clamp(-1.0, 1.0);
    let alt_geo_rad = sin_alt_geo.asin();

    let east_m = -dec_rad.cos() * ha_rad.sin();
    let north_m = lat_rad.cos() * dec_rad.sin() - lat_rad.sin() * dec_rad.cos() * ha_rad.cos();
    let azimuth_deg = if east_m.abs() > 1e-12 || north_m.abs() > 1e-12 {
        east_m.atan2(north_m).to_degrees().rem_euclid(360.0)
    } else if dec_rad > lat_rad {
        0.0
    } else {
        180.0
    };

    // Topocentric parallax correction in altitude: pi = asin(R_earth / distance_km)
    let horiz_parallax_deg = (6378.14 / distance_km).clamp(-1.0, 1.0).asin().to_degrees();
    let parallax_in_alt_deg = horiz_parallax_deg * alt_geo_rad.cos();
    let geom_elev_deg = alt_geo_rad.to_degrees() - parallax_in_alt_deg;
    let apparent_elev_deg = geom_elev_deg + atmospheric_refraction_deg(geom_elev_deg);

    // Solar ecliptic longitude for accurate lunar phase elongation (0..360°)
    let l0_sun = (280.46646 + t * 36000.76983).rem_euclid(360.0);
    let c_sun = m_rad.sin() * 1.914602 + (2.0 * m_rad).sin() * 0.019993;
    let lambda_sun = (l0_sun + c_sun).rem_euclid(360.0);
    let phase_angle_deg = (lambda_moon - lambda_sun).rem_euclid(360.0);

    // Geocentric elongation psi between Moon and Sun
    let cos_psi = bet_rad.cos() * (lambda_moon - lambda_sun).to_radians().cos();
    let sin_psi = (1.0 - cos_psi * cos_psi).max(0.0).sqrt();
    // Phase angle i in radians (Meeus eq. 48.2)
    let i_rad = (149_597_870.0 * sin_psi)
        .atan2(distance_km - 149_597_870.0 * cos_psi);
    let illuminated_fraction = ((1.0 + i_rad.cos()) * 0.5).clamp(0.0, 1.0);

    let phase_name = match phase_angle_deg {
        a if !(12.0..348.0).contains(&a) => "New Moon",
        a if a < 78.0 => "Waxing Crescent",
        a if a < 102.0 => "First Quarter",
        a if a < 168.0 => "Waxing Gibbous",
        a if a < 192.0 => "Full Moon",
        a if a < 258.0 => "Waning Gibbous",
        a if a < 282.0 => "Third Quarter",
        _ => "Waning Crescent",
    }
    .to_string();

    LunarPosition {
        azimuth_deg: (azimuth_deg * 100.0).round() / 100.0,
        geometric_elevation_deg: (geom_elev_deg * 100.0).round() / 100.0,
        apparent_elevation_deg: (apparent_elev_deg * 100.0).round() / 100.0,
        illuminated_fraction: (illuminated_fraction * 1000.0).round() / 1000.0,
        phase_angle_deg: (phase_angle_deg * 10.0).round() / 10.0,
        phase_name,
        distance_km: distance_km.round(),
    }
}

/// Computes the horizontal azimuth and elevation of the Galactic Center (Sagittarius A*:
/// J2000 RA = 17h 45m 40.04s = 266.4168°, Dec = -29° 00' 28.1" = -29.0078°) for a given
/// WGS84 coordinate and UTC timestamp.
pub fn galactic_core_position(lat_deg: f64, lon_deg: f64, dt: DateTime<Utc>) -> GalacticCorePosition {
    let jd = julian_day(dt);
    let t = (jd - 2451545.0) / 36525.0;

    // J2000 coordinates of Sagittarius A* with first-order precession to epoch of date
    let ra0_deg = 266.4168_f64;
    let dec0_deg = -29.0078_f64;
    let ra0_rad = ra0_deg.to_radians();
    let dec0_rad = dec0_deg.to_radians();

    // Annual precession in RA (m_prec ≈ 0.012812°/yr, n_prec ≈ 0.005567°/yr)
    let years = t * 100.0;
    let d_ra_deg = (0.012812 + 0.005567 * ra0_rad.sin() * dec0_rad.tan()) * years;
    let d_dec_deg = 0.005567 * ra0_rad.cos() * years;

    let ra_deg = (ra0_deg + d_ra_deg).rem_euclid(360.0);
    let dec_rad = (dec0_deg + d_dec_deg).to_radians();

    let gmst_deg = (280.46061837
        + 360.98564736629 * (jd - 2451545.0)
        + 0.000387933 * t * t)
        .rem_euclid(360.0);
    let lst_deg = (gmst_deg + lon_deg).rem_euclid(360.0);

    let ha_deg = (lst_deg - ra_deg + 540.0).rem_euclid(360.0) - 180.0;
    let ha_rad = ha_deg.to_radians();
    let lat_rad = lat_deg.to_radians();

    let sin_alt =
        (lat_rad.sin() * dec_rad.sin() + lat_rad.cos() * dec_rad.cos() * ha_rad.cos()).clamp(-1.0, 1.0);
    let geom_elev_deg = sin_alt.asin().to_degrees();

    let east_g = -dec_rad.cos() * ha_rad.sin();
    let north_g = lat_rad.cos() * dec_rad.sin() - lat_rad.sin() * dec_rad.cos() * ha_rad.cos();
    let azimuth_deg = if east_g.abs() > 1e-12 || north_g.abs() > 1e-12 {
        east_g.atan2(north_g).to_degrees().rem_euclid(360.0)
    } else if dec_rad > lat_rad {
        0.0
    } else {
        180.0
    };

    let apparent_elev_deg = geom_elev_deg + atmospheric_refraction_deg(geom_elev_deg);

    GalacticCorePosition {
        azimuth_deg: (azimuth_deg * 100.0).round() / 100.0,
        geometric_elevation_deg: (geom_elev_deg * 100.0).round() / 100.0,
        apparent_elevation_deg: (apparent_elev_deg * 100.0).round() / 100.0,
        is_above_horizon: apparent_elev_deg > 0.0,
    }
}

/// Converts J2000 equatorial `(ra_deg, dec_deg)` with first-order precession to a unit vector
/// in PhotoPlanner's right-handed world frame `(+X East, +Y Up, +Z South)` for `(lat, lon, dt)`.
fn equatorial_j2000_to_world_eus(
    ra0_deg: f64,
    dec0_deg: f64,
    lat_deg: f64,
    lon_deg: f64,
    dt: DateTime<Utc>,
) -> [f64; 3] {
    let jd = julian_day(dt);
    let t = (jd - 2451545.0) / 36525.0;
    let years = t * 100.0;
    let ra0_rad = ra0_deg.to_radians();
    let dec0_rad = dec0_deg.to_radians();
    let d_ra_deg = (0.012812 + 0.005567 * ra0_rad.sin() * dec0_rad.tan()) * years;
    let d_dec_deg = 0.005567 * ra0_rad.cos() * years;

    let ra_deg = (ra0_deg + d_ra_deg).rem_euclid(360.0);
    let dec_rad = (dec0_deg + d_dec_deg).to_radians();
    let gmst_deg = (280.46061837
        + 360.98564736629 * (jd - 2451545.0)
        + 0.000387933 * t * t)
        .rem_euclid(360.0);
    let lst_deg = (gmst_deg + lon_deg).rem_euclid(360.0);
    let ha_rad = ((lst_deg - ra_deg + 540.0).rem_euclid(360.0) - 180.0).to_radians();
    let lat_rad = lat_deg.to_radians();

    let east = -dec_rad.cos() * ha_rad.sin();
    let up = lat_rad.sin() * dec_rad.sin() + lat_rad.cos() * dec_rad.cos() * ha_rad.cos();
    let south = lat_rad.sin() * dec_rad.cos() * ha_rad.cos() - lat_rad.cos() * dec_rad.sin();
    let len = (east * east + up * up + south * south).sqrt().max(1e-12);
    [east / len, up / len, south / len]
}

/// Returns the exact orthonormal Galactic coordinate basis `(gal_center, gal_east, gal_north)`
/// in PhotoPlanner's right-handed world axes `(+X East, +Y Up, +Z South)` at `(lat, lon, dt)`:
/// - `gal_center`: `(l = 0°, b = 0°)` Sagittarius A* Galactic Core
/// - `gal_east`:   `(l = +90°, b = 0°)` Cygnus arm along the Galactic Plane
/// - `gal_north`:  `(b = +90°)` North Galactic Pole
pub fn galactic_frame_world_axes(
    lat_deg: f64,
    lon_deg: f64,
    dt: DateTime<Utc>,
) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let gc = equatorial_j2000_to_world_eus(266.4168, -29.0078, lat_deg, lon_deg, dt);
    let ngp_raw = equatorial_j2000_to_world_eus(192.8595, 27.1283, lat_deg, lon_deg, dt);
    // Gram-Schmidt orthogonalize NGP against GC (removes sub-arcminute J2000 rounding)
    let dot_gn = gc[0] * ngp_raw[0] + gc[1] * ngp_raw[1] + gc[2] * ngp_raw[2];
    let gn_u = [
        ngp_raw[0] - dot_gn * gc[0],
        ngp_raw[1] - dot_gn * gc[1],
        ngp_raw[2] - dot_gn * gc[2],
    ];
    let gn_len = (gn_u[0] * gn_u[0] + gn_u[1] * gn_u[1] + gn_u[2] * gn_u[2])
        .sqrt()
        .max(1e-12);
    let gn = [gn_u[0] / gn_len, gn_u[1] / gn_len, gn_u[2] / gn_len];
    // Right-handed cross product: gn x gc = (l = +90°, b = 0°) Cygnus
    let ge = [
        gn[1] * gc[2] - gn[2] * gc[1],
        gn[2] * gc[0] - gn[0] * gc[2],
        gn[0] * gc[1] - gn[1] * gc[0],
    ];
    (
        [gc[0] as f32, gc[1] as f32, gc[2] as f32],
        [ge[0] as f32, ge[1] as f32, ge[2] as f32],
        [gn[0] as f32, gn[1] as f32, gn[2] as f32],
    )
}

/// Scans tonight's astronomical dark hours (`sun_el < -11°`) in 15-min steps to find the peak
/// Milky Way composition hour, returning `(best_local_hour, aim_az_deg, aim_el_deg)`.
/// Prefers the Galactic Core when it rises above horizon; during winter (when Sgr A* stays below
/// horizon at mid-northern latitudes), aims at the highest bright Milky Way plane sector instead!
pub fn best_milky_way_hour_for_date(
    lat_deg: f64,
    lon_deg: f64,
    date_str: &str,
    utc_offset_seconds: i32,
) -> (f32, f32, f32) {
    let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
        .unwrap_or_else(|_| Utc::now().date_naive());
    let mut best_score = f64::NEG_INFINITY;
    let mut best_hr = 22.5_f32;
    let mut best_az = 180.0_f32;
    let mut best_el = 25.0_f32;
    let mut found_dark = false;
    let mut darkest_el = f64::INFINITY;
    let mut darkest_hr = 0.0_f32;

    // Scan all 96 quarter-hours (00:00 .. 23:45)
    for q in 0..96 {
        let hr = q as f64 * 0.25;
        let dt = local_date_hour_to_utc(naive, hr, utc_offset_seconds);
        let sp = solar_position(lat_deg, lon_deg, dt);
        if sp.apparent_elevation_deg < darkest_el {
            darkest_el = sp.apparent_elevation_deg;
            darkest_hr = hr as f32;
        }
        if sp.apparent_elevation_deg > -11.0 {
            continue;
        }
        found_dark = true;
        let mp = lunar_position(lat_deg, lon_deg, dt);
        let moon_penalty = if mp.apparent_elevation_deg > 0.0 {
            mp.illuminated_fraction * 22.0
        } else {
            0.0
        };
        let gc = galactic_core_position(lat_deg, lon_deg, dt);
        if gc.apparent_elevation_deg > 3.0 {
            // Core is visible above horizon: strongly reward optimal 12°..38° framing height!
            let sc = 100.0 + gc.apparent_elevation_deg.min(42.0) * 1.4 - moon_penalty;
            if sc > best_score {
                best_score = sc;
                best_hr = hr as f32;
                best_az = gc.azimuth_deg as f32;
                best_el = (gc.apparent_elevation_deg as f32).clamp(12.0, 48.0);
            }
        } else {
            // Winter / off-core night: pick the highest bright Cygnus/Perseus/Orion Milky Way plane point!
            let (gc_v, ge_v, _) = galactic_frame_world_axes(lat_deg, lon_deg, dt);
            let mut best_plane_el = -90.0_f32;
            let mut best_plane_az = 180.0_f32;
            for step in 0..16 {
                let l = (step as f32) * (std::f32::consts::TAU / 16.0);
                let px = gc_v[0] * l.cos() + ge_v[0] * l.sin();
                let py = gc_v[1] * l.cos() + ge_v[1] * l.sin();
                let pz = gc_v[2] * l.cos() + ge_v[2] * l.sin();
                let el = py.clamp(-1.0, 1.0).asin().to_degrees();
                if el > best_plane_el && el < 58.0 {
                    best_plane_el = el;
                    best_plane_az = px.atan2(-pz).to_degrees().rem_euclid(360.0);
                }
            }
            let evening_pref = if !(2.0..=5.0).contains(&hr) { 6.0 } else { 0.0 };
            let sc = 30.0 + best_plane_el as f64 * 0.6 + evening_pref - moon_penalty;
            if sc > best_score {
                best_score = sc;
                best_hr = hr as f32;
                best_az = best_plane_az;
                best_el = best_plane_el.clamp(16.0, 45.0);
            }
        }
    }
    if !found_dark {
        // Polar summer white-night guard: return the darkest local hour rather than hardcoded 22:30
        let dt = local_date_hour_to_utc(naive, darkest_hr as f64, utc_offset_seconds);
        let gc = galactic_core_position(lat_deg, lon_deg, dt);
        return (
            darkest_hr,
            gc.azimuth_deg as f32,
            (gc.apparent_elevation_deg as f32).clamp(12.0, 45.0),
        );
    }
    (best_hr, best_az, best_el)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CelestialBody {
    Sun,
    Moon,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SkyArcPoint {
    /// Local clock hour in `[0.0, 24.0]`
    pub local_hour: f32,
    /// Azimuth in degrees clockwise from True North `[0.0, 360.0)`
    pub azimuth_deg: f64,
    /// Apparent elevation above horizon in degrees (includes atmospheric refraction)
    pub elevation_deg: f64,
    /// Illuminated fraction (`1.0` for Sun, `0.0..=1.0` for Moon)
    pub illuminated_fraction: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CelestialAlignmentMatch {
    pub body: CelestialBody,
    /// Local calendar date `"YYYY-MM-DD"`
    pub date_str: String,
    /// Local clock hour `[0.0, 24.0)`
    pub local_hour: f32,
    /// Formatted local time `"HH:MM"`
    pub local_time_str: String,
    pub body_az_deg: f64,
    pub body_el_deg: f64,
    /// 2D great-circle angular separation between target `(az, el)` and celestial body center (deg)
    pub angular_error_deg: f64,
    /// Event label (e.g. `"Sunrise"`, `"Sunset"`, `"Sun"`, or lunar phase like `"Full Moon"`)
    pub phase_label: String,
    /// Lunar illumination percentage (`0.0..=100.0`) when `body == CelestialBody::Moon`
    pub illuminated_pct: Option<f32>,
}

fn local_date_hour_to_utc(
    date: NaiveDate,
    local_hour: f64,
    utc_offset_seconds: i32,
) -> DateTime<Utc> {
    let base_utc = Utc.from_utc_datetime(&date.and_hms_opt(0, 0, 0).unwrap());
    let delta_secs = (local_hour * 3600.0).round() as i64 - utc_offset_seconds as i64;
    base_utc + chrono::Duration::seconds(delta_secs)
}

fn spherical_angular_sep_deg(az1_deg: f64, el1_deg: f64, az2_deg: f64, el2_deg: f64) -> f64 {
    let daz = ((az1_deg - az2_deg + 540.0).rem_euclid(360.0) - 180.0).to_radians();
    let el1 = el1_deg.to_radians();
    let el2 = el2_deg.to_radians();
    let cos_sep = (el1.sin() * el2.sin() + el1.cos() * el2.cos() * daz.cos()).clamp(-1.0, 1.0);
    cos_sep.acos().to_degrees()
}

fn format_local_hour_hhmm(local_hour: f32) -> String {
    let total_mins = (local_hour.rem_euclid(24.0) * 60.0).round() as u32 % (24 * 60);
    format!("{:02}:{:02}", total_mins / 60, total_mins % 60)
}

/// Computes 49 half-hour samples (`0.0, 0.5, ..., 24.0`) of today's Sun & Moon sky arcs
/// for the given location, date `"YYYY-MM-DD"`, and local UTC offset in seconds.
pub fn compute_day_sky_arcs(
    lat_deg: f64,
    lon_deg: f64,
    date_str: &str,
    utc_offset_seconds: i32,
) -> (Vec<SkyArcPoint>, Vec<SkyArcPoint>) {
    let date = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
        .unwrap_or_else(|_| Utc::now().date_naive());
    let mut sun_arc = Vec::with_capacity(49);
    let mut moon_arc = Vec::with_capacity(49);

    for step in 0..=48 {
        let local_hour = step as f32 * 0.5;
        let dt = local_date_hour_to_utc(date, local_hour as f64, utc_offset_seconds);
        let sp = solar_position(lat_deg, lon_deg, dt);
        let mp = lunar_position(lat_deg, lon_deg, dt);

        sun_arc.push(SkyArcPoint {
            local_hour,
            azimuth_deg: sp.azimuth_deg,
            elevation_deg: sp.apparent_elevation_deg,
            illuminated_fraction: 1.0,
        });
        moon_arc.push(SkyArcPoint {
            local_hour,
            azimuth_deg: mp.azimuth_deg,
            elevation_deg: mp.apparent_elevation_deg,
            illuminated_fraction: mp.illuminated_fraction as f32,
        });
    }

    (sun_arc, moon_arc)
}

/// Searches `days_ahead` days starting from `start_date` (`"YYYY-MM-DD"`) to find exact dates and
/// local minutes when the Sun or a bright Gibbous/Full Moon (`illuminated_fraction >= min_moon_illum`)
/// aligns within `tolerance_deg` of the aimed `(target_az_deg, target_el_deg)` composition vector.
///
/// Deduplicates multi-day passages to keep the single tightest day per seasonal Sun pass or lunar
/// lunation, returning results sorted chronologically.
#[allow(clippy::too_many_arguments)]
pub fn find_composition_alignments(
    lat_deg: f64,
    lon_deg: f64,
    start_date: &str,
    utc_offset_seconds: i32,
    target_az_deg: f64,
    target_el_deg: f64,
    tolerance_deg: f64,
    days_ahead: i32,
    min_moon_illum: f64,
    max_results: usize,
) -> Vec<CelestialAlignmentMatch> {
    if max_results == 0 || days_ahead <= 0 || target_el_deg < -1.5 || target_el_deg > 88.0 {
        return Vec::new();
    }

    let base_date = NaiveDate::parse_from_str(start_date, "%Y-%m-%d")
        .unwrap_or_else(|_| Utc::now().date_naive());
    let tol = tolerance_deg.clamp(0.2, 8.0);
    let target_az = target_az_deg.rem_euclid(360.0);

    // Spherical declination of the aimed target vector: sin(dec) = sin(lat)sin(el) + cos(lat)cos(el)cos(az)
    let lat_r = lat_deg.to_radians();
    let el_r = target_el_deg.to_radians();
    let az_r = target_az.to_radians();
    let sin_dec = (lat_r.sin() * el_r.sin() + lat_r.cos() * el_r.cos() * az_r.cos()).clamp(-1.0, 1.0);
    let target_dec_deg = sin_dec.asin().to_degrees();

    let sun_feasible = target_dec_deg.abs() <= 23.46 + tol + 1.5;
    let moon_feasible = target_dec_deg.abs() <= 29.0 + tol + 1.5;
    if !sun_feasible && !moon_feasible {
        return Vec::new();
    }

    let coarse_gate_deg = tol + 4.8; // 30-min coarse step moves <= 7.5° -> half-step <= 3.75° + margin
    let mut raw_sun: Vec<(i32, CelestialAlignmentMatch)> = Vec::new();
    let mut raw_moon: Vec<(i32, CelestialAlignmentMatch)> = Vec::new();

    for day_idx in 0..days_ahead {
        let Some(date) = base_date.checked_add_days(chrono::Days::new(day_idx as u64)) else {
            break;
        };
        let date_s = date.format("%Y-%m-%d").to_string();

        // --- 1. Solar alignment scan ---
        if sun_feasible {
            let mut best_coarse_min: Option<i32> = None;
            let mut best_coarse_err = f64::INFINITY;
            for step in 0..48 {
                let mins = step * 30;
                let dt = local_date_hour_to_utc(date, mins as f64 / 60.0, utc_offset_seconds);
                let sp = solar_position(lat_deg, lon_deg, dt);
                if sp.apparent_elevation_deg < -2.5 {
                    continue;
                }
                let err = spherical_angular_sep_deg(
                    sp.azimuth_deg,
                    sp.apparent_elevation_deg,
                    target_az,
                    target_el_deg,
                );
                if err <= coarse_gate_deg && err < best_coarse_err {
                    best_coarse_err = err;
                    best_coarse_min = Some(mins);
                }
            }

            if let Some(center_min) = best_coarse_min {
                // Allow midnight wrap (important for polar summer alignments around 23:45..00:15)
                let m_lo = center_min - 32;
                let m_hi = center_min + 32;
                let mut best: Option<(i32, SolarPosition, f64)> = None;
                for m in m_lo..=m_hi {
                    let dt = local_date_hour_to_utc(date, m as f64 / 60.0, utc_offset_seconds);
                    let sp = solar_position(lat_deg, lon_deg, dt);
                    if sp.apparent_elevation_deg < -1.2 {
                        continue;
                    }
                    let err = spherical_angular_sep_deg(
                        sp.azimuth_deg,
                        sp.apparent_elevation_deg,
                        target_az,
                        target_el_deg,
                    );
                    if err <= tol && best.as_ref().is_none_or(|b| err < b.2) {
                        best = Some((m, sp, err));
                    }
                }
                if let Some((best_m, sp, err)) = best {
                    let local_hour = (best_m as f32 / 60.0).rem_euclid(24.0);
                    let dt_prev = local_date_hour_to_utc(date, (best_m - 5) as f64 / 60.0, utc_offset_seconds);
                    let dt_next = local_date_hour_to_utc(date, (best_m + 5) as f64 / 60.0, utc_offset_seconds);
                    let el_slope = solar_position(lat_deg, lon_deg, dt_next).apparent_elevation_deg
                        - solar_position(lat_deg, lon_deg, dt_prev).apparent_elevation_deg;
                    let phase_label = if sp.apparent_elevation_deg <= 8.0 && el_slope.abs() >= 0.08 {
                        if el_slope > 0.0 {
                            "Sunrise".to_string()
                        } else {
                            "Sunset".to_string()
                        }
                    } else {
                        "Sun".to_string()
                    };
                    raw_sun.push((
                        day_idx,
                        CelestialAlignmentMatch {
                            body: CelestialBody::Sun,
                            date_str: date_s.clone(),
                            local_hour,
                            local_time_str: format_local_hour_hhmm(local_hour),
                            body_az_deg: (sp.azimuth_deg * 100.0).round() / 100.0,
                            body_el_deg: (sp.apparent_elevation_deg * 100.0).round() / 100.0,
                            angular_error_deg: (err * 100.0).round() / 100.0,
                            phase_label,
                            illuminated_pct: None,
                        },
                    ));
                }
            }
        }

        // --- 2. Bright Lunar alignment scan ---
        if moon_feasible {
            // Fast daily illumination pre-filter (lunar illumination shifts <= 0.07 over 12h)
            let noon_dt = local_date_hour_to_utc(date, 12.0, utc_offset_seconds);
            let noon_moon = lunar_position(lat_deg, lon_deg, noon_dt);
            if noon_moon.illuminated_fraction + 0.08 >= min_moon_illum {
                let mut best_coarse_min: Option<i32> = None;
                let mut best_coarse_err = f64::INFINITY;
                for step in 0..48 {
                    let mins = step * 30;
                    let dt = local_date_hour_to_utc(date, mins as f64 / 60.0, utc_offset_seconds);
                    let mp = lunar_position(lat_deg, lon_deg, dt);
                    if mp.apparent_elevation_deg < -2.5 || mp.illuminated_fraction < min_moon_illum - 0.03 {
                        continue;
                    }
                    let err = spherical_angular_sep_deg(
                        mp.azimuth_deg,
                        mp.apparent_elevation_deg,
                        target_az,
                        target_el_deg,
                    );
                    if err <= coarse_gate_deg && err < best_coarse_err {
                        best_coarse_err = err;
                        best_coarse_min = Some(mins);
                    }
                }

                if let Some(center_min) = best_coarse_min {
                    let m_lo = (center_min - 32).max(0);
                    let m_hi = (center_min + 32).min(24 * 60 - 1);
                    let mut best: Option<(i32, LunarPosition, f64)> = None;
                    for m in m_lo..=m_hi {
                        let dt = local_date_hour_to_utc(date, m as f64 / 60.0, utc_offset_seconds);
                        let mp = lunar_position(lat_deg, lon_deg, dt);
                        if mp.apparent_elevation_deg < -1.2 || mp.illuminated_fraction < min_moon_illum {
                            continue;
                        }
                        let err = spherical_angular_sep_deg(
                            mp.azimuth_deg,
                            mp.apparent_elevation_deg,
                            target_az,
                            target_el_deg,
                        );
                        if err <= tol && best.as_ref().is_none_or(|b| err < b.2) {
                            best = Some((m, mp, err));
                        }
                    }
                    if let Some((best_m, mp, err)) = best {
                        let local_hour = best_m as f32 / 60.0;
                        raw_moon.push((
                            day_idx,
                            CelestialAlignmentMatch {
                                body: CelestialBody::Moon,
                                date_str: date_s,
                                local_hour,
                                local_time_str: format_local_hour_hhmm(local_hour),
                                body_az_deg: (mp.azimuth_deg * 100.0).round() / 100.0,
                                body_el_deg: (mp.apparent_elevation_deg * 100.0).round() / 100.0,
                                angular_error_deg: (err * 100.0).round() / 100.0,
                                phase_label: mp.phase_name,
                                illuminated_pct: Some((mp.illuminated_fraction * 100.0).round() as f32),
                            },
                        ));
                    }
                }
            }
        }
    }

    // Deduplicate consecutive days within the same passage/lunation, keeping tightest angular error
    fn dedup_passages(
        raw: Vec<(i32, CelestialAlignmentMatch)>,
        max_gap_days: i32,
    ) -> Vec<(i32, CelestialAlignmentMatch)> {
        let mut out: Vec<(i32, CelestialAlignmentMatch)> = Vec::new();
        let mut cluster_last_day: Option<i32> = None;
        for (day, item) in raw {
            if let Some(last_day) = cluster_last_day {
                if day - last_day <= max_gap_days {
                    cluster_last_day = Some(day);
                    if let Some(prev) = out.last_mut() {
                        if item.angular_error_deg < prev.1.angular_error_deg {
                            *prev = (day, item);
                        }
                    }
                    continue;
                }
            }
            cluster_last_day = Some(day);
            out.push((day, item));
        }
        out
    }

    let mut combined = dedup_passages(raw_sun, 8);
    combined.extend(dedup_passages(raw_moon, 4));
    combined.sort_by(|a, b| {
        a.0.cmp(&b.0).then_with(|| {
            a.1.local_hour
                .partial_cmp(&b.1.local_hour)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    });
    combined.truncate(max_results);
    combined.into_iter().map(|(_, m)| m).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_yosemite_equinox_sunset() {
        // Yosemite Valley: 37.7456 N, -119.5383 W (~8h behind UTC) on March 20, 2026 near sunset (01:55 UTC = 18:55 PDT)
        let dt = Utc.with_ymd_and_hms(2026, 3, 21, 1, 55, 0).unwrap();
        let pos = solar_position(37.7456, -119.5383, dt);
        assert!(
            pos.azimuth_deg > 265.0 && pos.azimuth_deg < 275.0,
            "Expected sunset near due west (270°), got {}",
            pos.azimuth_deg
        );
        assert!(
            pos.apparent_elevation_deg.abs() < 4.0,
            "Expected low elevation near sunset, got {}",
            pos.apparent_elevation_deg
        );
    }

    #[test]
    fn test_lunar_and_galactic_core_ephemeris() {
        // Summer Milky Way season in Yosemite (July 15, 2026 at 06:00 UTC = 22:00 PST / 23:00 PDT)
        let dt = Utc.with_ymd_and_hms(2026, 7, 15, 6, 0, 0).unwrap();
        let gc = galactic_core_position(37.7456, -119.5383, dt);
        assert!(
            gc.is_above_horizon && gc.apparent_elevation_deg > 15.0,
            "Expected Galactic Core well above southern horizon in July night, got el={}°, az={}°",
            gc.apparent_elevation_deg,
            gc.azimuth_deg
        );
        assert!(
            gc.azimuth_deg > 150.0 && gc.azimuth_deg < 210.0,
            "Expected Galactic Core in the south (150°..210°), got {}°",
            gc.azimuth_deg
        );

        let moon = lunar_position(37.7456, -119.5383, dt);
        assert!(
            (0.0..=1.0).contains(&moon.illuminated_fraction),
            "Invalid lunar illumination fraction: {}",
            moon.illuminated_fraction
        );
        assert!(
            (350_000.0..=410_000.0).contains(&moon.distance_km),
            "Unexpected lunar distance: {} km",
            moon.distance_km
        );
    }

    #[test]
    fn test_day_sky_arcs_cover_sunrise_noon_sunset_and_moon() {
        // San Francisco, summer solstice — Sun peaks high around local noon (~13:00 PDT)
        let (sun_arc, moon_arc) = compute_day_sky_arcs(37.8266, -122.4995, "2026-06-21", -7 * 3600);
        assert_eq!(sun_arc.len(), 49);
        assert_eq!(moon_arc.len(), 49);
        assert!((sun_arc[0].local_hour - 0.0).abs() < 1e-4);
        assert!((sun_arc[48].local_hour - 24.0).abs() < 1e-4);

        let peak_sun = sun_arc
            .iter()
            .max_by(|a, b| a.elevation_deg.partial_cmp(&b.elevation_deg).unwrap())
            .unwrap();
        assert!(
            peak_sun.elevation_deg > 70.0 && (11.5..=14.5).contains(&peak_sun.local_hour),
            "Expected summer solar noon peak >70° around 13:00 PDT, got {:.1}° at {:.1}h",
            peak_sun.elevation_deg,
            peak_sun.local_hour
        );
        assert!(sun_arc[0].elevation_deg < -10.0, "Expected midnight sun below horizon");
        assert!(
            moon_arc
                .iter()
                .all(|p| (0.0..=1.0).contains(&p.illuminated_fraction)),
            "Moon illuminated fraction out of bounds"
        );
    }

    #[test]
    fn test_find_composition_alignments_finds_golden_gate_sun_and_moon() {
        // Hawk Hill aiming ESE across the Golden Gate Bridge toward SF skyline (~117° az, +2.0° el)
        let t0 = std::time::Instant::now();
        let matches = find_composition_alignments(
            37.8266,
            -122.4995,
            "2026-01-01",
            -8 * 3600,
            117.0,
            2.0,
            1.25,
            365,
            0.65,
            12,
        );
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let sun_matches: Vec<_> = matches
            .iter()
            .filter(|m| m.body == CelestialBody::Sun)
            .collect();
        let moon_matches: Vec<_> = matches
            .iter()
            .filter(|m| m.body == CelestialBody::Moon)
            .collect();

        assert!(
            !sun_matches.is_empty(),
            "Expected at least one winter sunrise alignment across Golden Gate Bridge at az=117°, el=2°"
        );
        assert!(
            !moon_matches.is_empty(),
            "Expected at least one bright Moonrise alignment across Golden Gate Bridge at az=117°, el=2°"
        );
        assert!(
            sun_matches.iter().all(|m| m.angular_error_deg < 0.8),
            "Expected tight Sun alignment (<0.8°), got {:?}",
            sun_matches
        );
        assert!(
            moon_matches
                .iter()
                .all(|m| m.illuminated_pct.unwrap_or(0.0) >= 65.0),
            "Expected bright Moon matches >= 65%, got {:?}",
            moon_matches
        );
        // Chronological order check
        for pair in matches.windows(2) {
            assert!(
                pair[0].date_str <= pair[1].date_str,
                "Matches should be sorted chronologically: {:?} vs {:?}",
                pair[0].date_str,
                pair[1].date_str
            );
        }
        assert!(
            elapsed_ms < 250.0,
            "Alignment search should be fast, took {:.1} ms",
            elapsed_ms
        );
    }

    #[test]
    fn test_galactic_frame_world_axes_matches_galactic_core_position() {
        // Summer solstice dark night in Yosemite (June 15, 2026 07:00 UTC = 00:00 PDT): Core high in South!
        let dt = Utc.with_ymd_and_hms(2026, 6, 15, 7, 0, 0).unwrap();
        let (gc, ge, gn) = galactic_frame_world_axes(37.7459, -119.5332, dt);
        let pos = galactic_core_position(37.7459, -119.5332, dt);

        // Verify orthonormal basis
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        assert!((dot(gc, gc) - 1.0).abs() < 1e-4);
        assert!((dot(ge, ge) - 1.0).abs() < 1e-4);
        assert!((dot(gn, gn) - 1.0).abs() < 1e-4);
        assert!(dot(gc, ge).abs() < 1e-4);
        assert!(dot(gc, gn).abs() < 1e-4);
        assert!(dot(ge, gn).abs() < 1e-4);

        // Verify gc world vector matches galactic_core_position (az, geometric elev) within 0.1 deg!
        let el_deg = gc[1].clamp(-1.0, 1.0).asin().to_degrees() as f64;
        let az_deg = (gc[0].atan2(-gc[2]).to_degrees().rem_euclid(360.0)) as f64;
        assert!(
            (el_deg - pos.geometric_elevation_deg).abs() < 0.15,
            "Galactic center elev mismatch: {:.2} vs {:.2}",
            el_deg,
            pos.geometric_elevation_deg
        );
        let daz = ((az_deg - pos.azimuth_deg + 540.0).rem_euclid(360.0) - 180.0).abs();
        assert!(
            daz < 0.15,
            "Galactic center azimuth mismatch: {:.2} vs {:.2}",
            az_deg,
            pos.azimuth_deg
        );

        // Best Milky Way hour in mid-June Yosemite should find high southern core!
        let (hr, az, el) = best_milky_way_hour_for_date(37.7459, -119.5332, "2026-06-15", -7 * 3600);
        assert!(el > 18.0, "Expected high June Galactic Core (>18°), got {:.1}° at {:.2}h", el, hr);
        assert!(
            (130.0..=230.0).contains(&az),
            "Expected Southern sky Galactic Core azimuth, got {:.1}°",
            az
        );
    }
}
