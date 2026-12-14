//! Orbit + Ground Photographer Viewfinder camera (`16..200 mm` full-frame lens FOV).

use glam::{Mat4, Vec3};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CameraMode {
    Orbit,
    Map2D,
    Viewfinder,
}

/// Physical camera sensor format with exact dimensions, 35mm crop factor, and Circle of Confusion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SensorFormat {
    #[default]
    FullFrame,
    MediumFormat,
    ApsC,
    ApsCCanon,
    MicroFourThirds,
}

impl SensorFormat {
    pub const ALL: [Self; 5] = [
        Self::FullFrame,
        Self::MediumFormat,
        Self::ApsC,
        Self::ApsCCanon,
        Self::MicroFourThirds,
    ];

    pub fn next(self) -> Self {
        match self {
            Self::FullFrame => Self::MediumFormat,
            Self::MediumFormat => Self::ApsC,
            Self::ApsC => Self::ApsCCanon,
            Self::ApsCCanon => Self::MicroFourThirds,
            Self::MicroFourThirds => Self::FullFrame,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::FullFrame => "Full Frame (36×24mm)",
            Self::MediumFormat => "Medium Format (44×33mm)",
            Self::ApsC => "APS-C 1.5× (Sony/Nikon/Fuji)",
            Self::ApsCCanon => "APS-C 1.6× (Canon)",
            Self::MicroFourThirds => "Micro 4/3 (2.0×)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::FullFrame => "FF",
            Self::MediumFormat => "MF44",
            Self::ApsC => "APS-C",
            Self::ApsCCanon => "APS-1.6",
            Self::MicroFourThirds => "M4/3",
        }
    }

    /// Physical sensor `(width_mm, height_mm)`.
    pub fn sensor_wh_mm(self) -> (f32, f32) {
        match self {
            Self::FullFrame => (36.0, 24.0),
            Self::MediumFormat => (43.8, 32.9),
            Self::ApsC => (23.5, 15.6),
            Self::ApsCCanon => (22.3, 14.9),
            Self::MicroFourThirds => (17.3, 13.0),
        }
    }

    /// Diagonal 35mm full-frame equivalent crop factor.
    pub fn crop_factor(self) -> f32 {
        match self {
            Self::FullFrame => 1.0,
            Self::MediumFormat => 0.79,
            Self::ApsC => 1.52,
            Self::ApsCCanon => 1.61,
            Self::MicroFourThirds => 2.0,
        }
    }

    /// Standard print/display Circle of Confusion in millimeters (`diag / 1440`).
    pub fn coc_mm(self) -> f32 {
        match self {
            Self::FullFrame => 0.030,
            Self::MediumFormat => 0.036,
            Self::ApsC => 0.020,
            Self::ApsCCanon => 0.019,
            Self::MicroFourThirds => 0.015,
        }
    }

    /// Full-frame 35mm equivalent focal length for a given physical lens focal length.
    pub fn eq_focal_mm(self, physical_focal_mm: f32) -> f32 {
        physical_focal_mm * self.crop_factor()
    }
}

/// Viewfinder & PiP aspect-ratio framing mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AspectCrop {
    #[default]
    Native3x2,
    Portrait4x5,
    Cinema16x9,
    XPan65x24,
    Square1x1,
}

impl AspectCrop {
    pub fn next(self) -> Self {
        match self {
            Self::Native3x2 => Self::Portrait4x5,
            Self::Portrait4x5 => Self::Cinema16x9,
            Self::Cinema16x9 => Self::XPan65x24,
            Self::XPan65x24 => Self::Square1x1,
            Self::Square1x1 => Self::Native3x2,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Native3x2 => "3:2",
            Self::Portrait4x5 => "4:5",
            Self::Cinema16x9 => "16:9",
            Self::XPan65x24 => "65:24",
            Self::Square1x1 => "1:1",
        }
    }

    pub fn ratio(self) -> f32 {
        match self {
            Self::Native3x2 => 1.5,
            Self::Portrait4x5 => 0.8,
            Self::Cinema16x9 => 16.0 / 9.0,
            Self::XPan65x24 => 65.0 / 24.0,
            Self::Square1x1 => 1.0,
        }
    }
}

/// Composition guide grid drawn inside Viewfinder & PiP.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CompositionGuide {
    #[default]
    RuleOfThirds,
    GoldenRatio,
    GoldenSpiral,
    CrosshairLevel,
    Off,
}

impl CompositionGuide {
    pub fn next(self) -> Self {
        match self {
            Self::RuleOfThirds => Self::GoldenRatio,
            Self::GoldenRatio => Self::GoldenSpiral,
            Self::GoldenSpiral => Self::CrosshairLevel,
            Self::CrosshairLevel => Self::Off,
            Self::Off => Self::RuleOfThirds,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::RuleOfThirds => "Thirds",
            Self::GoldenRatio => "Phi",
            Self::GoldenSpiral => "Spiral",
            Self::CrosshairLevel => "Level",
            Self::Off => "No Grid",
        }
    }
}

/// Exact thin-lens Depth-of-Field, Hyperfocal, and Focus-Stacking summary.
#[derive(Debug, Clone, Copy)]
pub struct DepthOfFieldReport {
    pub sensor: SensorFormat,
    pub focal_mm: f32,
    pub eq_focal_mm: f32,
    pub aperture_f: f32,
    pub focus_dist_m: f32,
    pub hyperfocal_m: f32,
    pub near_sharp_m: f32,
    pub far_sharp_m: f32,
    pub is_infinity_sharp: bool,
    pub focus_stack_shots: u8,
}

/// Computes thin-lens hyperfocal distance, near/far sharp plane distances, and estimated
/// focus-stacking shot count from `foreground_m` to infinity (`f = focal_mm`, `N = aperture_f`).
pub fn compute_depth_of_field(
    sensor: SensorFormat,
    focal_mm: f32,
    aperture_f: f32,
    focus_dist_m: f32,
    foreground_m: f32,
) -> DepthOfFieldReport {
    let f = focal_mm.clamp(10.0, 600.0);
    let n = aperture_f.clamp(1.2, 32.0);
    let c = sensor.coc_mm().max(0.005);
    // Hyperfocal distance in meters: H = f^2 / (N * c) + f (all in mm -> / 1000)
    let h_m = ((f * f) / (n * c) + f) / 1000.0;
    let s = focus_dist_m.max(0.35);
    let f_m = f / 1000.0;
    let near_m = (h_m * s) / (h_m + (s - f_m)).max(1e-4);
    let is_inf = s >= h_m * 0.995;
    let far_m = if is_inf {
        f32::INFINITY
    } else {
        (h_m * s) / (h_m - (s - f_m)).max(1e-4)
    };

    // Estimate how many focus-bracketed shots are required to keep [fg .. ∞] tack-sharp
    let fg = foreground_m.max(0.5);
    let stack_shots = if fg >= h_m * 0.50 {
        1
    } else {
        // Stepping from near=fg forward: each step focuses at s_i = near_i * H / (H - near_i)
        // whose far sharp limit is far_i = H * near_i / (H - 2 * near_i).
        let mut cur_near = fg;
        let mut shots: u8 = 1;
        while shots < 12 && cur_near < h_m * 0.50 {
            let denom = (h_m - 2.0 * cur_near).max(0.05);
            let next_far = (h_m * cur_near) / denom;
            if !next_far.is_finite() || next_far >= h_m * 1.05 {
                shots += 1;
                break;
            }
            // Overlap adjacent DoF slices by 15% for clean focus-stack blending
            cur_near = (next_far * 0.85).max(cur_near * 1.25);
            shots += 1;
        }
        shots.clamp(1, 12)
    };

    DepthOfFieldReport {
        sensor,
        focal_mm: f,
        eq_focal_mm: sensor.eq_focal_mm(f),
        aperture_f: n,
        focus_dist_m: s,
        hyperfocal_m: h_m,
        near_sharp_m: near_m,
        far_sharp_m: far_m,
        is_infinity_sharp: is_inf,
        focus_stack_shots: stack_shots,
    }
}

#[derive(Debug, Clone)]
pub struct SceneCamera {
    pub mode: CameraMode,
    /// Focus point in scene ENU-mapped coordinates: `X = East (m)`, `Y = Up (m ASL)`, `Z = -North (m)`
    pub target: Vec3,
    /// Azimuth around target in degrees (`0 = looking from South toward North`, `90 = looking from East`)
    pub yaw_deg: f32,
    /// Pitch above horizontal in degrees (`5..82` in orbit mode)
    pub pitch_deg: f32,
    /// Distance from target in meters (orbit / 2D map mode)
    pub distance_m: f32,
    /// Saved 3D orbit orientation when switching into Map2D
    saved_orbit_yaw_deg: f32,
    saved_orbit_pitch_deg: f32,
    /// Physical lens focal length in mm (Viewfinder mode: 14..400mm; combined with `sensor_format`)
    pub focal_length_mm: f32,
    /// Active camera sensor format (defaults to Full Frame 36×24mm)
    pub sensor_format: SensorFormat,
    /// Ground eye position in scene coordinates when in Viewfinder mode
    pub eye_pos: Vec3,
    /// Viewfinder look azimuth clockwise from North (degrees) and pitch (degrees)
    pub look_az_deg: f32,
    pub look_pitch_deg: f32,
}

impl Default for SceneCamera {
    fn default() -> Self {
        Self {
            mode: CameraMode::Orbit,
            target: Vec3::new(0.0, 2100.0, 0.0),
            yaw_deg: 215.0,
            pitch_deg: 22.0,
            distance_m: 6200.0,
            saved_orbit_yaw_deg: 215.0,
            saved_orbit_pitch_deg: 22.0,
            focal_length_mm: 35.0,
            sensor_format: SensorFormat::FullFrame,
            eye_pos: Vec3::new(-3200.0, 2250.0, 2600.0),
            look_az_deg: 50.0,
            look_pitch_deg: 4.0,
        }
    }
}

impl SceneCamera {
    pub fn set_mode(&mut self, next: CameraMode) {
        if self.mode == next {
            return;
        }
        if self.mode == CameraMode::Orbit && next == CameraMode::Map2D {
            self.saved_orbit_yaw_deg = self.yaw_deg;
            self.saved_orbit_pitch_deg = self.pitch_deg;
            self.yaw_deg = 0.0;
            self.pitch_deg = 84.5;
            self.distance_m = self.distance_m.clamp(2_200.0, 26_000.0);
        } else if self.mode == CameraMode::Map2D && next == CameraMode::Orbit {
            self.yaw_deg = self.saved_orbit_yaw_deg;
            self.pitch_deg = self.saved_orbit_pitch_deg.clamp(8.0, 72.0);
        } else if next == CameraMode::Map2D {
            self.yaw_deg = 0.0;
            self.pitch_deg = 84.5;
            self.distance_m = self.distance_m.clamp(3_500.0, 26_000.0);
        }
        self.mode = next;
    }

    /// Snaps camera heading to True North-up (`yaw = 0°` in Orbit/Map2D, `look_az = 0°` in Viewfinder).
    pub fn reset_north_up(&mut self) {
        match self.mode {
            CameraMode::Orbit | CameraMode::Map2D => {
                self.yaw_deg = 0.0;
            }
            CameraMode::Viewfinder => {
                self.look_az_deg = 0.0;
            }
        }
    }

    /// Compass heading in degrees clockwise from True North (where the top of the screen points).
    pub fn compass_heading_deg(&self) -> f32 {
        match self.mode {
            CameraMode::Orbit | CameraMode::Map2D => (-self.yaw_deg).rem_euclid(360.0),
            CameraMode::Viewfinder => self.look_az_deg.rem_euclid(360.0),
        }
    }

    pub fn eye_position(&self) -> Vec3 {
        match self.mode {
            CameraMode::Orbit | CameraMode::Map2D => {
                let yaw = self.yaw_deg.to_radians();
                let pitch = if self.mode == CameraMode::Map2D {
                    84.5_f32.to_radians()
                } else {
                    self.pitch_deg.clamp(-32.0, 84.0).to_radians()
                };
                let horiz = self.distance_m * pitch.cos();
                let offset = Vec3::new(
                    horiz * yaw.sin(),
                    self.distance_m * pitch.sin(),
                    horiz * yaw.cos(),
                );
                self.target + offset
            }
            CameraMode::Viewfinder => self.eye_pos,
        }
    }

    pub fn forward_dir(&self) -> Vec3 {
        match self.mode {
            CameraMode::Orbit | CameraMode::Map2D => (self.target - self.eye_position()).normalize_or_zero(),
            CameraMode::Viewfinder => {
                let az = self.look_az_deg.to_radians();
                let pitch = self.look_pitch_deg.clamp(-75.0, 85.0).to_radians();
                // Scene axes: +X = East, +Y = Up, -Z = North
                Vec3::new(
                    pitch.cos() * az.sin(),
                    pitch.sin(),
                    -pitch.cos() * az.cos(),
                )
                .normalize()
            }
        }
    }

    /// Vertical field of view in radians. In Viewfinder mode uses exact physical sensor height.
    pub fn vertical_fov_rad(&self) -> f32 {
        match self.mode {
            CameraMode::Orbit => 46.0_f32.to_radians(),
            CameraMode::Map2D => 42.0_f32.to_radians(),
            CameraMode::Viewfinder => {
                let fl = self.focal_length_mm.clamp(14.0, 400.0);
                let (_, sensor_h) = self.sensor_format.sensor_wh_mm();
                2.0 * ((sensor_h * 0.5) / fl).atan()
            }
        }
    }

    /// Horizontal field of view in degrees for the active `sensor_format` & `focal_length_mm`.
    pub fn horizontal_fov_deg(&self) -> f32 {
        let fl = self.focal_length_mm.clamp(14.0, 400.0);
        let (sensor_w, _) = self.sensor_format.sensor_wh_mm();
        (2.0 * ((sensor_w * 0.5) / fl).atan()).to_degrees()
    }

    pub fn view_matrix(&self) -> Mat4 {
        let eye = self.eye_position();
        let center = match self.mode {
            CameraMode::Orbit | CameraMode::Map2D => self.target,
            CameraMode::Viewfinder => eye + self.forward_dir() * 1000.0,
        };
        let f = (center - eye).normalize();
        let world_up = if f.y.abs() > 0.996 { Vec3::NEG_Z } else { Vec3::Y };
        let s = f.cross(world_up).normalize();
        let u = s.cross(f);
        Mat4::from_cols_array(&[
            s.x, u.x, -f.x, 0.0,
            s.y, u.y, -f.y, 0.0,
            s.z, u.z, -f.z, 0.0,
            -s.dot(eye), -u.dot(eye), f.dot(eye), 1.0,
        ])
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        let fov = self.vertical_fov_rad();
        let f = 1.0 / (0.5 * fov).tan();
        let near = 8.0_f32;
        let far = 180_000.0_f32;
        let nf = 1.0 / (near - far);
        // Right-handed perspective mapping depth to wgpu [0, 1] NDC Z
        Mat4::from_cols_array(&[
            f / aspect.max(0.1), 0.0, 0.0, 0.0,
            0.0, f, 0.0, 0.0,
            0.0, 0.0, far * nf, -1.0,
            0.0, 0.0, near * far * nf, 0.0,
        ])
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj_matrix(aspect) * self.view_matrix()
    }

    pub fn orbit_drag(&mut self, dx: f32, dy: f32) {
        match self.mode {
            CameraMode::Orbit => {
                self.yaw_deg = (self.yaw_deg - dx * 0.32).rem_euclid(360.0);
                self.pitch_deg = (self.pitch_deg + dy * 0.25).clamp(-32.0, 84.0);
            }
            CameraMode::Map2D => {
                // Allow horizontal compass rotation in 2D map mode while staying top-down
                self.yaw_deg = (self.yaw_deg - dx * 0.30).rem_euclid(360.0);
            }
            CameraMode::Viewfinder => {
                self.look_az_deg = (self.look_az_deg + dx * 0.22).rem_euclid(360.0);
                self.look_pitch_deg = (self.look_pitch_deg - dy * 0.22).clamp(-75.0, 85.0);
            }
        }
    }

    pub fn pan_drag(&mut self, dx: f32, dy: f32) {
        if matches!(self.mode, CameraMode::Orbit | CameraMode::Map2D) {
            let yaw = self.yaw_deg.to_radians();
            let right = Vec3::new(yaw.cos(), 0.0, -yaw.sin());
            let forward_horiz = Vec3::new(-yaw.sin(), 0.0, -yaw.cos());
            let scale = self.distance_m * 0.0014;
            self.target += right * (-dx * scale) + forward_horiz * (dy * scale);
            self.target.x = self.target.x.clamp(-45_000.0, 45_000.0);
            self.target.z = self.target.z.clamp(-45_000.0, 45_000.0);
        }
    }

    /// Atomically rebases camera world-space coordinates when the floating-origin terrain stream
    /// recenters by `(delta_east_m, delta_north_m)` so there is zero visual jump during panning!
    pub fn shift_origin(&mut self, delta_east_m: f32, delta_north_m: f32) {
        self.target.x -= delta_east_m;
        self.target.z += delta_north_m;
        self.eye_pos.x -= delta_east_m;
        self.eye_pos.z += delta_north_m;
    }

    /// Intersects a world-space ray with horizontal plane `y = plane_y` (returns `None` near/above horizon).
    pub fn intersect_horizontal_plane(orig: Vec3, dir: Vec3, plane_y: f32) -> Option<Vec3> {
        if dir.y >= -0.045 {
            return None;
        }
        let t = (plane_y - orig.y) / dir.y;
        if !(10.0..=140_000.0).contains(&t) {
            return None;
        }
        Some(orig + dir * t)
    }

    /// True 1-to-1 ground-locked grab-and-hold pan: slides `self.target` horizontally so the
    /// grabbed 3D terrain `anchor` stays locked directly beneath the current cursor screen ray.
    /// Returns `true` if ground-locked pan succeeded (caller can fall back to `pan_drag` if `false`).
    pub fn grab_pan_to_ray(&mut self, anchor: Vec3, uv_x: f32, uv_y: f32, aspect: f32) -> bool {
        if !matches!(self.mode, CameraMode::Orbit | CameraMode::Map2D) {
            return false;
        }
        let (orig, dir) = self.screen_ray(uv_x, uv_y, aspect);
        if let Some(cur) = Self::intersect_horizontal_plane(orig, dir, anchor.y) {
            let dx = anchor.x - cur.x;
            let dz = anchor.z - cur.z;
            if (dx * dx + dz * dz).sqrt() < 12_000.0 {
                self.target.x = (self.target.x + dx).clamp(-45_000.0, 45_000.0);
                self.target.z = (self.target.z + dz).clamp(-45_000.0, 45_000.0);
                return true;
            }
        }
        false
    }

    pub fn zoom(&mut self, delta: f32) {
        match self.mode {
            CameraMode::Orbit | CameraMode::Map2D => {
                let factor = (1.0 - delta * 0.0015).clamp(0.75, 1.35);
                self.distance_m = (self.distance_m * factor).clamp(450.0, 82_000.0);
            }
            CameraMode::Viewfinder => {
                let factor = (1.0 + delta * 0.0012).clamp(0.85, 1.18);
                self.focal_length_mm = (self.focal_length_mm * factor).clamp(14.0, 200.0);
            }
        }
    }

    /// Cursor-anchored zoom: zooms toward/away from the exact point under mouse `(uv_x, uv_y)`
    /// (`uv in [0, 1]^2`), keeping that 3D terrain point (Orbit / Map2D) or sky/terrain sightline
    /// direction (Viewfinder) pinned beneath the user's cursor!
    pub fn zoom_at_cursor(
        &mut self,
        delta: f32,
        uv_x: f32,
        uv_y: f32,
        aspect: f32,
        ground_anchor: Option<Vec3>,
    ) {
        match self.mode {
            CameraMode::Orbit | CameraMode::Map2D => {
                let anchor = ground_anchor.or_else(|| {
                    let (orig, dir) = self.screen_ray(uv_x, uv_y, aspect);
                    Self::intersect_horizontal_plane(orig, dir, self.target.y)
                });
                self.zoom(delta);
                if let Some(a) = anchor {
                    let _ = self.grab_pan_to_ray(a, uv_x, uv_y, aspect);
                }
            }
            CameraMode::Viewfinder => {
                let (_, dir_before) = self.screen_ray(uv_x, uv_y, aspect);
                let az_before = dir_before.x.atan2(-dir_before.z).to_degrees();
                let pitch_before = dir_before
                    .y
                    .atan2(dir_before.x.hypot(dir_before.z).max(1e-5))
                    .to_degrees();
                self.zoom(delta);
                let (_, dir_after) = self.screen_ray(uv_x, uv_y, aspect);
                let az_after = dir_after.x.atan2(-dir_after.z).to_degrees();
                let pitch_after = dir_after
                    .y
                    .atan2(dir_after.x.hypot(dir_after.z).max(1e-5))
                    .to_degrees();
                let mut d_az = az_before - az_after;
                if d_az > 180.0 {
                    d_az -= 360.0;
                } else if d_az < -180.0 {
                    d_az += 360.0;
                }
                let d_pitch = pitch_before - pitch_after;
                self.look_az_deg = (self.look_az_deg + d_az).rem_euclid(360.0);
                self.look_pitch_deg = (self.look_pitch_deg + d_pitch).clamp(-75.0, 85.0);
            }
        }
    }

    /// Computes world-space `(origin, unit_dir)` ray from normalized viewport coordinates `uv in [0, 1]^2`
    /// (`uv.x = 0` left, `uv.y = 0` top).
    pub fn screen_ray(&self, uv_x: f32, uv_y: f32, aspect: f32) -> (Vec3, Vec3) {
        let ndc_x = uv_x * 2.0 - 1.0;
        let ndc_y = 1.0 - uv_y * 2.0;
        let inv_vp = self.view_proj(aspect).inverse();
        let near_clip = inv_vp * glam::Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_clip = inv_vp * glam::Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let p_near = near_clip.truncate() / near_clip.w.max(1e-6);
        let p_far = far_clip.truncate() / far_clip.w.max(1e-6);
        (p_near, (p_far - p_near).normalize())
    }

    /// Constructs an exact ground-level `CameraMode::Viewfinder` pose standing at `eye`
    /// aimed directly at `target` using full-frame 35mm `focal_length_mm` (`14..=400 mm`).
    pub fn viewfinder_from_points(eye: Vec3, target: Vec3, focal_length_mm: f32) -> Self {
        let delta = target - eye;
        let dir = delta.normalize_or_zero();
        let (look_az_deg, look_pitch_deg) = if dir.length_squared() > 1e-6 {
            let horiz = (dir.x * dir.x + dir.z * dir.z).sqrt();
            let pitch = dir.y.atan2(horiz).to_degrees().clamp(-75.0, 75.0);
            let az = dir.x.atan2(-dir.z).to_degrees().rem_euclid(360.0);
            (az, pitch)
        } else {
            (0.0, 0.0)
        };
        Self {
            mode: CameraMode::Viewfinder,
            target,
            eye_pos: eye,
            look_az_deg,
            look_pitch_deg,
            focal_length_mm: focal_length_mm.clamp(14.0, 400.0),
            ..Default::default()
        }
    }

    /// Projects a world-space 3D position into normalized viewport coordinates `(u, v, ndc_z)`
    /// where `(0, 0)` is top-left and `(1, 1)` is bottom-right. Returns `None` if behind the camera.
    pub fn project_world_to_uv(&self, world_pos: Vec3, aspect: f32) -> Option<(f32, f32, f32)> {
        let clip =
            self.view_proj(aspect) * glam::Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
        if clip.w <= 1e-4 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        let u = ndc.x * 0.5 + 0.5;
        let v = 0.5 - ndc.y * 0.5;
        Some((u, v, ndc.z))
    }

    /// Prevents the camera eye from dipping underneath terrain elevation at its horizontal location.
    pub fn clamp_above_terrain(&mut self, ground_elev_at_eye_m: f32) {
        match self.mode {
            CameraMode::Orbit => {
                let eye = self.eye_position();
                let min_y = ground_elev_at_eye_m + 35.0;
                if eye.y < min_y {
                    let needed_sin = ((min_y - self.target.y) / self.distance_m.max(100.0)).clamp(0.06, 0.98);
                    self.pitch_deg = self.pitch_deg.max(needed_sin.asin().to_degrees());
                }
            }
            CameraMode::Map2D => {
                let eye = self.eye_position();
                let min_y = ground_elev_at_eye_m + 180.0;
                if eye.y < min_y {
                    self.distance_m = self.distance_m.max((min_y - self.target.y) + 250.0);
                }
            }
            CameraMode::Viewfinder => {
                self.eye_pos.y = self.eye_pos.y.max(ground_elev_at_eye_m + 1.8);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_map2d_mode_toggle_preserves_orbit_orientation() {
        let mut cam = SceneCamera::default();
        cam.yaw_deg = 142.0;
        cam.pitch_deg = 27.0;
        cam.set_mode(CameraMode::Map2D);
        assert_eq!(cam.mode, CameraMode::Map2D);
        assert!((cam.yaw_deg - 0.0).abs() < 1e-3);
        assert!(cam.pitch_deg > 80.0);
        cam.set_mode(CameraMode::Orbit);
        assert!((cam.yaw_deg - 142.0).abs() < 1e-3);
        assert!((cam.pitch_deg - 27.0).abs() < 1e-3);
    }

    #[test]
    fn test_floating_origin_shift_preserves_eye_relative_offset() {
        let mut cam = SceneCamera::default();
        cam.target = Vec3::new(4500.0, 2100.0, -3200.0);
        let rel_before = cam.eye_position() - cam.target;
        cam.shift_origin(4500.0, 3200.0);
        assert!(cam.target.x.abs() < 1e-3);
        assert!(cam.target.z.abs() < 1e-3);
        let rel_after = cam.eye_position() - cam.target;
        assert!((rel_before - rel_after).length() < 1e-3);
    }

    #[test]
    fn test_viewfinder_from_points_and_project_world_to_uv() {
        let eye = Vec3::new(-1800.0, 280.0, -650.0);
        let target = Vec3::new(620.0, 120.0, 950.0);
        let cam = SceneCamera::viewfinder_from_points(eye, target, 50.0);
        assert_eq!(cam.mode, CameraMode::Viewfinder);
        assert!((cam.focal_length_mm - 50.0).abs() < 1e-4);

        // Aimed target must project dead-center (0.5, 0.5)
        let (u, v, z) = cam
            .project_world_to_uv(target, 1.5)
            .expect("target should project in front of camera");
        assert!(
            (u - 0.5).abs() < 1e-3 && (v - 0.5).abs() < 1e-3,
            "Expected target at screen center (0.5, 0.5), got ({:.4}, {:.4})",
            u,
            v
        );
        assert!((0.0..=1.0).contains(&z));

        // Point directly behind camera must return None
        let behind = eye - (target - eye);
        assert!(
            cam.project_world_to_uv(behind, 1.5).is_none(),
            "Point behind camera must not project"
        );
    }

    #[test]
    fn test_zoom_at_cursor_keeps_world_point_pinned_under_mouse() {
        // 1. Orbit mode: pick an off-center point on y = target.y, zoom in, verify it stays pinned under cursor!
        let mut cam = SceneCamera::default();
        cam.target = Vec3::new(0.0, 1200.0, 0.0);
        cam.distance_m = 9000.0;
        let uv_x = 0.72_f32;
        let uv_y = 0.34_f32;
        let aspect = 16.0 / 9.0;
        let (orig, dir) = cam.screen_ray(uv_x, uv_y, aspect);
        let anchor = SceneCamera::intersect_horizontal_plane(orig, dir, cam.target.y)
            .expect("off-center orbit ray hits horizontal plane");

        cam.zoom_at_cursor(180.0, uv_x, uv_y, aspect, Some(anchor));
        assert!(cam.distance_m < 9000.0, "Zooming in should decrease orbit distance");
        let (u_after, v_after, _) = cam
            .project_world_to_uv(anchor, aspect)
            .expect("anchor still projects in front");
        assert!(
            (u_after - uv_x).abs() < 1e-3 && (v_after - uv_y).abs() < 1e-3,
            "Anchor must stay pinned at ({uv_x}, {uv_y}), got ({u_after:.4}, {v_after:.4})"
        );

        // 2. Viewfinder mode: off-center sky/peak direction stays pinned when focal length zooms!
        let mut vf = SceneCamera::viewfinder_from_points(
            Vec3::new(0.0, 1500.0, 1000.0),
            Vec3::new(0.0, 2000.0, -2000.0),
            24.0,
        );
        let (_, dir_before) = vf.screen_ray(uv_x, uv_y, aspect);
        let far_pt = vf.eye_pos + dir_before * 5000.0;
        vf.zoom_at_cursor(200.0, uv_x, uv_y, aspect, None);
        assert!(vf.focal_length_mm > 24.0);
        let (vu, vv, _) = vf
            .project_world_to_uv(far_pt, aspect)
            .expect("far point stays in frame");
        assert!(
            (vu - uv_x).abs() < 2e-2 && (vv - uv_y).abs() < 2e-2,
            "Viewfinder cursor point should remain near ({uv_x}, {uv_y}), got ({vu:.4}, {vv:.4})"
        );
    }

    #[test]
    fn test_sensor_formats_and_depth_of_field_hyperfocal_math() {
        // 35mm f/8 on Full Frame (CoC = 0.030mm): H = 35^2 / (8 * 0.030) / 1000 + 0.035 ≈ 5.14 m
        let ff = compute_depth_of_field(SensorFormat::FullFrame, 35.0, 8.0, 5.15, 3.0);
        assert!((ff.hyperfocal_m - 5.14).abs() < 0.08, "FF 35mm f/8 H={}", ff.hyperfocal_m);
        assert!(ff.is_infinity_sharp);
        assert!(ff.far_sharp_m.is_infinite());
        assert!(ff.near_sharp_m > 2.4 && ff.near_sharp_m < 2.7);
        assert_eq!(ff.focus_stack_shots, 1);

        // Close foreground (0.8m) at 50mm f/5.6 needs focus stacking (> 1 shot)
        let close = compute_depth_of_field(SensorFormat::FullFrame, 50.0, 5.6, 15.0, 0.8);
        assert!(close.focus_stack_shots >= 2, "Expected focus stack >= 2, got {}", close.focus_stack_shots);

        // APS-C 1.5x gives narrower FOV than Full Frame at the same 35mm physical lens
        let mut cam_ff = SceneCamera::default();
        cam_ff.set_mode(CameraMode::Viewfinder);
        cam_ff.focal_length_mm = 35.0;
        let mut cam_apsc = cam_ff.clone();
        cam_apsc.sensor_format = SensorFormat::ApsC;
        assert!(cam_apsc.vertical_fov_rad() < cam_ff.vertical_fov_rad());
        assert!(cam_apsc.horizontal_fov_deg() < cam_ff.horizontal_fov_deg());
    }
}
