//! Sleek, Compact Icon-Driven Floating Glass HUD for PhotoPlanner Desktop (`egui`).
//!
//! Features:
//! - Compact scannable bottom dock: Decisive NWS-style Verdict + Confidence + Conditions Pill +
//!   Inclement Weather Badges (Rain/Snow/Wind/Storm/NWS) + 24h Hourly Icon Strip + Drawer Pills
//!   (`Brief`, `Ray 380km`, `Sky Fire`, `Trails`, `Lens`).
//! - Expandable `P10 / P50 / P90` Forecast Spread & Multi-Model section tucked cleanly inside `Brief`.
//! - Click-to-Inspect Terrain Pin floating card with one-click "Stand Here (Viewfinder)".
//! - Ground Viewfinder 16–200 mm Rule-of-Thirds & Compass Overlay.

use crate::landmarks::{LandmarkPreset, PRESET_LANDMARKS};
use crate::trails::PhotoTrail;
use egui::{Align2, Color32, CornerRadius, Frame, Margin, Pos2, Rect, Stroke, Vec2};
use pp_raycast::{CorridorCrossSectionSample, SkyDomeFireReport};
use pp_render::{CameraMode, SceneCamera, SurfaceStyle, TerrainHit};
use pp_weather::{
    verdict::wmo_weather_label, ActionableVerdict, ConfidenceTier, HazardSeverity, PrecipKind,
    WeatherReport, WeatherVisualState,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeatherOverride {
    Live,
    GoldenClear,
    Rainstorm,
    Snowstorm,
    CoastalFog,
}

impl WeatherOverride {
    pub fn label(self) -> &'static str {
        match self {
            Self::Live => "Live",
            Self::GoldenClear => "☀ Clear",
            Self::Rainstorm => "🌧 Rain",
            Self::Snowstorm => "❄ Snow",
            Self::CoastalFog => "🌫 Fog",
        }
    }

    pub fn visual_state_override(self, base: WeatherVisualState, target_elev_m: f32) -> WeatherVisualState {
        match self {
            Self::Live => base,
            Self::GoldenClear => WeatherVisualState {
                precip_kind: PrecipKind::None,
                rain_intensity: 0.0,
                snow_intensity: 0.0,
                surface_wetness: 0.0,
                snow_line_m: (target_elev_m + 650.0).max(3100.0),
                snow_cover_factor: 0.20,
                cloud_low: 0.06,
                cloud_mid: 0.14,
                cloud_high: 0.34,
                fog_density: 0.0,
                direct_transmittance: 0.90,
                storm_darkening: 0.0,
                sun_beam_rgb: [1.0, 0.64, 0.24],
                sky_fire_intensity: 0.78,
                ..base
            },
            Self::Rainstorm => WeatherVisualState {
                precip_kind: PrecipKind::Rain,
                rain_intensity: 0.85,
                snow_intensity: 0.0,
                surface_wetness: 0.96,
                snow_line_m: target_elev_m + 900.0,
                snow_cover_factor: 0.05,
                cloud_low: 0.88,
                cloud_mid: 0.85,
                cloud_high: 0.72,
                fog_base_m: (target_elev_m - 1400.0).max(0.0),
                fog_top_m: (target_elev_m - 680.0).max(120.0),
                fog_density: 0.24,
                wind_east_ms: 8.5,
                wind_north_ms: 3.2,
                aod_550: 0.13,
                direct_transmittance: 0.20,
                storm_darkening: 0.74,
                sun_beam_rgb: [0.55, 0.62, 0.72],
                sky_fire_intensity: 0.12,
            },
            Self::Snowstorm => WeatherVisualState {
                precip_kind: PrecipKind::Snow,
                rain_intensity: 0.0,
                snow_intensity: 0.88,
                surface_wetness: 0.12,
                snow_line_m: (target_elev_m - 1200.0).max(300.0),
                snow_cover_factor: 0.95,
                cloud_low: 0.90,
                cloud_mid: 0.88,
                cloud_high: 0.80,
                fog_base_m: (target_elev_m - 1000.0).max(0.0),
                fog_top_m: (target_elev_m - 200.0).max(150.0),
                fog_density: 0.30,
                wind_east_ms: 6.0,
                wind_north_ms: -2.5,
                aod_550: 0.18,
                direct_transmittance: 0.22,
                storm_darkening: 0.58,
                sun_beam_rgb: [0.76, 0.82, 0.92],
                sky_fire_intensity: 0.18,
            },
            Self::CoastalFog => WeatherVisualState {
                precip_kind: PrecipKind::None,
                rain_intensity: 0.0,
                snow_intensity: 0.0,
                surface_wetness: 0.15,
                snow_line_m: 3800.0,
                snow_cover_factor: 0.0,
                cloud_low: 0.78,
                cloud_mid: 0.12,
                cloud_high: 0.28,
                fog_base_m: 0.0,
                fog_top_m: (target_elev_m * 0.62).clamp(240.0, 1500.0),
                fog_density: 0.88,
                wind_east_ms: 5.0,
                wind_north_ms: 1.5,
                aod_550: 0.11,
                direct_transmittance: 0.78,
                storm_darkening: 0.05,
                sun_beam_rgb: [1.0, 0.56, 0.20],
                sky_fire_intensity: 0.72,
            },
        }
    }
}

#[derive(Debug)]
pub struct HudState {
    pub active_drawer: Option<HudDrawer>,
    pub show_custom_coords: bool,
    pub custom_lat_str: String,
    pub custom_lon_str: String,
}

impl Default for HudState {
    fn default() -> Self {
        Self {
            active_drawer: Some(HudDrawer::Brief),
            show_custom_coords: false,
            custom_lat_str: String::new(),
            custom_lon_str: String::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudDrawer {
    Brief,
    CrossSection,
    SkyFire,
    Trails,
    CameraScene,
}

pub struct HudActions {
    pub switch_preset: Option<&'static LandmarkPreset>,
    pub switch_custom: Option<(f64, f64)>,
    pub switch_date: Option<String>,
    pub step_day: i32,
    pub refresh_weather: bool,
    pub jump_hour: Option<f32>,
    pub stand_at_hit: Option<TerrainHit>,
    pub jump_to_trail_vantage: Option<(f64, f64)>,
    pub clear_clicked_hit: bool,
}

fn glass_frame() -> Frame {
    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(11, 17, 29, 222))
        .stroke(Stroke::new(1.0, Color32::from_rgba_unmultiplied(148, 163, 184, 52)))
        .corner_radius(CornerRadius::same(11))
        .inner_margin(Margin::symmetric(10, 7))
}

fn pill_button(ui: &mut egui::Ui, label: &str, active: bool) -> egui::Response {
    let fill = if active {
        Color32::from_rgba_unmultiplied(245, 158, 11, 52)
    } else {
        Color32::from_rgba_unmultiplied(30, 41, 59, 175)
    };
    let stroke = if active {
        Stroke::new(1.0, Color32::from_rgb(251, 191, 36))
    } else {
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(148, 163, 184, 48))
    };
    let text_col = if active {
        Color32::from_rgb(254, 243, 199)
    } else {
        Color32::from_rgb(226, 232, 240)
    };
    ui.add(
        egui::Button::new(egui::RichText::new(label).size(12.0).color(text_col))
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(8)),
    )
}

/// Draws crisp photographer framing guides (Rule of Thirds + Lens Focal Length + Compass Azimuth)
/// directly over the 3D scene when Ground Viewfinder mode is active.
pub fn draw_viewfinder_overlay(ctx: &egui::Context, camera: &SceneCamera, sun_az_deg: f32, sun_el_deg: f32) {
    if camera.mode != CameraMode::Viewfinder {
        return;
    }
    let screen = ctx.content_rect();
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::unique("pp_viewfinder_overlay"),
    ));

    // Rule of thirds lines (subtle translucent white)
    let stroke = Stroke::new(0.75, Color32::from_rgba_unmultiplied(248, 250, 252, 55));
    let w = screen.width();
    let h = screen.height();
    for frac in [1.0 / 3.0, 2.0 / 3.0] {
        painter.line_segment(
            [Pos2::new(screen.left() + w * frac, screen.top() + 65.0), Pos2::new(screen.left() + w * frac, screen.bottom() - 120.0)],
            stroke,
        );
        painter.line_segment(
            [Pos2::new(screen.left() + 40.0, screen.top() + h * frac), Pos2::new(screen.right() - 40.0, screen.top() + h * frac)],
            stroke,
        );
    }
    // Center reticle
    let c = screen.center();
    let ret_stroke = Stroke::new(1.1, Color32::from_rgba_unmultiplied(253, 224, 71, 140));
    painter.line_segment([Pos2::new(c.x - 10.0, c.y), Pos2::new(c.x + 10.0, c.y)], ret_stroke);
    painter.line_segment([Pos2::new(c.x, c.y - 10.0), Pos2::new(c.x, c.y + 10.0)], ret_stroke);

    // Top-right viewfinder optical readout
    let fov_h = (2.0 * (18.0_f32 / camera.focal_length_mm.clamp(14.0, 400.0)).atan()).to_degrees();
    painter.text(
        Pos2::new(screen.right() - 18.0, screen.top() + 72.0),
        Align2::RIGHT_TOP,
        format!(
            "{:.0}mm  |  HFOV {:.0}°  |  AZ {:.0}°  |  PITCH {:+.1}°  |  SUN {:.0}° / {:+.1}°",
            camera.focal_length_mm, fov_h, camera.look_az_deg, camera.look_pitch_deg, sun_az_deg, sun_el_deg
        ),
        egui::FontId::monospace(11.5),
        Color32::from_rgba_unmultiplied(254, 240, 138, 220),
    );
}

#[allow(clippy::too_many_arguments)]
pub fn draw_hud(
    ctx: &egui::Context,
    hud: &mut HudState,
    active_name: &str,
    active_region: &str,
    date_str: &str,
    lat: f64,
    lon: f64,
    local_hour: &mut f32,
    sun_az_deg: f32,
    sun_el_deg: f32,
    surface_style: &mut SurfaceStyle,
    weather_override: &mut WeatherOverride,
    shadow_depth: &mut f32,
    show_trees: &mut bool,
    show_precip: &mut bool,
    show_trails: &mut bool,
    show_light_rays: &mut bool,
    light_ray_opacity: &mut f32,
    camera: &mut SceneCamera,
    weather: Option<&WeatherReport>,
    weather_error: Option<&str>,
    scrubbed_verdict: Option<&ActionableVerdict>,
    trails: &[PhotoTrail],
    clicked_hit: Option<TerrainHit>,
    weather_loading: bool,
    terrain_loading: bool,
    tree_count: usize,
) -> HudActions {
    let mut actions = HudActions {
        switch_preset: None,
        switch_custom: None,
        switch_date: None,
        step_day: 0,
        refresh_weather: false,
        jump_hour: None,
        stand_at_hit: None,
        jump_to_trail_vantage: None,
        clear_clicked_hit: false,
    };

    draw_viewfinder_overlay(ctx, camera, sun_az_deg, sun_el_deg);

    // 1. TOP COMPACT FLOATING BAR
    egui::Area::new(egui::Id::unique("pp_top_bar"))
        .anchor(Align2::CENTER_TOP, Vec2::new(0.0, 12.0))
        .show(ctx, |ui| {
            glass_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.label(
                        egui::RichText::new("🏔 LightFinder")
                            .strong()
                            .size(13.5)
                            .color(Color32::from_rgb(253, 224, 71)),
                    );
                    ui.separator();

                    egui::ComboBox::from_id_salt("landmark_combo")
                        .selected_text(format!("{} · {}", active_name, active_region))
                        .width(195.0)
                        .show_ui(ui, |ui| {
                            for preset in PRESET_LANDMARKS {
                                let sel = preset.name == active_name;
                                if ui
                                    .selectable_label(sel, format!("{} ({})", preset.name, preset.region))
                                    .clicked()
                                {
                                    actions.switch_preset = Some(preset);
                                }
                            }
                        });

                    if pill_button(ui, "📍", hud.show_custom_coords)
                        .on_hover_text("Custom Lat / Lon")
                        .clicked()
                    {
                        hud.show_custom_coords = !hud.show_custom_coords;
                        if hud.custom_lat_str.is_empty() {
                            hud.custom_lat_str = format!("{:.4}", lat);
                            hud.custom_lon_str = format!("{:.4}", lon);
                        }
                    }

                    ui.separator();

                    // Date stepper (◀ YYYY-MM-DD ▶)
                    if pill_button(ui, "◀", false)
                        .on_hover_text("Previous day forecast")
                        .clicked()
                    {
                        actions.step_day = -1;
                    }
                    ui.label(
                        egui::RichText::new(date_str)
                            .monospace()
                            .size(11.5)
                            .color(Color32::from_rgb(226, 232, 240)),
                    );
                    if pill_button(ui, "▶", false)
                        .on_hover_text("Next day forecast")
                        .clicked()
                    {
                        actions.step_day = 1;
                    }

                    ui.separator();

                    let hh = local_hour.floor() as u32;
                    let mm = ((*local_hour - local_hour.floor()) * 60.0).round() as u32;
                    ui.label(
                        egui::RichText::new(format!("{:02}:{:02}", hh % 24, mm % 60))
                            .monospace()
                            .strong()
                            .size(12.5)
                            .color(Color32::from_rgb(248, 250, 252)),
                    );
                    ui.add(
                        egui::Slider::new(local_hour, 5.0..=21.0)
                            .show_value(false)
                            .step_by(0.1),
                    );
                    if pill_button(ui, "🌅 AM", false)
                        .on_hover_text("Jump to Sunrise Golden Hour")
                        .clicked()
                    {
                        actions.jump_hour = Some(7.0);
                    }
                    if pill_button(ui, "🌇 PM", false)
                        .on_hover_text("Jump to Sunset Golden Hour")
                        .clicked()
                    {
                        actions.jump_hour = Some(17.5);
                    }

                    ui.separator();

                    if pill_button(ui, "☀ Rays", *show_light_rays)
                        .on_hover_text("Toggle 3D Light-Ray Vector Field & Shadow Boundaries")
                        .clicked()
                    {
                        *show_light_rays = !*show_light_rays;
                    }

                    ui.separator();

                    for (st, lbl) in [
                        (SurfaceStyle::Photoreal, "Sat"),
                        (SurfaceStyle::Topo, "Topo"),
                        (SurfaceStyle::Relief, "Relief"),
                    ] {
                        if pill_button(ui, lbl, *surface_style == st).clicked() {
                            *surface_style = st;
                        }
                    }

                    ui.separator();

                    let sim_label = match *weather_override {
                        WeatherOverride::Live => "Live Forecast".to_string(),
                        other => format!("Sim: {}", other.label()),
                    };
                    egui::ComboBox::from_id_salt("weather_sim_combo")
                        .selected_text(sim_label)
                        .width(106.0)
                        .show_ui(ui, |ui| {
                            for ov in [
                                WeatherOverride::Live,
                                WeatherOverride::GoldenClear,
                                WeatherOverride::Rainstorm,
                                WeatherOverride::Snowstorm,
                                WeatherOverride::CoastalFog,
                            ] {
                                let label = if ov == WeatherOverride::Live {
                                    "📡 Live Forecast"
                                } else {
                                    ov.label()
                                };
                                if ui.selectable_label(*weather_override == ov, label).clicked() {
                                    *weather_override = ov;
                                }
                            }
                        });

                    if terrain_loading || weather_loading {
                        ui.spinner();
                    }
                });

                if hud.show_custom_coords {
                    ui.add_space(5.0);
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Lat:").size(11.5).color(Color32::LIGHT_GRAY));
                        ui.add(egui::TextEdit::singleline(&mut hud.custom_lat_str).desired_width(82.0));
                        ui.label(egui::RichText::new("Lon:").size(11.5).color(Color32::LIGHT_GRAY));
                        ui.add(egui::TextEdit::singleline(&mut hud.custom_lon_str).desired_width(92.0));
                        if pill_button(ui, "Go", true).clicked() {
                            if let (Ok(la), Ok(lo)) = (
                                hud.custom_lat_str.trim().parse::<f64>(),
                                hud.custom_lon_str.trim().parse::<f64>(),
                            ) {
                                actions.switch_custom = Some((la.clamp(-80.0, 80.0), lo.clamp(-180.0, 180.0)));
                                hud.show_custom_coords = false;
                            }
                        }
                    });
                }
            });
        });

    // 2. CLICKED TERRAIN SPOT INSPECTOR CARD (Top-Left, only when user clicked a ridge/trail)
    if let Some(hit) = clicked_hit {
        egui::Area::new(egui::Id::unique("pp_clicked_spot"))
            .anchor(Align2::LEFT_TOP, Vec2::new(14.0, 68.0))
            .show(ctx, |ui| {
                glass_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "📍 {:.0} ft ({:.0} m) · Slope {:.0}°",
                                hit.elev_m * 3.28084,
                                hit.elev_m,
                                hit.slope_deg
                            ))
                            .strong()
                            .size(12.0)
                            .color(Color32::from_rgb(254, 240, 138)),
                        );
                        if pill_button(ui, "📷 Stand Here", true).clicked() {
                            actions.stand_at_hit = Some(hit);
                        }
                        if ui.small_button("✕").clicked() {
                            actions.clear_clicked_hit = true;
                        }
                    });
                    ui.label(
                        egui::RichText::new(format!("{:.4}°, {:.4}°", hit.lat, hit.lon))
                            .size(10.5)
                            .color(Color32::from_rgb(148, 163, 184)),
                    );
                });
            });
    }

    // 3. BOTTOM-LEFT COMPACT ICON PILL DOCK
    let active_v = scrubbed_verdict.or_else(|| weather.map(|r| &r.verdict));
    egui::Area::new(egui::Id::unique("pp_bottom_dock"))
        .anchor(Align2::LEFT_BOTTOM, Vec2::new(14.0, -14.0))
        .show(ctx, |ui| {
            glass_frame().show(ui, |ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 6.0;

                    // Row 1: Decisive NWS-style Verdict + Confidence Badge + Conditions Pill
                    ui.horizontal(|ui| {
                        if let Some(v) = active_v {
                            ui.label(
                                egui::RichText::new(format!("{} {}", v.icon, v.headline))
                                    .strong()
                                    .size(14.5)
                                    .color(Color32::from_rgb(254, 249, 195)),
                            );
                            let conf_col = match v.confidence {
                                ConfidenceTier::High => Color32::from_rgb(52, 211, 153),
                                ConfidenceTier::Medium => Color32::from_rgb(251, 191, 36),
                                ConfidenceTier::Low => Color32::from_rgb(248, 113, 113),
                            };
                            Frame::NONE
                                .fill(Color32::from_rgba_unmultiplied(conf_col.r(), conf_col.g(), conf_col.b(), 30))
                                .stroke(Stroke::new(0.8, conf_col))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::symmetric(6, 2))
                                .show(ui, |ui| {
                                    ui.label(egui::RichText::new(v.confidence.short_label()).size(11.0).color(conf_col));
                                });

                            ui.separator();
                            ui.label(
                                egui::RichText::new(&v.conditions_pill)
                                    .size(12.5)
                                    .color(Color32::from_rgb(226, 232, 240)),
                            );
                        } else if let Some(err) = weather_error {
                            ui.label(
                                egui::RichText::new(format!("⚠ Weather offline: {}", err))
                                    .size(12.0)
                                    .color(Color32::from_rgb(252, 165, 165)),
                            );
                            if pill_button(ui, "↻ Retry", true).clicked() {
                                actions.refresh_weather = true;
                            }
                        } else {
                            ui.label(
                                egui::RichText::new("⏳ Fetching NOAA NWS + 7-day & 3 km HRRR forecast…")
                                    .size(12.5)
                                    .color(Color32::from_rgb(203, 213, 225)),
                            );
                        }
                    });

                    // Row 2: Inclement Weather Badges & Swing Warning
                    if let Some(v) = active_v {
                        if !v.hazards.is_empty() || v.swing_warning.is_some() {
                            ui.horizontal_wrapped(|ui| {
                                for hz in &v.hazards {
                                    let (bg, fg) = match hz.severity {
                                        HazardSeverity::Warning => (
                                            Color32::from_rgba_unmultiplied(239, 68, 68, 48),
                                            Color32::from_rgb(254, 202, 202),
                                        ),
                                        HazardSeverity::Advisory => (
                                            Color32::from_rgba_unmultiplied(56, 189, 248, 42),
                                            Color32::from_rgb(186, 230, 253),
                                        ),
                                        HazardSeverity::Info => (
                                            Color32::from_rgba_unmultiplied(148, 163, 184, 34),
                                            Color32::from_rgb(226, 232, 240),
                                        ),
                                    };
                                    Frame::NONE
                                        .fill(bg)
                                        .stroke(Stroke::new(0.8, fg.gamma_multiply(0.75)))
                                        .corner_radius(CornerRadius::same(7))
                                        .inner_margin(Margin::symmetric(7, 2))
                                        .show(ui, |ui| {
                                            ui.label(
                                                egui::RichText::new(format!("{} {}", hz.icon, hz.short_label))
                                                    .size(11.5)
                                                    .strong()
                                                    .color(fg),
                                            )
                                            .on_hover_text(&hz.detail);
                                        });
                                }
                                if let Some(ref sw) = v.swing_warning {
                                    Frame::NONE
                                        .fill(Color32::from_rgba_unmultiplied(245, 158, 11, 36))
                                        .stroke(Stroke::new(0.8, Color32::from_rgb(251, 191, 36)))
                                        .corner_radius(CornerRadius::same(7))
                                        .inner_margin(Margin::symmetric(7, 2))
                                        .show(ui, |ui| {
                                            ui.label(
                                                egui::RichText::new("↕ Boom-or-bust")
                                                    .size(11.5)
                                                    .color(Color32::from_rgb(254, 240, 138)),
                                            )
                                            .on_hover_text(sw);
                                        });
                                }
                            });
                        }
                    }

                    // Row 3: Compact Daytime Hourly Icon Strip (6am..8pm — click any hour for instant scrub!)
                    if let Some(rep) = weather {
                        if rep.hourly.len() >= 20 {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 3.0;
                                let cur_h = local_hour.round() as usize;
                                for h in (6..=20).step_by(2) {
                                    let pt = &rep.hourly[h];
                                    let (ic, _, _) = wmo_weather_label(pt.weather_code);
                                    let lbl = format!("{} {:02}h", ic, h);
                                    let is_cur = cur_h == h || cur_h == h + 1;
                                    if pill_button(ui, &lbl, is_cur)
                                        .on_hover_text(format!(
                                            "{:02}:00 · {:.0}°F · Cloud {:.0}% · Precip {:.0}%",
                                            h,
                                            pt.temp_c * 1.8 + 32.0,
                                            pt.cloud_total_pct,
                                            pt.precip_prob_pct
                                        ))
                                        .clicked()
                                    {
                                        actions.jump_hour = Some(h as f32);
                                    }
                                }
                            });
                        }
                    }

                    // Row 4: Compact Icon Navigation Pills (Brief · Trails · Ray 380km · Sky Fire · Lens)
                    ui.horizontal(|ui| {
                        let toggle_drawer = |hud: &mut HudState, d: HudDrawer| {
                            hud.active_drawer = if hud.active_drawer == Some(d) { None } else { Some(d) };
                        };
                        if pill_button(ui, "📋 Brief", hud.active_drawer == Some(HudDrawer::Brief)).clicked() {
                            toggle_drawer(hud, HudDrawer::Brief);
                        }
                        if pill_button(
                            ui,
                            &format!("🥾 Trails {}", trails.len()),
                            hud.active_drawer == Some(HudDrawer::Trails),
                        )
                        .clicked()
                        {
                            toggle_drawer(hud, HudDrawer::Trails);
                        }
                        if pill_button(ui, "☀ Ray 380km", hud.active_drawer == Some(HudDrawer::CrossSection)).clicked() {
                            toggle_drawer(hud, HudDrawer::CrossSection);
                        }
                        let fire_lbl = active_v
                            .and_then(|v| {
                                if v.best_sky_fire_score > 1.0 {
                                    Some(format!("🔥 Sky {:.0}", v.best_sky_fire_score))
                                } else {
                                    None
                                }
                            })
                            .unwrap_or_else(|| "🔥 Sky Fire".to_string());
                        if pill_button(ui, &fire_lbl, hud.active_drawer == Some(HudDrawer::SkyFire)).clicked() {
                            toggle_drawer(hud, HudDrawer::SkyFire);
                        }
                        let cam_lbl = match camera.mode {
                            CameraMode::Orbit => "📷 Orbit",
                            CameraMode::Viewfinder => "📷 Lens",
                        };
                        if pill_button(ui, cam_lbl, hud.active_drawer == Some(HudDrawer::CameraScene)).clicked() {
                            toggle_drawer(hud, HudDrawer::CameraScene);
                        }
                        if pill_button(ui, "↻", false).on_hover_text("Refresh live weather").clicked() {
                            actions.refresh_weather = true;
                        }

                        ui.separator();
                        let tier_str = weather
                            .map(|r| {
                                if r.used_nested_grid {
                                    format!("HRRR {}h · {}ms", r.hrrr_bracket_count.max(1), r.fetch_ms)
                                } else {
                                    format!("Tier 1 · {}ms", r.fetch_ms)
                                }
                            })
                            .unwrap_or_else(|| format!("Sun {:.0}°/{:.1}°", sun_az_deg, sun_el_deg));
                        ui.label(
                            egui::RichText::new(format!("{} · {}k trees", tier_str, tree_count / 1000))
                                .size(10.5)
                                .color(Color32::from_rgb(148, 163, 184)),
                        );
                    });
                });
            });
        });

    // 4. COLLAPSIBLE FLOATING DRAWER (Right side)
    if let Some(drawer) = hud.active_drawer {
        egui::Area::new(egui::Id::unique("pp_drawer"))
            .anchor(Align2::RIGHT_BOTTOM, Vec2::new(-14.0, -14.0))
            .show(ctx, |ui| {
                glass_frame().show(ui, |ui| {
                    ui.set_width(356.0);
                    ui.horizontal(|ui| {
                        let title = match drawer {
                            HudDrawer::Brief => "📋 Photographer Brief & Forecast",
                            HudDrawer::CrossSection => "☀ 0–380 km Solar Ray Cross-Section",
                            HudDrawer::SkyFire => "🔥 Directional Sky-Dome Fire",
                            HudDrawer::Trails => "🥾 Photography Trails & Viewpoints",
                            HudDrawer::CameraScene => "📷 Lens, Shadows & 3D Scene",
                        };
                        ui.label(egui::RichText::new(title).strong().size(13.0).color(Color32::from_rgb(248, 250, 252)));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("✕").clicked() {
                                hud.active_drawer = None;
                            }
                        });
                    });
                    ui.separator();

                    match drawer {
                        HudDrawer::Brief => {
                            if let (Some(rep), Some(v)) = (weather, active_v) {
                                egui::ScrollArea::vertical().max_height(470.0).show(ui, |ui| {
                                    ui.label(egui::RichText::new(&v.brief_line).size(12.0).color(Color32::from_rgb(226, 232, 240)));
                                    if let Some(ref sw) = v.swing_warning {
                                        ui.add_space(4.0);
                                        ui.label(egui::RichText::new(format!("↕ {}", sw)).size(11.5).color(Color32::from_rgb(253, 224, 71)));
                                    }

                                    // Sunrise & Sunset Golden Hour Shoot Window Cards
                                    if rep.hourly.len() >= 20 {
                                        ui.add_space(6.0);
                                        let today_d = rep.daily_outlook.iter().find(|d| d.date_str == date_str).or_else(|| rep.daily_outlook.first());
                                        let parse_hhmm = |iso: &str, fallback_h: usize| -> (usize, String) {
                                            if let Some(tpart) = iso.split('T').nth(1) {
                                                let h = tpart.get(0..2).and_then(|s| s.parse::<usize>().ok()).unwrap_or(fallback_h);
                                                return (h.min(23), tpart.chars().take(5).collect());
                                            }
                                            (fallback_h, format!("{:02}:00", fallback_h))
                                        };
                                        let (sr_h, sr_lbl) = today_d
                                            .map(|d| parse_hhmm(&d.sunrise_iso, 7))
                                            .unwrap_or((7, "07:00".to_string()));
                                        let (ss_h, ss_lbl) = today_d
                                            .map(|d| parse_hhmm(&d.sunset_iso, 17))
                                            .unwrap_or((17, "17:00".to_string()));

                                        ui.columns(2, |cols| {
                                            for (col_idx, (title, h_idx, t_lbl)) in [
                                                ("🌅 Sunrise", sr_h, sr_lbl),
                                                ("🌇 Sunset", ss_h, ss_lbl),
                                            ]
                                            .into_iter()
                                            .enumerate()
                                            {
                                                let (pt, hv) = rep.verdict_for_hour(h_idx);
                                                let (ic, _, _) = wmo_weather_label(pt.weather_code);
                                                Frame::NONE
                                                    .fill(Color32::from_rgba_unmultiplied(30, 41, 59, 155))
                                                    .stroke(Stroke::new(0.8, Color32::from_rgba_unmultiplied(148, 163, 184, 48)))
                                                    .corner_radius(CornerRadius::same(8))
                                                    .inner_margin(Margin::symmetric(8, 6))
                                                    .show(&mut cols[col_idx], |ui| {
                                                        ui.horizontal(|ui| {
                                                            ui.label(egui::RichText::new(title).strong().size(11.5).color(Color32::from_rgb(253, 224, 71)));
                                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                                if pill_button(ui, &t_lbl, false).clicked() {
                                                                    actions.jump_hour = Some(h_idx as f32);
                                                                }
                                                            });
                                                        });
                                                        ui.label(
                                                            egui::RichText::new(format!(
                                                                "{} {:.0}°F · ☁ {:.0}% · 💧 {:.0}%",
                                                                ic,
                                                                pt.temp_c * 1.8 + 32.0,
                                                                pt.cloud_total_pct,
                                                                pt.precip_prob_pct
                                                            ))
                                                            .size(11.0)
                                                            .color(Color32::from_rgb(226, 232, 240)),
                                                        );
                                                        ui.label(
                                                            egui::RichText::new(format!("{} {}", hv.icon, hv.headline))
                                                                .size(10.5)
                                                                .color(Color32::from_rgb(186, 230, 253)),
                                                        );
                                                    });
                                            }
                                        });
                                    }

                                    // Clickable 7-Day Multi-Day Forecast Strip
                                    if !rep.daily_outlook.is_empty() {
                                        ui.add_space(7.0);
                                        ui.label(
                                            egui::RichText::new("7-DAY FORECAST (click any day)")
                                                .strong()
                                                .size(10.0)
                                                .color(Color32::from_rgb(148, 163, 184)),
                                        );
                                        ui.add_space(2.0);
                                        ui.horizontal_wrapped(|ui| {
                                            ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                                            for day in &rep.daily_outlook {
                                                let (ic, _, _) = wmo_weather_label(day.weather_code);
                                                let short_d = day.date_str.get(5..10).unwrap_or(&day.date_str);
                                                let hi_f = (day.temp_max_c * 1.8 + 32.0).round() as i32;
                                                let lo_f = (day.temp_min_c * 1.8 + 32.0).round() as i32;
                                                let active = day.date_str == date_str;
                                                let precip_tag = if day.snowfall_sum_cm >= 0.5 {
                                                    format!(" ❄{:.0}%", day.precip_prob_max_pct)
                                                } else if day.precip_prob_max_pct >= 25.0 {
                                                    format!(" 💧{:.0}%", day.precip_prob_max_pct)
                                                } else {
                                                    String::new()
                                                };
                                                let chip = format!("{} {} {}/{}°{}", short_d, ic, hi_f, lo_f, precip_tag);
                                                if pill_button(ui, &chip, active)
                                                    .on_hover_text(format!(
                                                        "{} · High {}°F / Low {}°F · Precip {:.0}% ({:.1} mm) · Gust {:.0} mph",
                                                        day.date_str,
                                                        hi_f,
                                                        lo_f,
                                                        day.precip_prob_max_pct,
                                                        day.precip_sum_mm,
                                                        day.wind_gust_max_kmh * 0.621371
                                                    ))
                                                    .clicked()
                                                {
                                                    actions.switch_date = Some(day.date_str.clone());
                                                }
                                            }
                                        });
                                    }

                                    // Official NOAA NWS Multi-Period Narrative Forecast
                                    if let Some(ref nws) = rep.nws {
                                        if !nws.periods.is_empty() {
                                            ui.add_space(7.0);
                                            ui.label(
                                                egui::RichText::new(format!("NOAA NWS FORECAST ({})", nws.office))
                                                    .strong()
                                                    .size(10.0)
                                                    .color(Color32::from_rgb(125, 211, 252)),
                                            );
                                            for p in nws.periods.iter().take(3) {
                                                let pop_s = p
                                                    .precip_prob_pct
                                                    .map(|v| format!(" · {:.0}% precip", v))
                                                    .unwrap_or_default();
                                                ui.label(
                                                    egui::RichText::new(format!(
                                                        "{}: {:.0}°F · {}{}",
                                                        p.name, p.temperature_f, p.short_forecast, pop_s
                                                    ))
                                                    .size(11.0)
                                                    .color(Color32::from_rgb(226, 232, 240)),
                                                )
                                                .on_hover_text(&p.detailed_forecast);
                                            }
                                        }
                                    }

                                    if let Some(ref cyc) = rep.hrrr_cycle {
                                        ui.add_space(5.0);
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "Source: {} ({}-hr bracket · Nested 2D 3 km Grid)",
                                                cyc,
                                                rep.hrrr_bracket_count.max(1)
                                            ))
                                            .size(10.5)
                                            .color(Color32::from_rgb(148, 163, 184)),
                                        );
                                    }
                                    ui.add_space(6.0);
                                    ui.collapsing("Forecast Spread & Models (P10 / P50 / P90)", |ui| {
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "Direct Light Odds:  P10 {:.0}%  ·  Expected {:.0}%  ·  P90 {:.0}%",
                                                v.light_p10_pct, v.light_p50_pct, v.light_p90_pct
                                            ))
                                            .size(11.5)
                                            .color(Color32::from_rgb(226, 232, 240)),
                                        );
                                        for (m, c) in rep.consensus.model_names.iter().zip(rep.consensus.cloud_total_pcts.iter()) {
                                            ui.label(
                                                egui::RichText::new(format!("  • {}: {:.0}% cloud", m, c))
                                                    .size(11.0)
                                                    .color(Color32::from_rgb(148, 163, 184)),
                                            );
                                        }
                                    });
                                });
                            } else if let Some(err) = weather_error {
                                ui.label(
                                    egui::RichText::new(format!("⚠ Forecast fetch error:\n{}", err))
                                        .size(11.5)
                                        .color(Color32::from_rgb(252, 165, 165)),
                                );
                                ui.add_space(6.0);
                                if pill_button(ui, "↻ Retry Forecast", true).clicked() {
                                    actions.refresh_weather = true;
                                }
                            } else {
                                ui.label("Loading live NOAA NWS + 7-day & 3 km HRRR forecast…");
                            }
                        }
                        HudDrawer::Trails => {
                            ui.checkbox(show_trails, "Show 3D Trail Ribbons on Terrain");
                            ui.add_space(4.0);
                            if trails.is_empty() {
                                ui.label(egui::RichText::new("No curated trails for custom pin — click any ridge to inspect & stand there!").size(11.5).color(Color32::LIGHT_GRAY));
                            } else {
                                for tr in trails {
                                    Frame::NONE
                                        .fill(Color32::from_rgba_unmultiplied(30, 41, 59, 145))
                                        .corner_radius(CornerRadius::same(7))
                                        .inner_margin(Margin::symmetric(8, 6))
                                        .show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                ui.vertical(|ui| {
                                                    ui.label(egui::RichText::new(tr.name).strong().size(12.0).color(Color32::from_rgb(248, 250, 252)));
                                                    ui.label(
                                                        egui::RichText::new(format!(
                                                            "{:.1} mi · +{} ft · {}",
                                                            tr.distance_mi, tr.gain_ft, tr.best_light
                                                        ))
                                                        .size(10.5)
                                                        .color(Color32::from_rgb(148, 163, 184)),
                                                    );
                                                });
                                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                    if pill_button(ui, "📷 View", false).clicked() {
                                                        actions.jump_to_trail_vantage = Some((tr.vantage_lat, tr.vantage_lon));
                                                    }
                                                });
                                            });
                                        });
                                    ui.add_space(4.0);
                                }
                            }
                        }
                        HudDrawer::CrossSection => {
                            if let Some(cs) = weather.and_then(|r| r.corridor_ray.as_ref()).map(|c| &c.cross_section) {
                                draw_cross_section_plot(ui, cs);
                            } else {
                                ui.label("Loading 0–380 km corridor raymarch…");
                            }
                        }
                        HudDrawer::SkyFire => {
                            if let Some(sdf) = weather.and_then(|r| r.sky_dome_fire.as_ref()) {
                                draw_sky_dome_compass(ui, sdf, sun_az_deg);
                            } else {
                                ui.label("Loading directional sky-dome fire…");
                            }
                        }
                        HudDrawer::CameraScene => {
                            ui.horizontal(|ui| {
                                if pill_button(ui, "Orbit", camera.mode == CameraMode::Orbit).clicked() {
                                    camera.mode = CameraMode::Orbit;
                                }
                                if pill_button(ui, "Ground Viewfinder", camera.mode == CameraMode::Viewfinder).clicked() {
                                    camera.mode = CameraMode::Viewfinder;
                                }
                            });
                            if camera.mode == CameraMode::Viewfinder {
                                ui.add_space(4.0);
                                ui.horizontal_wrapped(|ui| {
                                    for fl in [16.0, 24.0, 35.0, 50.0, 85.0, 135.0, 200.0] {
                                        if pill_button(ui, &format!("{:.0}mm", fl), (camera.focal_length_mm - fl).abs() < 2.0).clicked() {
                                            camera.focal_length_mm = fl;
                                        }
                                    }
                                });
                            }
                            ui.add_space(6.0);
                            ui.checkbox(show_light_rays, "3D Light-Ray Vector Field & Shadow Boundaries");
                            if *show_light_rays {
                                ui.add(egui::Slider::new(light_ray_opacity, 0.25..=1.8).text("Light Ray Intensity"));
                            }
                            ui.add(egui::Slider::new(shadow_depth, 0.7..=1.55).text("Shadow Darkness"));
                            ui.checkbox(show_trees, "3D Instanced Conifer Forests");
                            ui.checkbox(show_trails, "3D Trail Ribbons");
                            ui.checkbox(show_precip, "3D Rain & Snow Precipitation");
                            ui.label(
                                egui::RichText::new("Grab & Drag: Pan · Right/Shift-Drag: Orbit · Scroll/Pinch: Zoom · Click: Inspect")
                                    .size(10.5)
                                    .color(Color32::from_rgb(148, 163, 184)),
                            );
                        }
                    }
                });
            });
    }

    actions
}

fn draw_cross_section_plot(ui: &mut egui::Ui, samples: &[CorridorCrossSectionSample]) {
    let desired = Vec2::new(336.0, 128.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6.0, Color32::from_rgba_unmultiplied(15, 23, 42, 220));

    if samples.len() < 2 {
        return;
    }
    let max_d = samples.last().map(|s| s.distance_km).unwrap_or(380.0).max(180.0) as f32;
    let max_alt = 12_500.0_f32;
    let pad = 8.0;
    let x_of = |d_km: f32| rect.right() - pad - (d_km / max_d).clamp(0.0, 1.0) * (rect.width() - pad * 2.0);
    let y_of = |z_m: f32| rect.bottom() - pad - (z_m / max_alt).clamp(0.0, 1.0) * (rect.height() - pad * 2.0);

    let col_w = ((rect.width() - pad * 2.0) / samples.len().max(1) as f32).max(4.0);
    for s in samples {
        let cx = x_of(s.distance_km as f32);
        if s.high_cf > 0.05 {
            let r = Rect::from_min_max(Pos2::new(cx - col_w * 0.5, y_of(11_200.0)), Pos2::new(cx + col_w * 0.5, y_of(6_200.0)));
            painter.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(251, 191, 36, (s.high_cf * 150.0) as u8));
        }
        if s.mid_cf > 0.05 {
            let r = Rect::from_min_max(Pos2::new(cx - col_w * 0.5, y_of(5_800.0)), Pos2::new(cx + col_w * 0.5, y_of(2_600.0)));
            painter.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(148, 163, 184, (s.mid_cf * 170.0) as u8));
        }
        if s.bl_cf > 0.05 {
            let r = Rect::from_min_max(Pos2::new(cx - col_w * 0.5, y_of(s.bl_top_asl_m as f32)), Pos2::new(cx + col_w * 0.5, y_of(s.terrain_asl_m as f32)));
            painter.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(45, 212, 191, (s.bl_cf * 195.0) as u8));
        }
    }

    let terr_pts: Vec<Pos2> = samples.iter().map(|s| Pos2::new(x_of(s.distance_km as f32), y_of(s.terrain_asl_m as f32))).collect();
    painter.add(egui::Shape::line(terr_pts, Stroke::new(1.6, Color32::from_rgb(100, 116, 139))));

    for win in samples.windows(2) {
        let a = &win[0];
        let b = &win[1];
        let c = Color32::from_rgb(
            ((b.beam_rgb[0] * 255.0 + 45.0).clamp(80.0, 255.0)) as u8,
            ((b.beam_rgb[1] * 235.0 + 20.0).clamp(50.0, 245.0)) as u8,
            ((b.beam_rgb[2] * 220.0).clamp(30.0, 220.0)) as u8,
        );
        painter.line_segment(
            [
                Pos2::new(x_of(a.distance_km as f32), y_of(a.ray_altitude_asl_m as f32)),
                Pos2::new(x_of(b.distance_km as f32), y_of(b.ray_altitude_asl_m as f32)),
            ],
            Stroke::new(2.3, c),
        );
    }

    ui.label(
        egui::RichText::new("380 km Horizon (Left) → 0 km Target (Right) · Teal=Fog · Grey=Mid · Gold=Cirrus")
            .size(10.0)
            .color(Color32::from_rgb(148, 163, 184)),
    );
}

fn draw_sky_dome_compass(ui: &mut egui::Ui, sdf: &SkyDomeFireReport, sun_az_deg: f32) {
    ui.label(
        egui::RichText::new(format!(
            "Peak Burn: {} ({:.0}/100) · Alpenglow ({:.1}°): {} ({:.0}/100)",
            sdf.best_direction,
            sdf.best_fire_score,
            sdf.alpenglow_eval_el_deg,
            sdf.alpenglow_best_direction,
            sdf.alpenglow_best_score
        ))
        .size(11.0)
        .color(Color32::from_rgb(254, 215, 170)),
    );
    let desired = Vec2::new(336.0, 125.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6.0, Color32::from_rgba_unmultiplied(15, 23, 42, 220));

    let centers = [
        (Pos2::new(rect.left() + 85.0, rect.center().y + 5.0), false, "Golden Hour"),
        (Pos2::new(rect.right() - 85.0, rect.center().y + 5.0), true, "Alpenglow (-1.8°)"),
    ];
    for (center, is_alp, title) in centers {
        painter.text(
            Pos2::new(center.x, rect.top() + 9.0),
            Align2::CENTER_CENTER,
            title,
            egui::FontId::proportional(10.5),
            Color32::from_rgb(203, 213, 225),
        );
        painter.circle_stroke(center, 44.0, Stroke::new(1.0, Color32::from_rgba_unmultiplied(148, 163, 184, 70)));
        painter.circle_stroke(center, 24.0, Stroke::new(0.8, Color32::from_rgba_unmultiplied(148, 163, 184, 45)));

        for sec in &sdf.sectors {
            let score = if is_alp { sec.alpenglow_fire_score } else { sec.primary_fire_score };
            let rgb = if is_alp { sec.alpenglow_rgb } else { sec.primary_rgb };
            let r_px = if sec.ring_km < 1.0 {
                0.0
            } else if sec.ring_km < 50.0 {
                16.0
            } else {
                34.0
            };
            let rad = ((sec.azimuth_deg as f32) - 90.0).to_radians();
            let p = Pos2::new(center.x + r_px * rad.cos(), center.y + r_px * rad.sin());
            let s = (score as f32 / 100.0).clamp(0.0, 1.0);
            let col = if s < 0.08 {
                Color32::from_rgba_unmultiplied(51, 65, 85, 130)
            } else {
                Color32::from_rgba_unmultiplied(
                    (170.0 + rgb[0] * 85.0).clamp(0.0, 255.0) as u8,
                    (48.0 + rgb[1] * 145.0).clamp(0.0, 255.0) as u8,
                    (32.0 + rgb[2] * 95.0).clamp(0.0, 255.0) as u8,
                    (75.0 + s * 175.0) as u8,
                )
            };
            painter.circle_filled(p, if sec.ring_km < 1.0 { 9.5 } else { 7.5 }, col);
        }
        let srad = (sun_az_deg - 90.0).to_radians();
        painter.circle_filled(
            Pos2::new(center.x + 44.0 * srad.cos(), center.y + 44.0 * srad.sin()),
            3.5,
            Color32::from_rgb(253, 224, 71),
        );
    }
}
