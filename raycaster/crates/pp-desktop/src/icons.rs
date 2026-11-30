//! Crisp custom vector icons rendered directly via `egui::Painter` primitives.
//!
//! Eliminates font-dependent emoji tofu squares/rectangles across macOS, Linux, and Windows
//! while delivering Retina-sharp, color-coded photography & weather iconography.

use egui::{Color32, CornerRadius, Pos2, Rect, Sense, Shape, Stroke, Vec2};
use pp_weather::{ActionableVerdict, PrecipKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiIcon {
    Mountain,
    Search,
    Pin,
    Compass,
    Refresh,
    Camera,
    Target,
    Eye,
    EyeBlocked,
    Clock,
    Document,
    #[allow(dead_code)]
    Note,
    Warning,
    SunRays,
    Cloud,
    Trail,
    Moon,
    Sunrise,
    Midday,
    Sunset,
    WeatherClear,
    WeatherPartly,
    WeatherOvercast,
    WeatherFog,
    WeatherRain,
    WeatherSnow,
    WeatherRainSnow,
    WeatherStorm,
    WeatherWind,
    WeatherFreeze,
    WeatherFire,
    Drop,
    Sparkle,
}

pub fn weather_icon_from_wmo(wmo_code: i32, is_night: bool) -> UiIcon {
    match wmo_code {
        0 => {
            if is_night {
                UiIcon::Moon
            } else {
                UiIcon::WeatherClear
            }
        }
        1 | 2 => UiIcon::WeatherPartly,
        3 => UiIcon::WeatherOvercast,
        45 | 48 => UiIcon::WeatherFog,
        51 | 53 | 55 | 56 | 57 | 61 | 63 | 65 | 66 | 67 | 80 | 81 | 82 => UiIcon::WeatherRain,
        71 | 73 | 75 | 77 | 85 | 86 => UiIcon::WeatherSnow,
        95 | 96 | 99 => UiIcon::WeatherStorm,
        _ => UiIcon::WeatherOvercast,
    }
}

pub fn weather_icon_from_verdict(v: &ActionableVerdict) -> UiIcon {
    match v.visual_state.precip_kind {
        PrecipKind::Thunderstorm => UiIcon::WeatherStorm,
        PrecipKind::Snow | PrecipKind::HeavySnow => UiIcon::WeatherSnow,
        PrecipKind::MixedSnowRain => UiIcon::WeatherRainSnow,
        PrecipKind::Rain | PrecipKind::HeavyRain | PrecipKind::Drizzle => UiIcon::WeatherRain,
        PrecipKind::None => {
            let hl = v.headline.to_lowercase();
            if hl.contains("fog") {
                UiIcon::WeatherFog
            } else if hl.contains("fire") {
                UiIcon::WeatherFire
            } else if hl.contains("alpenglow") {
                UiIcon::Sunset
            } else if hl.contains("clear") {
                UiIcon::WeatherClear
            } else if hl.contains("overcast") {
                UiIcon::WeatherOvercast
            } else {
                UiIcon::WeatherPartly
            }
        }
    }
}

pub fn hazard_icon_from_label(label: &str) -> UiIcon {
    let l = label.to_lowercase();
    if l.contains("storm") || l.contains("thunder") {
        UiIcon::WeatherStorm
    } else if l.contains("snow") {
        UiIcon::WeatherSnow
    } else if l.contains("rain") {
        UiIcon::WeatherRain
    } else if l.contains("gust") || l.contains("wind") {
        UiIcon::WeatherWind
    } else if l.contains("fog") {
        UiIcon::WeatherFog
    } else if l.contains("freeze") {
        UiIcon::WeatherFreeze
    } else {
        UiIcon::Warning
    }
}

/// Allocates a `size x size` rect and paints a crisp vector icon inside it.
pub fn draw_icon(ui: &mut egui::Ui, icon: UiIcon, size: f32) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    paint_icon(ui.painter(), rect, icon);
    resp
}

/// Sleek glass pill button with a crisp vector icon + optional text label (zero emoji tofu!).
pub fn icon_pill_button(
    ui: &mut egui::Ui,
    icon: UiIcon,
    label: &str,
    active: bool,
) -> egui::Response {
    let fill = if active {
        Color32::from_rgba_unmultiplied(245, 158, 11, 56)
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

    let icon_sz = 13.0;
    let pad_x = if label.is_empty() { 6.0 } else { 7.0 };
    let pad_y = 4.0;
    let gap = if label.is_empty() { 0.0 } else { 4.5 };

    let galley = if label.is_empty() {
        None
    } else {
        Some(ui.painter().layout_no_wrap(
            label.to_string(),
            egui::FontId::proportional(11.5),
            text_col,
        ))
    };
    let text_w = galley.as_ref().map(|g| g.size().x).unwrap_or(0.0);
    let text_h = galley.as_ref().map(|g| g.size().y).unwrap_or(icon_sz);
    let total_w = pad_x * 2.0 + icon_sz + gap + text_w;
    let total_h = (icon_sz.max(text_h) + pad_y * 2.0).max(22.0);

    let (rect, resp) = ui.allocate_exact_size(Vec2::new(total_w, total_h), Sense::click());
    if ui.is_rect_visible(rect) {
        let hovered = resp.hovered();
        let bg = if hovered && !active {
            Color32::from_rgba_unmultiplied(51, 65, 85, 210)
        } else {
            fill
        };
        ui.painter()
            .rect(rect, CornerRadius::same(8), bg, stroke, egui::StrokeKind::Inside);

        let icon_rect = Rect::from_center_size(
            Pos2::new(rect.left() + pad_x + icon_sz * 0.5, rect.center().y),
            Vec2::splat(icon_sz),
        );
        paint_icon(ui.painter(), icon_rect, icon);

        if let Some(g) = galley {
            let text_pos = Pos2::new(
                icon_rect.right() + gap,
                rect.center().y - g.size().y * 0.5,
            );
            ui.painter().galley(text_pos, g, text_col);
        }
    }
    resp
}

pub fn paint_icon(p: &egui::Painter, rect: Rect, icon: UiIcon) {
    let c = rect.center();
    let r = rect.width().min(rect.height()) * 0.5;
    let sw = (r * 0.22).clamp(1.1, 2.2);

    let gold = Color32::from_rgb(253, 224, 71);
    let amber = Color32::from_rgb(251, 146, 60);
    let sky = Color32::from_rgb(56, 189, 248);
    let ice = Color32::from_rgb(186, 230, 253);
    let cloud_col = Color32::from_rgb(203, 213, 225);
    let slate = Color32::from_rgb(148, 163, 184);
    let green = Color32::from_rgb(52, 211, 153);
    let red = Color32::from_rgb(248, 113, 113);

    match icon {
        UiIcon::Mountain => {
            let pts = vec![
                Pos2::new(c.x - r * 0.92, c.y + r * 0.72),
                Pos2::new(c.x - r * 0.22, c.y - r * 0.62),
                Pos2::new(c.x + r * 0.10, c.y - r * 0.12),
                Pos2::new(c.x + r * 0.36, c.y - r * 0.48),
                Pos2::new(c.x + r * 0.92, c.y + r * 0.72),
            ];
            p.add(Shape::closed_line(pts.clone(), Stroke::new(sw, gold)));
            // Snow cap accent
            p.line_segment(
                [
                    Pos2::new(c.x - r * 0.40, c.y - r * 0.22),
                    Pos2::new(c.x - r * 0.04, c.y - r * 0.22),
                ],
                Stroke::new(sw, Color32::WHITE),
            );
        }
        UiIcon::Search => {
            let lens_c = Pos2::new(c.x - r * 0.16, c.y - r * 0.16);
            p.circle_stroke(lens_c, r * 0.52, Stroke::new(sw, cloud_col));
            p.line_segment(
                [
                    Pos2::new(lens_c.x + r * 0.36, lens_c.y + r * 0.36),
                    Pos2::new(c.x + r * 0.78, c.y + r * 0.78),
                ],
                Stroke::new(sw * 1.15, cloud_col),
            );
        }
        UiIcon::Pin => {
            let top = Pos2::new(c.x, c.y - r * 0.22);
            p.circle_stroke(top, r * 0.44, Stroke::new(sw, amber));
            p.circle_filled(top, r * 0.16, amber);
            p.line_segment(
                [Pos2::new(c.x - r * 0.34, c.y + r * 0.06), Pos2::new(c.x, c.y + r * 0.85)],
                Stroke::new(sw, amber),
            );
            p.line_segment(
                [Pos2::new(c.x + r * 0.34, c.y + r * 0.06), Pos2::new(c.x, c.y + r * 0.85)],
                Stroke::new(sw, amber),
            );
        }
        UiIcon::Compass => {
            p.circle_stroke(c, r * 0.82, Stroke::new(sw, slate));
            // North red tip + South white tip
            let n = Pos2::new(c.x, c.y - r * 0.62);
            let s = Pos2::new(c.x, c.y + r * 0.62);
            let e = Pos2::new(c.x + r * 0.22, c.y);
            let w = Pos2::new(c.x - r * 0.22, c.y);
            p.add(Shape::convex_polygon(vec![n, e, w], red, Stroke::NONE));
            p.add(Shape::convex_polygon(vec![s, w, e], cloud_col, Stroke::NONE));
        }
        UiIcon::Refresh => {
            let mut pts = Vec::with_capacity(14);
            for i in 0..=12 {
                let a = -0.3 + (i as f32 / 12.0) * std::f32::consts::TAU * 0.78;
                pts.push(Pos2::new(c.x + a.cos() * r * 0.68, c.y + a.sin() * r * 0.68));
            }
            p.add(Shape::line(pts, Stroke::new(sw, cloud_col)));
            let tip = Pos2::new(c.x + r * 0.66, c.y - r * 0.20);
            p.line_segment([tip, Pos2::new(tip.x - r * 0.34, tip.y - r * 0.10)], Stroke::new(sw, cloud_col));
            p.line_segment([tip, Pos2::new(tip.x + r * 0.06, tip.y - r * 0.36)], Stroke::new(sw, cloud_col));
        }
        UiIcon::Camera => {
            let body = Rect::from_center_size(
                Pos2::new(c.x, c.y + r * 0.10),
                Vec2::new(r * 1.56, r * 1.04),
            );
            p.rect_stroke(body, CornerRadius::same(2), Stroke::new(sw, gold), egui::StrokeKind::Inside);
            p.circle_stroke(body.center(), r * 0.30, Stroke::new(sw, gold));
            let hump = Rect::from_center_size(
                Pos2::new(c.x - r * 0.18, c.y - r * 0.50),
                Vec2::new(r * 0.52, r * 0.24),
            );
            p.rect_filled(hump, CornerRadius::same(1), gold);
        }
        UiIcon::Target => {
            p.circle_stroke(c, r * 0.72, Stroke::new(sw, sky));
            p.circle_filled(c, r * 0.22, sky);
            p.line_segment([Pos2::new(c.x - r * 0.9, c.y), Pos2::new(c.x - r * 0.45, c.y)], Stroke::new(sw, sky));
            p.line_segment([Pos2::new(c.x + r * 0.45, c.y), Pos2::new(c.x + r * 0.9, c.y)], Stroke::new(sw, sky));
            p.line_segment([Pos2::new(c.x, c.y - r * 0.9), Pos2::new(c.x, c.y - r * 0.45)], Stroke::new(sw, sky));
            p.line_segment([Pos2::new(c.x, c.y + r * 0.45), Pos2::new(c.x, c.y + r * 0.9)], Stroke::new(sw, sky));
        }
        UiIcon::Eye => {
            p.circle_stroke(c, r * 0.36, Stroke::new(sw, green));
            p.circle_filled(c, r * 0.16, green);
            p.line_segment([Pos2::new(c.x - r * 0.86, c.y), Pos2::new(c.x, c.y - r * 0.54)], Stroke::new(sw, green));
            p.line_segment([Pos2::new(c.x, c.y - r * 0.54), Pos2::new(c.x + r * 0.86, c.y)], Stroke::new(sw, green));
            p.line_segment([Pos2::new(c.x - r * 0.86, c.y), Pos2::new(c.x, c.y + r * 0.54)], Stroke::new(sw, green));
            p.line_segment([Pos2::new(c.x, c.y + r * 0.54), Pos2::new(c.x + r * 0.86, c.y)], Stroke::new(sw, green));
        }
        UiIcon::EyeBlocked => {
            p.circle_stroke(c, r * 0.72, Stroke::new(sw, red));
            p.line_segment(
                [Pos2::new(c.x - r * 0.50, c.y - r * 0.50), Pos2::new(c.x + r * 0.50, c.y + r * 0.50)],
                Stroke::new(sw * 1.15, red),
            );
        }
        UiIcon::Clock => {
            p.circle_stroke(c, r * 0.78, Stroke::new(sw, gold));
            p.line_segment([c, Pos2::new(c.x, c.y - r * 0.46)], Stroke::new(sw, gold));
            p.line_segment([c, Pos2::new(c.x + r * 0.38, c.y + r * 0.12)], Stroke::new(sw, gold));
        }
        UiIcon::Document => {
            let box_r = Rect::from_center_size(c, Vec2::new(r * 1.24, r * 1.56));
            p.rect_stroke(box_r, CornerRadius::same(2), Stroke::new(sw, ice), egui::StrokeKind::Inside);
            for dy in [-0.30, 0.0, 0.30] {
                p.line_segment(
                    [Pos2::new(c.x - r * 0.36, c.y + r * dy), Pos2::new(c.x + r * 0.36, c.y + r * dy)],
                    Stroke::new(sw * 0.85, ice),
                );
            }
        }
        UiIcon::Note => {
            p.line_segment(
                [Pos2::new(c.x - r * 0.60, c.y + r * 0.60), Pos2::new(c.x + r * 0.56, c.y - r * 0.56)],
                Stroke::new(sw * 1.25, gold),
            );
            p.line_segment(
                [Pos2::new(c.x - r * 0.72, c.y + r * 0.72), Pos2::new(c.x - r * 0.25, c.y + r * 0.72)],
                Stroke::new(sw, slate),
            );
        }
        UiIcon::Warning => {
            let tri = vec![
                Pos2::new(c.x, c.y - r * 0.78),
                Pos2::new(c.x + r * 0.82, c.y + r * 0.68),
                Pos2::new(c.x - r * 0.82, c.y + r * 0.68),
            ];
            p.add(Shape::closed_line(tri, Stroke::new(sw, amber)));
            p.line_segment([Pos2::new(c.x, c.y - r * 0.26), Pos2::new(c.x, c.y + r * 0.22)], Stroke::new(sw, amber));
            p.circle_filled(Pos2::new(c.x, c.y + r * 0.44), r * 0.11, amber);
        }
        UiIcon::SunRays | UiIcon::Midday | UiIcon::WeatherClear => {
            p.circle_filled(c, r * 0.40, gold);
            for i in 0..8 {
                let a = (i as f32) * std::f32::consts::FRAC_PI_4;
                p.line_segment(
                    [
                        Pos2::new(c.x + a.cos() * r * 0.56, c.y + a.sin() * r * 0.56),
                        Pos2::new(c.x + a.cos() * r * 0.88, c.y + a.sin() * r * 0.88),
                    ],
                    Stroke::new(sw, gold),
                );
            }
        }
        UiIcon::Cloud | UiIcon::WeatherOvercast => {
            paint_cloud_shape(p, Pos2::new(c.x, c.y + r * 0.10), r * 0.88, cloud_col);
        }
        UiIcon::Trail => {
            // Winding S-curve trail path with start & summit dots
            let pts = vec![
                Pos2::new(c.x - r * 0.68, c.y + r * 0.66),
                Pos2::new(c.x + r * 0.42, c.y + r * 0.28),
                Pos2::new(c.x - r * 0.42, c.y - r * 0.22),
                Pos2::new(c.x + r * 0.58, c.y - r * 0.64),
            ];
            p.add(Shape::line(pts, Stroke::new(sw * 1.15, gold)));
            p.circle_filled(Pos2::new(c.x - r * 0.68, c.y + r * 0.66), r * 0.18, sky);
            p.circle_filled(Pos2::new(c.x + r * 0.58, c.y - r * 0.64), r * 0.20, amber);
        }
        UiIcon::Moon => {
            // Clean crescent moon using dark mask overlay
            p.circle_filled(c, r * 0.68, ice);
            p.circle_filled(
                Pos2::new(c.x + r * 0.30, c.y - r * 0.20),
                r * 0.58,
                Color32::from_rgb(15, 23, 42),
            );
        }
        UiIcon::Sunrise => {
            let hy = c.y + r * 0.34;
            p.circle_filled(Pos2::new(c.x, hy - r * 0.08), r * 0.42, gold);
            // Mask lower half below horizon
            let mask = Rect::from_min_max(
                Pos2::new(c.x - r * 0.9, hy),
                Pos2::new(c.x + r * 0.9, c.y + r * 0.9),
            );
            p.rect_filled(mask, CornerRadius::ZERO, Color32::from_rgb(15, 23, 42));
            p.line_segment([Pos2::new(c.x - r * 0.86, hy), Pos2::new(c.x + r * 0.86, hy)], Stroke::new(sw, amber));
            // Up arrow ray
            p.line_segment([Pos2::new(c.x, c.y - r * 0.84), Pos2::new(c.x, c.y - r * 0.48)], Stroke::new(sw, gold));
            p.line_segment([Pos2::new(c.x - r * 0.55, c.y - r * 0.42), Pos2::new(c.x - r * 0.34, c.y - r * 0.24)], Stroke::new(sw, gold));
            p.line_segment([Pos2::new(c.x + r * 0.55, c.y - r * 0.42), Pos2::new(c.x + r * 0.34, c.y - r * 0.24)], Stroke::new(sw, gold));
        }
        UiIcon::Sunset => {
            let hy = c.y + r * 0.34;
            p.circle_filled(Pos2::new(c.x, hy - r * 0.04), r * 0.46, amber);
            let mask = Rect::from_min_max(
                Pos2::new(c.x - r * 0.9, hy),
                Pos2::new(c.x + r * 0.9, c.y + r * 0.9),
            );
            p.rect_filled(mask, CornerRadius::ZERO, Color32::from_rgb(15, 23, 42));
            p.line_segment([Pos2::new(c.x - r * 0.86, hy), Pos2::new(c.x + r * 0.86, hy)], Stroke::new(sw, gold));
            p.line_segment([Pos2::new(c.x - r * 0.52, c.y + r * 0.62), Pos2::new(c.x + r * 0.52, c.y + r * 0.62)], Stroke::new(sw * 0.9, amber));
        }
        UiIcon::WeatherPartly => {
            p.circle_filled(Pos2::new(c.x - r * 0.26, c.y - r * 0.28), r * 0.36, gold);
            paint_cloud_shape(p, Pos2::new(c.x + r * 0.14, c.y + r * 0.20), r * 0.72, cloud_col);
        }
        UiIcon::WeatherFog => {
            for (i, dy) in [-0.42, -0.06, 0.30, 0.64].iter().enumerate() {
                let x_off = if i % 2 == 0 { 0.0 } else { 0.14 };
                p.line_segment(
                    [
                        Pos2::new(c.x - r * (0.78 - x_off), c.y + r * dy),
                        Pos2::new(c.x + r * (0.78 - x_off * 0.5), c.y + r * dy),
                    ],
                    Stroke::new(sw * 1.05, slate),
                );
            }
        }
        UiIcon::WeatherRain => {
            paint_cloud_shape(p, Pos2::new(c.x, c.y - r * 0.16), r * 0.74, cloud_col);
            for dx in [-0.40, 0.0, 0.40] {
                p.line_segment(
                    [
                        Pos2::new(c.x + r * dx, c.y + r * 0.28),
                        Pos2::new(c.x + r * (dx - 0.14), c.y + r * 0.78),
                    ],
                    Stroke::new(sw, sky),
                );
            }
        }
        UiIcon::WeatherSnow => {
            paint_cloud_shape(p, Pos2::new(c.x, c.y - r * 0.18), r * 0.72, cloud_col);
            for (dx, dy) in [(-0.38, 0.42), (0.0, 0.64), (0.38, 0.42)] {
                p.circle_filled(Pos2::new(c.x + r * dx, c.y + r * dy), r * 0.14, ice);
            }
        }
        UiIcon::WeatherRainSnow => {
            paint_cloud_shape(p, Pos2::new(c.x, c.y - r * 0.18), r * 0.74, cloud_col);
            // Left rain streak, right snow flake dots
            p.line_segment(
                [Pos2::new(c.x - r * 0.28, c.y + r * 0.26), Pos2::new(c.x - r * 0.42, c.y + r * 0.78)],
                Stroke::new(sw, sky),
            );
            p.circle_filled(Pos2::new(c.x + r * 0.08, c.y + r * 0.56), r * 0.14, ice);
            p.circle_filled(Pos2::new(c.x + r * 0.44, c.y + r * 0.42), r * 0.13, ice);
        }
        UiIcon::WeatherStorm => {
            paint_cloud_shape(p, Pos2::new(c.x, c.y - r * 0.20), r * 0.72, slate);
            let bolt = vec![
                Pos2::new(c.x + r * 0.08, c.y + r * 0.14),
                Pos2::new(c.x - r * 0.18, c.y + r * 0.48),
                Pos2::new(c.x + r * 0.06, c.y + r * 0.48),
                Pos2::new(c.x - r * 0.14, c.y + r * 0.88),
            ];
            p.add(Shape::line(bolt, Stroke::new(sw * 1.1, gold)));
        }
        UiIcon::WeatherWind => {
            for (dy, len) in [(-0.32, 0.78), (0.04, 0.90), (0.40, 0.62)] {
                p.line_segment(
                    [Pos2::new(c.x - r * 0.76, c.y + r * dy), Pos2::new(c.x + r * len, c.y + r * dy)],
                    Stroke::new(sw, ice),
                );
            }
        }
        UiIcon::WeatherFreeze => {
            for i in 0..3 {
                let a = (i as f32) * std::f32::consts::PI / 3.0;
                p.line_segment(
                    [
                        Pos2::new(c.x - a.cos() * r * 0.75, c.y - a.sin() * r * 0.75),
                        Pos2::new(c.x + a.cos() * r * 0.75, c.y + a.sin() * r * 0.75),
                    ],
                    Stroke::new(sw, ice),
                );
            }
        }
        UiIcon::WeatherFire => {
            let flame = vec![
                Pos2::new(c.x, c.y - r * 0.84),
                Pos2::new(c.x + r * 0.56, c.y + r * 0.16),
                Pos2::new(c.x, c.y + r * 0.80),
                Pos2::new(c.x - r * 0.56, c.y + r * 0.16),
            ];
            p.add(Shape::convex_polygon(flame, amber, Stroke::NONE));
            p.circle_filled(Pos2::new(c.x, c.y + r * 0.24), r * 0.28, gold);
        }
        UiIcon::Drop => {
            let tri = vec![
                Pos2::new(c.x, c.y - r * 0.74),
                Pos2::new(c.x + r * 0.48, c.y + r * 0.18),
                Pos2::new(c.x - r * 0.48, c.y + r * 0.18),
            ];
            p.add(Shape::convex_polygon(tri, sky, Stroke::NONE));
            p.circle_filled(Pos2::new(c.x, c.y + r * 0.24), r * 0.48, sky);
        }
        UiIcon::Sparkle => {
            // Crisp 4-point golden gem/star icon
            let v_diamond = vec![
                Pos2::new(c.x, c.y - r * 0.88),
                Pos2::new(c.x + r * 0.24, c.y),
                Pos2::new(c.x, c.y + r * 0.88),
                Pos2::new(c.x - r * 0.24, c.y),
            ];
            let h_diamond = vec![
                Pos2::new(c.x - r * 0.88, c.y),
                Pos2::new(c.x, c.y - r * 0.24),
                Pos2::new(c.x + r * 0.88, c.y),
                Pos2::new(c.x, c.y + r * 0.24),
            ];
            p.add(Shape::convex_polygon(v_diamond, gold, Stroke::NONE));
            p.add(Shape::convex_polygon(h_diamond, gold, Stroke::NONE));
            p.circle_filled(c, r * 0.22, Color32::from_rgb(254, 249, 195));
        }
    }
}

fn paint_cloud_shape(p: &egui::Painter, center: Pos2, r: f32, col: Color32) {
    p.circle_filled(Pos2::new(center.x - r * 0.36, center.y + r * 0.14), r * 0.36, col);
    p.circle_filled(Pos2::new(center.x + r * 0.34, center.y + r * 0.16), r * 0.34, col);
    p.circle_filled(Pos2::new(center.x - r * 0.02, center.y - r * 0.08), r * 0.44, col);
    let base = Rect::from_min_max(
        Pos2::new(center.x - r * 0.38, center.y + r * 0.10),
        Pos2::new(center.x + r * 0.36, center.y + r * 0.50),
    );
    p.rect_filled(base, CornerRadius::ZERO, col);
}
