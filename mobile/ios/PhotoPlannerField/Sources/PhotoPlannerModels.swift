import CoreLocation
import Foundation
import SwiftUI

// MARK: - Photographic Light Archetypes (100% parity with pp_weather::LightArchetypeId)

public enum LightArchetypeId: String, Codable, CaseIterable, Identifiable, Sendable {
    case filteredGold = "filtered_gold"
    case clearingStorm = "clearing_storm"
    case atmosphericDiffusion = "atmospheric_diffusion"
    case highThinVeil = "high_thin_veil"
    case giantSoftbox = "giant_softbox"
    case blueHour = "blue_hour"
    case harshSun = "harsh_sun"

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .filteredGold: return "Filtered Gold"
        case .clearingStorm: return "Clearing Storm"
        case .atmosphericDiffusion: return "Atmospheric Diffusion"
        case .highThinVeil: return "High Thin Veil"
        case .giantSoftbox: return "Giant Softbox"
        case .blueHour: return "Blue Hour"
        case .harshSun: return "Harsh Sun"
        }
    }

    public var shortLabel: String {
        switch self {
        case .filteredGold: return "Gold"
        case .clearingStorm: return "Storm"
        case .atmosphericDiffusion: return "Mist"
        case .highThinVeil: return "Veil"
        case .giantSoftbox: return "Softbox"
        case .blueHour: return "Blue Hr"
        case .harshSun: return "Harsh"
        }
    }

    public var sfSymbol: String {
        switch self {
        case .filteredGold: return "sun.horizon.fill"
        case .clearingStorm: return "cloud.sun.bolt.fill"
        case .atmosphericDiffusion: return "cloud.fog.fill"
        case .highThinVeil: return "sun.haze.fill"
        case .giantSoftbox: return "cloud.fill"
        case .blueHour: return "moon.stars.fill"
        case .harshSun: return "sun.max.fill"
        }
    }

    public var tintColor: Color {
        switch self {
        case .filteredGold: return Color(red: 1.0, green: 0.72, blue: 0.24)
        case .clearingStorm: return Color(red: 1.0, green: 0.48, blue: 0.28)
        case .atmosphericDiffusion: return Color(red: 0.45, green: 0.85, blue: 0.92)
        case .highThinVeil: return Color(red: 0.98, green: 0.84, blue: 0.56)
        case .giantSoftbox: return Color(red: 0.62, green: 0.78, blue: 0.72)
        case .blueHour: return Color(red: 0.46, green: 0.58, blue: 1.0)
        case .harshSun: return Color(red: 0.95, green: 0.92, blue: 0.78)
        }
    }

    public var defaultTip: String {
        switch self {
        case .filteredGold:
            return "Shoot cross-lit 90° to the sun for sculptural granite texture and warm alpenglow."
        case .clearingStorm:
            return "Use a 70–200mm telephoto to compress cloud-break spotlights against dark storm walls."
        case .atmosphericDiffusion:
            return "Climb above the fog lid for layered ridge separation and glowing valley mist."
        case .highThinVeil:
            return "Translucent cirrus softens highlights — expose for sky color and pull gentle shadow detail."
        case .giantSoftbox:
            return "Skip wide horizons; focus on intimate canyons, waterfalls, and foliage with a polarizer."
        case .blueHour:
            return "Bracket 15–35 min after sunset for velvet cobalt skies balanced with warm dusk horizon."
        case .harshSun:
            return "Wait for golden hour or pivot to high-contrast B&W geometry and deep canyon shade."
        }
    }
}

// MARK: - Mac Desktop Sync Models

public struct SyncedTripStop: Codable, Identifiable, Hashable, Sendable {
    public let id: String
    public let name: String
    public let region: String
    public let lat: Double
    public let lon: Double
    public let elev_m: Double

    public var coordinate: CLLocationCoordinate2D {
        CLLocationCoordinate2D(latitude: lat, longitude: lon)
    }

    public var elevationFeet: Int {
        Int((elev_m * 3.28084).rounded())
    }
}

public struct SyncedSavedShot: Codable, Identifiable, Hashable, Sendable {
    public let id: String
    public let name: String
    public let location_name: String
    public let date_str: String
    public let local_hour: Double
    public let origin_lat: Double
    public let origin_lon: Double
    public let target_lat: Double
    public let target_lon: Double
    public let focal_mm: Double

    public var originCoordinate: CLLocationCoordinate2D {
        CLLocationCoordinate2D(latitude: origin_lat, longitude: origin_lon)
    }

    public var targetCoordinate: CLLocationCoordinate2D {
        CLLocationCoordinate2D(latitude: target_lat, longitude: target_lon)
    }
}

public struct DesktopSyncPayload: Codable, Sendable {
    public let trip_stops: [SyncedTripStop]
    public let saved_shots: [SyncedSavedShot]
}

// MARK: - Forecast Brief Models (/v1/forecast?compact=1)

public struct ModelVote: Codable, Identifiable, Hashable, Sendable {
    public var id: String { model }
    public let model: String
    public let score: Int

    public init(model: String, score: Int) {
        self.model = model
        self.score = score
    }

    /// Decodes Rust's serialized `Vec<(String, u8)>` tuple array `["HRRR", 78]`.
    public init(from decoder: Decoder) throws {
        var container = try decoder.unkeyedContainer()
        self.model = try container.decode(String.self)
        self.score = try container.decode(Int.self)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.unkeyedContainer()
        try container.encode(model)
        try container.encode(score)
    }
}

public struct FieldForecastBrief: Codable, Sendable {
    public struct ArchetypeProbability: Codable, Identifiable, Hashable, Sendable {
        public let id: LightArchetypeId
        public let prob_pct: Int
    }

    public struct LightArchetypeProfile: Codable, Sendable {
        public let dominant: LightArchetypeId
        public let dominant_prob_pct: Int
        public let viable: [LightArchetypeId]?
        public let ranked: [ArchetypeProbability]
        public let field_tip: String?
        public let in_terrain_shadow: Bool?
    }

    public struct WhyThisScore: Codable, Sendable {
        public let horizon_gate_pct: Int
        public let cloud_canvas_pct: Int
        public let clarity_pct: Int
        public let primary_driver: String
        public let model_votes: [ModelVote]
        public let smoke_badge: String?
    }

    public struct BimodalSplit: Codable, Sendable {
        public let high_regime_prob_pct: Int
        public let high_regime_trans_pct: Double
        public let low_regime_prob_pct: Int
        public let low_regime_trans_pct: Double
        public let headline: String
    }

    public struct Verdict: Codable, Sendable {
        public let icon: String?
        public let headline: String
        public let brief_line: String
        public let conditions_pill: String
        public let swing_warning: String?
        public let light_p10_pct: Double?
        public let light_p50_pct: Double?
        public let light_p90_pct: Double?
        public let light_quality_score: Int
        public let light_quality_grade: String?
        public let light_quality_summary: String?
        public let diffuse_fraction_pct: Double?
        public let bimodal_split: BimodalSplit?
        public let why_score: WhyThisScore?
        public let light_archetypes: LightArchetypeProfile?
    }

    public struct Orographic: Codable, Sendable {
        public let regime: String?
        public let vertical_vel_ms: Double?
        public let upwind_barrier_m: Double?
        public let froude_number: Double?
        public let low_cloud_delta_pct: Double?
        public let mid_cloud_delta_pct: Double?
        public let high_cloud_delta_pct: Double?
        public let gate_boost_pct: Double?
        public let summary: String?
    }

    public struct SurfacePoint: Codable, Sendable {
        public let time_iso: String?
        public let temp_c: Double
        public let rh_pct: Double
        public let cloud_total_pct: Double
        public let cloud_low_pct: Double
        public let cloud_mid_pct: Double
        public let cloud_high_pct: Double
        public let precip_prob_pct: Double
        public let wind_speed_kmh: Double
        public let wind_gust_kmh: Double
        public let wind_dir_deg: Double
        public let visibility_m: Double
    }

    public let lat: Double?
    public let lon: Double?
    public let date_str: String?
    public let local_hour: Int?
    public let utc_offset_seconds: Int?
    public let sun_azimuth_deg: Double
    public let sun_elevation_deg: Double
    public let terrain_horizon_ring_deg: [Double]?
    public let hourly_gate_trans_pct: [Double]?
    public let hourly_sunrise_gate_trans_pct: [Double]?
    public let hourly_sunset_gate_trans_pct: [Double]?
    public let surface: SurfacePoint?
    public let orographic_adjustment: Orographic?
    public let verdict: Verdict
}

// MARK: - 3D Vantages & Subject Light Script (/v1/vantages)

public struct LightScriptMoment: Codable, Identifiable, Hashable, Sendable {
    public var id: String { "\(label)_\(String(format: "%.2f", local_hour))" }
    public let label: String
    public let local_hour: Double
    public let solar_el_deg: Double
    public let raking_pct: Int
    public let lit_face_pct: Int
    public let detail: String
    public let rgb: [Int]

    public var swatchColor: Color {
        guard rgb.count == 3 else { return .yellow }
        return Color(
            red: Double(rgb[0]) / 255.0,
            green: Double(rgb[1]) / 255.0,
            blue: Double(rgb[2]) / 255.0
        )
    }
}

public struct SubjectLightScript: Codable, Sendable {
    public let date_str: String
    public let first_light_h: Double?
    public let morning_raking_peak_h: Double?
    public let morning_raking_pct: Int
    public let afternoon_raking_peak_h: Double?
    public let afternoon_raking_pct: Int
    public let last_direct_light_h: Double?
    public let post_cutoff_alpenglow_h: Double?
    public let east_ridge_el_deg: Double
    public let west_ridge_el_deg: Double
    public let summary: String
    public let moments: [LightScriptMoment]
}

public struct VantagesResponse: Codable, Sendable {
    public struct Vantage: Codable, Identifiable, Hashable, Sendable {
        public var id: String { "\(rank)_\(label)_\(String(format: "%.4f", lat))_\(String(format: "%.4f", lon))" }
        public let rank: Int
        public let label: String
        public let lat: Double
        public let lon: Double
        public let elev_m: Double
        public let slope_deg: Double?
        public let prominence_m: Double?
        public let dist_to_subject_mi: Double
        public let bearing_from_subject_deg: Double?
        public let recommended_focal_mm: Int
        public let raking_light_pct: Int?
        public let lit_face_pct: Int?
        public let fog_clearance_ft: Int?
        public let score: Int
        public let matched_archetype: LightArchetypeId?
        public let light_angle_label: String
        public let reason: String

        public var coordinate: CLLocationCoordinate2D {
            CLLocationCoordinate2D(latitude: lat, longitude: lon)
        }
    }

    public let target_lat: Double
    public let target_lon: Double
    public let target_elev_m: Double
    public let date_str: String
    public let local_hour: Int
    public let matched_archetype: LightArchetypeId?
    public let horizon_ring_max_deg: Double?
    public let horizon_ring_deg: [Double]?
    public let light_script: SubjectLightScript?
    public let vantages: [Vantage]
}

// MARK: - 7-Day Trip Matrix (/v1/trip-matrix)

public struct TripMatrixResponse: Codable, Sendable {
    public struct Row: Codable, Identifiable, Hashable, Sendable {
        public var id: String { "\(stop_name)_\(date_str)_\(phase)" }
        public let stop_name: String
        public let lat: Double
        public let lon: Double
        public let date_str: String
        public let phase: String
        public let score: Int
        public let dominant_archetype: LightArchetypeId?
        public let dominant_archetype_pct: Int?
        public let headline: String
        public let ics_url: String?

        public var isSunrise: Bool {
            phase.lowercased().contains("sunrise")
        }
    }

    public struct Alert: Codable, Identifiable, Hashable, Sendable {
        public var id: String { "\(stop_name)_\(date_str)_\(phase)_\(score)" }
        public let priority: String
        public let title: String
        public let detail: String
        public let stop_name: String
        public let date_str: String
        public let phase: String
        public let score: Int
        public let ics_url: String?
    }

    public let target_archetype: LightArchetypeId?
    public let min_alert_score: Int?
    public let best_windows: [Row]
    public let alerts: [Alert]?
    public let total_evaluated: Int
}

// MARK: - Geocode & Field Reports

public struct PlaceSearchResult: Codable, Identifiable, Hashable, Sendable {
    public var id: String { "\(name)_\(String(format: "%.4f", lat))_\(String(format: "%.4f", lon))" }
    public let name: String
    public let admin1: String
    public let country: String
    public let lat: Double
    public let lon: Double
    public let elevation_m: Double
    public let kind: String?
    public let source: String?

    public var regionLabel: String {
        [admin1, country].filter { !$0.isEmpty && $0 != "United States" }.joined(separator: ", ")
    }

    public var kindBadge: String {
        switch kind ?? "place" {
        case "trailhead": return "Trailhead"
        case "parking": return "Parking"
        case "overlook": return "Overlook"
        case "peak": return "Peak"
        case "trail": return "Trail"
        case "park": return "Park"
        default: return "Spot"
        }
    }

    public var kindSymbol: String {
        switch kind ?? "place" {
        case "trailhead": return "figure.hiking"
        case "parking": return "parkingsign.circle.fill"
        case "overlook": return "binoculars.fill"
        case "peak": return "mountain.2.fill"
        case "trail": return "point.topleft.down.curvedto.point.bottomright.up"
        default: return "mappin.circle.fill"
        }
    }

    public var kindColor: Color {
        switch kind ?? "place" {
        case "trailhead", "parking": return .green
        case "overlook": return .cyan
        case "peak": return .yellow
        case "trail": return .mint
        default: return .secondary
        }
    }
}

public struct FieldReportPayload: Encodable, Sendable {
    public let spot_name: String
    public let lat: Double
    public let lon: Double
    public let date_str: String
    public let outcome: String
    public let crowd: String
}

public struct FieldReportSummary: Codable, Sendable {
    public let total_reports: Int
    public let epic_count: Int
    public let partial_count: Int
    public let bust_count: Int
    public let dominant_crowd: String
}

// MARK: - Server Health, Trails, Trailheads, Live Webcams, Astro & Regional Light Hunt

public struct ServerHealthResponse: Codable, Sendable {
    public let status: String
    public let version: String
    public let uptime_secs: Int
    public let cached_forecasts: Int
    public let cached_hunts: Int
    public let cached_trails: Int
    public let upstream_calls_saved: Int
    public let prewarmed_corridors: Int
}

public struct TrailheadPoi: Codable, Identifiable, Hashable, Sendable {
    public let id: String
    public let name: String
    public let kind: String
    public let lat: Double
    public let lon: Double
    public let elevation_m: Double
    public let source: String
    public let parking_available: Bool
    public let nearest_trail_name: String?
    public let nearest_trail_miles: Double?
    public let nearest_trail_gain_ft: Double?
    public let estimated_hike_minutes: Int?

    public var coordinate: CLLocationCoordinate2D {
        CLLocationCoordinate2D(latitude: lat, longitude: lon)
    }

    public var elevationFeet: Int { Int((elevation_m * 3.28084).rounded()) }
}

public struct TrailRouteRecord: Codable, Identifiable, Hashable, Sendable {
    public let id: Int64
    public let name: String
    public let route_type: String
    public let trailhead_id: String
    public let trailhead_name: String
    public let trailhead_lat: Double
    public let trailhead_lon: Double
    public let distance_miles: Double
    public let elevation_gain_feet: Double
    /// `[[lon, lat], ...]` matching Rust `pp_trails::TrailRouteRecord`
    public let geometry: [[Double]]
    public let landmarks: [String]
    public let trailhead_verified: Bool?
    public let parking_lat: Double?
    public let parking_lon: Double?
    public let estimated_hike_minutes: Int?

    public var coordinates: [CLLocationCoordinate2D] {
        geometry.compactMap { pair in
            guard pair.count >= 2 else { return nil }
            return CLLocationCoordinate2D(latitude: pair[1], longitude: pair[0])
        }
    }

    public var trailheadCoordinate: CLLocationCoordinate2D {
        CLLocationCoordinate2D(latitude: trailhead_lat, longitude: trailhead_lon)
    }

    public var parkingCoordinate: CLLocationCoordinate2D {
        if let pLat = parking_lat, let pLon = parking_lon {
            return CLLocationCoordinate2D(latitude: pLat, longitude: pLon)
        }
        return trailheadCoordinate
    }

    public var hikeMinutes: Int {
        if let est = estimated_hike_minutes, est > 0 { return est }
        let fallback = (distance_miles * 20.0) + (elevation_gain_feet / 100.0) * 3.0
        return max(10, Int(fallback.rounded()))
    }
}

public struct WebcamCandidate: Codable, Identifiable, Hashable, Sendable {
    public let source: String
    public let id: String
    public let name: String
    public let lat: Double
    public let lon: Double
    public let elevation_m: Double
    public let distance_km: Double
    public let azimuth_deg: Double?
    public let pitch_deg: Double?
    public let fov_deg: Double?
    public let image_url: String

    public var distanceMiles: Double { distance_km * 0.621371 }
    public var elevationFeet: Int { Int((elevation_m * 3.28084).rounded()) }
}

public struct AstroCalendarReport: Codable, Sendable {
    public struct AstroNightSummary: Codable, Sendable {
        public let date: String
        public let moon_phase_name: String
        public let moon_illumination_pct: Double
        public let moon_phase_angle_deg: Double
        public let moon_distance_km: Double
        public let astronomical_dusk_local: String
        public let astronomical_dawn_local: String
        public let flat_moonrise_local: String?
        public let flat_moonset_local: String?
        public let terrain_moonrise_local: String?
        public let terrain_moonset_local: String?
        public let terrain_moonset_lead_minutes: Int?
        public let terrain_moonrise_lag_minutes: Int?
        public let shadowed_dark_sky_window_local: String?
        public let shadowed_dark_sky_duration_minutes: Int
        public let galactic_core_visible: Bool
        public let galactic_core_window_local: String?
        public let galactic_core_peak_local: String?
        public let galactic_core_peak_az_deg: Double
    }

    public struct AnnualAlignment: Codable, Identifiable, Hashable, Sendable {
        public var id: String { "\(date_str)_\(phase)_\(peak_local_time)" }
        public let date_str: String
        public let phase: String
        public let peak_local_time: String
        public let sun_azimuth_deg: Double
        public let sun_elevation_deg: Double
        public let notch_azimuth_deg: Double
        public let depth_below_walls_deg: Double
    }

    public let year: Int
    public let date_str: String
    public let astro_night: AstroNightSummary
    public let notches_detected: Int
    public let annual_alignments: [AnnualAlignment]
}

public struct RegionalHuntReport: Codable, Sendable {
    public struct Spot: Codable, Identifiable, Hashable, Sendable {
        public let id: String
        public let name: String
        public let state: String
        public let lat: Double
        public let lon: Double
        public let elev_m: Double
        public let distance_miles: Double
        public let score: Double
        public let phenomenon: String
        public let weather_icon: String
        public let temp_f: Double
        public let cloud_pct: Double
        public let precip_prob_pct: Double
        public let wind_mph: Double
        public let causal_note: String
        public let target_hour_local: Int
        public let signature_hike_name: String?
        public let signature_hike_rt_mi: Double?
        public let signature_gain_ft: Int?
        public let corridor_gate_open_pct: Double?
        public let active_alert: String?
        public let dominant_archetype: LightArchetypeId?
        public let dominant_archetype_pct: Int?

        public var scoreInt: Int { Int(score.rounded()) }
    }

    public let date_str: String
    public let phase: String
    public let scope_label: String
    public let fetch_ms: Int
    public let target_archetype: LightArchetypeId?
    public let spots: [Spot]
}

// MARK: - Offline / First-Launch Preview Fixtures

public enum FieldSampleData {
    public static let defaultStops: [SyncedTripStop] = [
        SyncedTripStop(id: "hd", name: "Half Dome", region: "Yosemite, CA", lat: 37.7459, lon: -119.5332, elev_m: 2694),
        SyncedTripStop(id: "mh", name: "Marin Headlands", region: "San Francisco, CA", lat: 37.8266, lon: -122.4995, elev_m: 281),
        SyncedTripStop(id: "gt", name: "Grand Teton", region: "Jackson Hole, WY", lat: 43.7412, lon: -110.8024, elev_m: 4199),
        SyncedTripStop(id: "mr", name: "Mt. Rainier", region: "Washington", lat: 46.8523, lon: -121.7603, elev_m: 4392),
    ]

    public static func sampleHorizonRing(baseDeg: Double = 4.5, peakEast: Double = 7.2, peakWest: Double = 8.4) -> [Double] {
        (0..<360).map { az in
            let rad = Double(az) * .pi / 180.0
            let ridge1 = sin(rad * 2.0 + 0.5) * 2.1 + cos(rad * 3.0 - 0.8) * 1.4
            let eastBump = exp(-pow(Double(az - 102) / 26.0, 2.0)) * (peakEast - baseDeg)
            let westBump = exp(-pow(Double(az - 254) / 28.0, 2.0)) * (peakWest - baseDeg)
            return max(0.5, baseDeg + ridge1 * 0.6 + eastBump + westBump)
        }
    }

    public static func sampleBrief(for stop: SyncedTripStop, dateStr: String) -> FieldForecastBrief {
        let nowPos = SolarMath.solarPosition(lat: stop.lat, lon: stop.lon, date: Date())
        let gateHourly: [Double] = [
            48, 50, 52, 55, 58, 66, 78, 84, 76, 68, 60, 56,
            54, 58, 64, 74, 86, 91, 82, 64, 54, 50, 48, 46
        ]
        return FieldForecastBrief(
            lat: stop.lat,
            lon: stop.lon,
            date_str: dateStr,
            local_hour: Calendar.current.component(.hour, from: Date()),
            utc_offset_seconds: Int((stop.lon / 15.0).rounded()) * 3600,
            sun_azimuth_deg: nowPos.azimuthDeg,
            sun_elevation_deg: nowPos.elevationDeg,
            terrain_horizon_ring_deg: sampleHorizonRing(),
            hourly_gate_trans_pct: gateHourly,
            hourly_sunrise_gate_trans_pct: gateHourly,
            hourly_sunset_gate_trans_pct: gateHourly,
            surface: FieldForecastBrief.SurfacePoint(
                time_iso: "\(dateStr)T17:00",
                temp_c: 5.2,
                rh_pct: 58.0,
                cloud_total_pct: 42.0,
                cloud_low_pct: 12.0,
                cloud_mid_pct: 24.0,
                cloud_high_pct: 48.0,
                precip_prob_pct: 12.0,
                wind_speed_kmh: 14.0,
                wind_gust_kmh: 24.0,
                wind_dir_deg: 265.0,
                visibility_m: 38000.0
            ),
            orographic_adjustment: FieldForecastBrief.Orographic(
                regime: "StandingLenticularWave",
                vertical_vel_ms: 0.42,
                upwind_barrier_m: 410.0,
                froude_number: 1.18,
                low_cloud_delta_pct: -6.0,
                mid_cloud_delta_pct: 8.0,
                high_cloud_delta_pct: 10.0,
                gate_boost_pct: 9.0,
                summary: "Standing lenticular wave canvas (Fr 1.18) with dry leeward horizon gap (+9% gate)"
            ),
            verdict: FieldForecastBrief.Verdict(
                icon: "🌅",
                headline: "Sculpted Alpenglow Window",
                brief_line: "Open western horizon gate (86%) + high cirrus canvas yields glowing raking light before ridge cutoff.",
                conditions_pill: "☁ 42% · 41°F · 9 mph W",
                swing_warning: nil,
                light_p10_pct: 64.0,
                light_p50_pct: 84.0,
                light_p90_pct: 93.0,
                light_quality_score: 86,
                light_quality_grade: "Spectacular",
                light_quality_summary: "Wide clear western horizon lets low-angle beam ignite elevated mid/high wave clouds.",
                diffuse_fraction_pct: 28.0,
                bimodal_split: nil,
                why_score: FieldForecastBrief.WhyThisScore(
                    horizon_gate_pct: 86,
                    cloud_canvas_pct: 82,
                    clarity_pct: 91,
                    primary_driver: "Open 70 km sunset corridor illuminating sculpted high cirrus & lenticular canvas",
                    model_votes: [
                        ModelVote(model: "HRRR", score: 89),
                        ModelVote(model: "ECMWF", score: 85),
                        ModelVote(model: "GFS", score: 82),
                        ModelVote(model: "ICON", score: 84),
                    ],
                    smoke_badge: nil
                ),
                light_archetypes: FieldForecastBrief.LightArchetypeProfile(
                    dominant: .filteredGold,
                    dominant_prob_pct: 62,
                    viable: [.filteredGold, .clearingStorm],
                    ranked: [
                        .init(id: .filteredGold, prob_pct: 62),
                        .init(id: .clearingStorm, prob_pct: 21),
                        .init(id: .highThinVeil, prob_pct: 10),
                        .init(id: .blueHour, prob_pct: 5),
                        .init(id: .atmosphericDiffusion, prob_pct: 2),
                    ],
                    field_tip: "Position 90° cross-lit on the western rim 25 min before ridge cutoff; stay 18 min past sunset for crimson high-cloud burn.",
                    in_terrain_shadow: false
                )
            )
        )
    }

    public static func sampleVantages(for stop: SyncedTripStop, dateStr: String) -> VantagesResponse {
        let script = SubjectLightScript(
            date_str: dateStr,
            first_light_h: 7.25,
            morning_raking_peak_h: 7.75,
            morning_raking_pct: 84,
            afternoon_raking_peak_h: 16.45,
            afternoon_raking_pct: 92,
            last_direct_light_h: 16.92,
            post_cutoff_alpenglow_h: 17.18,
            east_ridge_el_deg: 6.4,
            west_ridge_el_deg: 5.8,
            summary: "Direct sun clears E ridge at 7:15 AM; peak 92% raking gold at 4:27 PM before 4:55 PM ridge cutoff.",
            moments: [
                LightScriptMoment(label: "First Direct Light", local_hour: 7.25, solar_el_deg: 6.5, raking_pct: 74, lit_face_pct: 62, detail: "Sun clears eastern ridge (+6.4°)", rgb: [255, 196, 118]),
                LightScriptMoment(label: "Morning Raking Peak", local_hour: 7.75, solar_el_deg: 11.4, raking_pct: 84, lit_face_pct: 82, detail: "Crisp cross-lighting across face", rgb: [255, 224, 152]),
                LightScriptMoment(label: "Midday Overhead", local_hour: 12.30, solar_el_deg: 29.1, raking_pct: 28, lit_face_pct: 94, detail: "High sun — scout compositions", rgb: [190, 212, 232]),
                LightScriptMoment(label: "Afternoon Raking Peak", local_hour: 16.45, solar_el_deg: 9.2, raking_pct: 92, lit_face_pct: 88, detail: "Prime golden grazing beam", rgb: [255, 168, 72]),
                LightScriptMoment(label: "Ridge Shadow Cutoff", local_hour: 16.92, solar_el_deg: 5.8, raking_pct: 86, lit_face_pct: 36, detail: "Direct sun clips western ridge", rgb: [255, 114, 72]),
                LightScriptMoment(label: "Alpenglow & Blue Hr", local_hour: 17.18, solar_el_deg: 1.4, raking_pct: 48, lit_face_pct: 12, detail: "Sky canvas glows crimson overhead", rgb: [164, 116, 255]),
            ]
        )

        let v1 = SolarMath.destinationPoint(from: stop.coordinate, bearingDeg: 242, distanceKm: 3.6)
        let v2 = SolarMath.destinationPoint(from: stop.coordinate, bearingDeg: 284, distanceKm: 2.1)
        let v3 = SolarMath.destinationPoint(from: stop.coordinate, bearingDeg: 198, distanceKm: 5.2)

        return VantagesResponse(
            target_lat: stop.lat,
            target_lon: stop.lon,
            target_elev_m: stop.elev_m,
            date_str: dateStr,
            local_hour: 16,
            matched_archetype: .filteredGold,
            horizon_ring_max_deg: 8.4,
            horizon_ring_deg: sampleHorizonRing(),
            light_script: script,
            vantages: [
                VantagesResponse.Vantage(
                    rank: 1,
                    label: "SW Granite Overlook",
                    lat: v1.latitude,
                    lon: v1.longitude,
                    elev_m: stop.elev_m - 480,
                    slope_deg: 12.0,
                    prominence_m: 62.0,
                    dist_to_subject_mi: 2.2,
                    bearing_from_subject_deg: 242.0,
                    recommended_focal_mm: 70,
                    raking_light_pct: 92,
                    lit_face_pct: 88,
                    fog_clearance_ft: 440,
                    score: 91,
                    matched_archetype: .filteredGold,
                    light_angle_label: "90° Raking Sidelight",
                    reason: "92% grazing 3D sidelight across subject face (2.2 mi) · +440 ft above valley mist"
                ),
                VantagesResponse.Vantage(
                    rank: 2,
                    label: "WNW Ridge Spur",
                    lat: v2.latitude,
                    lon: v2.longitude,
                    elev_m: stop.elev_m - 620,
                    slope_deg: 16.0,
                    prominence_m: 44.0,
                    dist_to_subject_mi: 1.3,
                    bearing_from_subject_deg: 284.0,
                    recommended_focal_mm: 35,
                    raking_light_pct: 84,
                    lit_face_pct: 79,
                    fog_clearance_ft: 290,
                    score: 85,
                    matched_archetype: .filteredGold,
                    light_angle_label: "Cross-Lit Relief",
                    reason: "Dramatic foreground framing at 35mm with clean sightline (1.3 mi)"
                ),
                VantagesResponse.Vantage(
                    rank: 3,
                    label: "South Valley Panorama",
                    lat: v3.latitude,
                    lon: v3.longitude,
                    elev_m: stop.elev_m - 920,
                    slope_deg: 8.0,
                    prominence_m: 28.0,
                    dist_to_subject_mi: 3.2,
                    bearing_from_subject_deg: 198.0,
                    recommended_focal_mm: 135,
                    raking_light_pct: 78,
                    lit_face_pct: 84,
                    fog_clearance_ft: nil,
                    score: 79,
                    matched_archetype: .filteredGold,
                    light_angle_label: "Telephoto Alpenglow",
                    reason: "Clean 135mm compression for summit alpenglow and lenticular wave canvas"
                ),
            ]
        )
    }

    public static func sampleTripMatrix(stops: [SyncedTripStop], dateStr: String) -> TripMatrixResponse {
        let primary = stops.first ?? defaultStops[0]
        let second = stops.count > 1 ? stops[1] : defaultStops[1]
        let third = stops.count > 2 ? stops[2] : defaultStops[2]
        let rows: [TripMatrixResponse.Row] = [
            .init(stop_name: primary.name, lat: primary.lat, lon: primary.lon, date_str: dateStr, phase: "Sunset", score: 89, dominant_archetype: .filteredGold, dominant_archetype_pct: 64, headline: "Open western gate + sculpted cirrus alpenglow", ics_url: nil),
            .init(stop_name: second.name, lat: second.lat, lon: second.lon, date_str: dateStr, phase: "Sunrise", score: 84, dominant_archetype: .atmosphericDiffusion, dominant_archetype_pct: 71, headline: "Coastal cloud sea +280 ft below ridge overlook", ics_url: nil),
            .init(stop_name: third.name, lat: third.lat, lon: third.lon, date_str: dateStr, phase: "Sunrise", score: 81, dominant_archetype: .clearingStorm, dominant_archetype_pct: 58, headline: "Post-frontal god beams sweeping eastern face", ics_url: nil),
            .init(stop_name: primary.name, lat: primary.lat, lon: primary.lon, date_str: dateStr, phase: "Sunrise", score: 74, dominant_archetype: .highThinVeil, dominant_archetype_pct: 52, headline: "Soft high-cirrus pastel dawn scrim", ics_url: nil),
        ]
        let alerts: [TripMatrixResponse.Alert] = [
            .init(priority: "HIGH", title: "\(dateStr) Sunset @ \(primary.name) — Filtered Gold (64%)", detail: "89/100 · Open western gate + sculpted cirrus alpenglow", stop_name: primary.name, date_str: dateStr, phase: "Sunset", score: 89, ics_url: nil),
            .init(priority: "HIGH", title: "\(dateStr) Sunrise @ \(second.name) — Atmospheric Diffusion (71%)", detail: "84/100 · Coastal cloud sea below ridge", stop_name: second.name, date_str: dateStr, phase: "Sunrise", score: 84, ics_url: nil),
        ]
        return TripMatrixResponse(
            target_archetype: nil,
            min_alert_score: 72,
            best_windows: rows,
            alerts: alerts,
            total_evaluated: rows.count * 3
        )
    }

    public static func sampleTrails(for stop: SyncedTripStop) -> [TrailRouteRecord] {
        let p0 = SolarMath.destinationPoint(from: stop.coordinate, bearingDeg: 245, distanceKm: 4.1)
        let p1 = SolarMath.destinationPoint(from: stop.coordinate, bearingDeg: 242, distanceKm: 3.3)
        let p2 = SolarMath.destinationPoint(from: stop.coordinate, bearingDeg: 238, distanceKm: 2.6)
        let p3 = SolarMath.destinationPoint(from: stop.coordinate, bearingDeg: 242, distanceKm: 2.1)
        return [
            TrailRouteRecord(
                id: 1001,
                name: "\(stop.name) Rim Overlook Trail",
                route_type: "Out & Back",
                trailhead_id: "th_1",
                trailhead_name: "Glacier Rim Trailhead Parking",
                trailhead_lat: p0.latitude,
                trailhead_lon: p0.longitude,
                distance_miles: 4.6,
                elevation_gain_feet: 1180,
                geometry: [
                    [p0.longitude, p0.latitude],
                    [p1.longitude, p1.latitude],
                    [p2.longitude, p2.latitude],
                    [p3.longitude, p3.latitude],
                ],
                landmarks: ["SW Granite Overlook"],
                trailhead_verified: true,
                parking_lat: p0.latitude,
                parking_lon: p0.longitude,
                estimated_hike_minutes: 78
            )
        ]
    }

    public static func sampleTrailheads(for stop: SyncedTripStop) -> [TrailheadPoi] {
        let p0 = SolarMath.destinationPoint(from: stop.coordinate, bearingDeg: 245, distanceKm: 4.1)
        let p1 = SolarMath.destinationPoint(from: stop.coordinate, bearingDeg: 282, distanceKm: 2.8)
        return [
            TrailheadPoi(
                id: "th_1",
                name: "Glacier Rim Trailhead Parking",
                kind: "trailhead",
                lat: p0.latitude,
                lon: p0.longitude,
                elevation_m: max(200, stop.elev_m - 620),
                source: "OSM",
                parking_available: true,
                nearest_trail_name: "\(stop.name) Rim Overlook Trail",
                nearest_trail_miles: 4.6,
                nearest_trail_gain_ft: 1180,
                estimated_hike_minutes: 78
            ),
            TrailheadPoi(
                id: "th_2",
                name: "West Ridge Spur Parking",
                kind: "parking",
                lat: p1.latitude,
                lon: p1.longitude,
                elevation_m: max(200, stop.elev_m - 490),
                source: "TrailBinder",
                parking_available: true,
                nearest_trail_name: "West Spur Approach",
                nearest_trail_miles: 2.4,
                nearest_trail_gain_ft: 640,
                estimated_hike_minutes: 42
            ),
        ]
    }

    public static func sampleAstro(for stop: SyncedTripStop, dateStr: String) -> AstroCalendarReport {
        let m = SolarMath.moonPosition(lat: stop.lat, lon: stop.lon, date: Date())
        return AstroCalendarReport(
            year: Calendar.current.component(.year, from: Date()),
            date_str: dateStr,
            astro_night: .init(
                date: dateStr,
                moon_phase_name: m.phaseName,
                moon_illumination_pct: m.illuminationPct,
                moon_phase_angle_deg: 64.0,
                moon_distance_km: 384_400,
                astronomical_dusk_local: "6:28 PM",
                astronomical_dawn_local: "5:42 AM",
                flat_moonrise_local: "9:14 PM",
                flat_moonset_local: "8:02 AM",
                terrain_moonrise_local: "9:36 PM",
                terrain_moonset_local: "7:38 AM",
                terrain_moonset_lead_minutes: 24,
                terrain_moonrise_lag_minutes: 22,
                shadowed_dark_sky_window_local: "6:28 PM – 9:36 PM",
                shadowed_dark_sky_duration_minutes: 188,
                galactic_core_visible: true,
                galactic_core_window_local: "6:35 PM – 8:15 PM",
                galactic_core_peak_local: "7:05 PM",
                galactic_core_peak_az_deg: 214.0
            ),
            notches_detected: 2,
            annual_alignments: [
                .init(date_str: "2026-02-21", phase: "Sunset", peak_local_time: "5:38 PM", sun_azimuth_deg: 256.4, sun_elevation_deg: 4.8, notch_azimuth_deg: 256.2, depth_below_walls_deg: 3.1),
                .init(date_str: "2026-10-19", phase: "Sunset", peak_local_time: "5:54 PM", sun_azimuth_deg: 256.6, sun_elevation_deg: 4.9, notch_azimuth_deg: 256.2, depth_below_walls_deg: 3.1),
            ]
        )
    }

    public static func sampleHunt(around stop: SyncedTripStop, dateStr: String, phase: String) -> RegionalHuntReport {
        RegionalHuntReport(
            date_str: dateStr,
            phase: phase.capitalized,
            scope_label: "Within 150 mi",
            fetch_ms: 140,
            target_archetype: nil,
            spots: [
                .init(id: "hunt_1", name: "Glacier Point", state: "CA", lat: 37.7281, lon: -119.5731, elev_m: 2199, distance_miles: 12.4, score: 91, phenomenon: "Sculpted Alpenglow Fire", weather_icon: "🌅", temp_f: 42, cloud_pct: 38, precip_prob_pct: 5, wind_mph: 8, causal_note: "89% open western corridor illuminating high wave cirrus", target_hour_local: 17, signature_hike_name: "Four Mile Trail", signature_hike_rt_mi: 9.6, signature_gain_ft: 3200, corridor_gate_open_pct: 89, active_alert: nil, dominant_archetype: .filteredGold, dominant_archetype_pct: 66),
                .init(id: "hunt_2", name: "Mono Lake South Tufa", state: "CA", lat: 37.9426, lon: -119.0279, elev_m: 1945, distance_miles: 44.8, score: 86, phenomenon: "Leeward Foehn Wave Canvas", weather_icon: "🔥", temp_f: 39, cloud_pct: 44, precip_prob_pct: 10, wind_mph: 11, causal_note: "Sierra wave lenticulars catching warm dusk beam", target_hour_local: 17, signature_hike_name: "South Tufa Boardwalk", signature_hike_rt_mi: 1.2, signature_gain_ft: 40, corridor_gate_open_pct: 84, active_alert: nil, dominant_archetype: .clearingStorm, dominant_archetype_pct: 58),
                .init(id: "hunt_3", name: "Alabama Hills", state: "CA", lat: 36.6054, lon: -118.1173, elev_m: 1380, distance_miles: 112.0, score: 82, phenomenon: "Golden Sierra Crest Spotlight", weather_icon: "✨", temp_f: 48, cloud_pct: 28, precip_prob_pct: 0, wind_mph: 6, causal_note: "Dry leeward air mass with razor-sharp alpenglow on Whitney", target_hour_local: 7, signature_hike_name: "Mobius Arch Loop", signature_hike_rt_mi: 0.7, signature_gain_ft: 85, corridor_gate_open_pct: 92, active_alert: nil, dominant_archetype: .filteredGold, dominant_archetype_pct: 72),
            ]
        )
    }
}
