import Foundation
import QuartzCore

// MARK: - Codable Models Mirroring `pp-mobile-core` Rust `MobileStateSnapshot`

enum MobileCameraMode: String, Codable, CaseIterable, Identifiable {
    case orbit3D = "Orbit3D"
    case map2D = "Map2D"
    case lensViewfinder = "LensViewfinder"

    var id: String { rawValue }

    var ffiCode: UInt32 {
        switch self {
        case .orbit3D: return LF_CAMERA_ORBIT_3D
        case .map2D: return LF_CAMERA_MAP_2D
        case .lensViewfinder: return LF_CAMERA_LENS_VIEWFINDER
        }
    }

    var shortLabel: String {
        switch self {
        case .map2D: return "2D"
        case .orbit3D: return "3D"
        case .lensViewfinder: return "Lens"
        }
    }
}

enum MobileSurfaceStyle: String, Codable, CaseIterable, Identifiable {
    case photoreal = "Photoreal"
    case topo = "Topo"
    case relief = "Relief"

    var id: String { rawValue }

    var ffiCode: UInt32 {
        switch self {
        case .photoreal: return LF_SURFACE_PHOTOREAL
        case .topo: return LF_SURFACE_TOPO
        case .relief: return LF_SURFACE_RELIEF
        }
    }
}

enum MobileWeatherOverride: String, Codable, CaseIterable, Identifiable {
    case live = "Live"
    case clear = "Clear"
    case rain = "Rain"
    case snow = "Snow"
    case fog = "Fog"

    var id: String { rawValue }

    var ffiCode: UInt32 {
        switch self {
        case .live: return LF_WEATHER_LIVE
        case .clear: return LF_WEATHER_CLEAR
        case .rain: return LF_WEATHER_RAIN
        case .snow: return LF_WEATHER_SNOW
        case .fog: return LF_WEATHER_FOG
        }
    }

    var sfSymbol: String {
        switch self {
        case .live: return "antenna.radiowaves.left.and.right"
        case .clear: return "sun.max.fill"
        case .rain: return "cloud.rain.fill"
        case .snow: return "cloud.snow.fill"
        case .fog: return "cloud.fog.fill"
        }
    }
}

enum MobileQuantile: String, Codable, CaseIterable, Identifiable {
    case p10 = "P10"
    case p50 = "P50"
    case p90 = "P90"

    var id: String { rawValue }

    var ffiCode: UInt32 {
        switch self {
        case .p10: return LF_QUANTILE_P10
        case .p50: return LF_QUANTILE_P50
        case .p90: return LF_QUANTILE_P90
        }
    }

    var caption: String {
        switch self {
        case .p10: return "P10 Safe"
        case .p50: return "P50 Likely"
        case .p90: return "P90 Ceiling"
        }
    }
}

struct MobileLandmarkPreset: Codable, Identifiable, Hashable {
    var id: String { slug }
    let slug: String
    let name: String
    let region: String
    let lat: Double
    let lon: Double
    let elev_m: Double
    let default_yaw_deg: Float
    let default_pitch_deg: Float
    let default_dist_m: Float
    let default_hour: Float
    let default_lens_mm: Float
}

struct MobilePlaceResult: Codable, Identifiable, Hashable {
    var id: String { "\(name)-\(lat)-\(lon)" }
    let name: String
    let subtitle: String
    let lat: Double
    let lon: Double
    let elev_m: Double
}

struct MobilePipelineStatus: Codable {
    let terrain_ready: Bool
    let weather_tier: UInt8
    let clouds_ready: Bool
    let trails_count: Int
    let status_label: String
    let is_loading: Bool
}

struct MobileDayLightWindow: Codable, Identifiable {
    var id: String { "\(date)-\(phase)" }
    let date: String
    let phase: String
    let local_hour: Float
    let quality_score: UInt8
    let grade: String
    let summary: String
    let cloud_pct: Float
    let gate_trans_pct: Float
}

struct MobileHazardBadge: Codable, Identifiable {
    var id: String { "\(label)-\(severity)" }
    let icon: String
    let label: String
    let detail: String
    let severity: String
}

struct MobileForecastSummary: Codable {
    let available: Bool
    let headline: String
    let brief_line: String
    let conditions_pill: String
    let confidence: String
    let quality_score: UInt8
    let quality_grade: String
    let quality_summary: String
    let p10_score: UInt8
    let p50_score: UInt8
    let p90_score: UInt8
    let cloud_low_pct: Float
    let cloud_mid_pct: Float
    let cloud_high_pct: Float
    let temp_f: Float
    let wind_mph: Float
    let precip_mm: Float
    let direct_transmittance_pct: Float
    let sky_fire_pct: Float
    let model_agreement_pct: Float
    let uncertainty_driver: String
    let swing_warning: String?
    let satellite_callout: String?
    let hazards: [MobileHazardBadge]
    let seven_day_windows: [MobileDayLightWindow]
}

struct MobileSpotPick: Codable {
    let lat: Double
    let lon: Double
    let elev_m: Float
    let elev_ft: Float
    let slope_deg: Float
    let distance_to_subject_km: Float
    let bearing_to_subject_deg: Float
    let is_sunlit: Bool
    let label: String
}

struct MobileStateSnapshot: Codable {
    let location_slug: String
    let location_name: String
    let location_region: String
    let lat: Double
    let lon: Double
    let center_elev_m: Float
    let date_str: String
    let local_hour: Float
    let sunrise_golden_hour: Float
    let sunset_golden_hour: Float
    let best_astro_hour: Float
    let sun_azimuth_deg: Float
    let sun_elevation_deg: Float
    let moon_azimuth_deg: Float
    let moon_elevation_deg: Float
    let moon_illum_pct: Float
    let moon_phase_name: String
    let camera_mode: MobileCameraMode
    let compass_heading_deg: Float
    let camera_pitch_deg: Float
    let camera_distance_m: Float
    let focal_length_mm: Float
    let horizontal_fov_deg: Float
    let vertical_fov_deg: Float
    let surface_style: MobileSurfaceStyle
    let weather_override: MobileWeatherOverride
    let quantile: MobileQuantile
    let show_volumetric_clouds: Bool
    let show_light_rays: Bool
    let show_trails: Bool
    let show_trees: Bool
    let show_precip: Bool
    let is_timelapse_playing: Bool
    let pipeline: MobilePipelineStatus
    let forecast: MobileForecastSummary
    let picked_spot: MobileSpotPick?
    let presets: [MobileLandmarkPreset]
}

// MARK: - Type-Safe Swift Wrapper Around `pp-mobile-core` C-ABI

final class LightFinderBridge {
    private var handle: OpaquePointer?
    private let decoder = JSONDecoder()

    var isAttached: Bool { handle != nil }

    init() {}

    deinit {
        destroy()
    }

    @discardableResult
    func attach(
        metalLayer: CAMetalLayer,
        width: UInt32,
        height: UInt32,
        initialSlug: String = "half-dome",
        apiBaseURL: String? = nil
    ) -> Bool {
        destroy()
        let cacheURL = FileManager.default
            .urls(for: .cachesDirectory, in: .userDomainMask)
            .first?
            .appendingPathComponent("LightFinder", isDirectory: true)
        let cachePath = cacheURL?.path ?? NSTemporaryDirectory()
        let layerPtr = Unmanaged.passUnretained(metalLayer).toOpaque()

        let resolvedApi = apiBaseURL ?? ProcessInfo.processInfo.environment["PHOTOPLANNER_API_URL"]

        handle = initialSlug.withCString { slugCStr in
            cachePath.withCString { cacheCStr in
                if let api = resolvedApi, !api.isEmpty {
                    return api.withCString { apiCStr in
                        lf_engine_create_metal(layerPtr, width, height, slugCStr, cacheCStr, apiCStr)
                    }
                } else {
                    return lf_engine_create_metal(layerPtr, width, height, slugCStr, cacheCStr, nil)
                }
            }
        }
        if handle == nil {
            NSLog("[LightFinder] Engine attach failed: %@", lastError())
        }
        return handle != nil
    }

    func lastError() -> String {
        guard let ptr = lf_engine_last_error() else { return "" }
        defer { lf_string_free(ptr) }
        return String(cString: ptr)
    }

    func destroy() {
        if let h = handle {
            lf_engine_destroy(h)
            handle = nil
        }
    }

    func resize(width: UInt32, height: UInt32) {
        guard let h = handle else { return }
        lf_engine_resize(h, width, height)
    }

    func tick(dtSecs: Float) -> Bool {
        guard let h = handle else { return false }
        return lf_engine_tick(h, dtSecs)
    }

    @discardableResult
    func renderIfNeeded() -> Bool {
        guard let h = handle else { return false }
        return lf_engine_render_if_needed(h)
    }

    func snapshot() -> MobileStateSnapshot? {
        guard let h = handle, let ptr = lf_engine_snapshot_json(h) else { return nil }
        defer { lf_string_free(ptr) }
        let jsonStr = String(cString: ptr)
        guard let data = jsonStr.data(using: .utf8) else { return nil }
        return try? decoder.decode(MobileStateSnapshot.self, from: data)
    }

    func searchPlaces(query: String) -> [MobilePlaceResult] {
        guard let h = handle else { return [] }
        let ptr: UnsafeMutablePointer<CChar>? = query.withCString { qCStr in
            lf_engine_search_places_json(h, qCStr)
        }
        guard let rawPtr = ptr else { return [] }
        defer { lf_string_free(rawPtr) }
        let jsonStr = String(cString: rawPtr)
        guard let data = jsonStr.data(using: .utf8) else { return [] }
        return (try? decoder.decode([MobilePlaceResult].self, from: data)) ?? []
    }

    // MARK: - Gestures

    func panBegin(uvX: Float, uvY: Float) {
        guard let h = handle else { return }
        lf_engine_pan_begin(h, uvX, uvY)
    }

    func panMove(uvX: Float, uvY: Float, dxPx: Float, dyPx: Float) {
        guard let h = handle else { return }
        lf_engine_pan_move(h, uvX, uvY, dxPx, dyPx)
    }

    func panEnd() {
        guard let h = handle else { return }
        lf_engine_pan_end(h)
    }

    func pinchZoom(scaleDelta: Float) {
        guard let h = handle else { return }
        lf_engine_pinch_zoom(h, scaleDelta)
    }

    func pinchZoomAt(scaleDelta: Float, uvX: Float, uvY: Float) {
        guard let h = handle else { return }
        lf_engine_pinch_zoom_at(h, scaleDelta, uvX, uvY)
    }

    func twoFingerOrbit(dxPx: Float, dyPx: Float, rotationDeltaDeg: Float) {
        guard let h = handle else { return }
        lf_engine_two_finger_orbit(h, dxPx, dyPx, rotationDeltaDeg)
    }

    @discardableResult
    func tap(uvX: Float, uvY: Float, enterViewfinder: Bool) -> Bool {
        guard let h = handle else { return false }
        return lf_engine_tap(h, uvX, uvY, enterViewfinder)
    }

    func doubleTap(uvX: Float, uvY: Float) {
        guard let h = handle else { return }
        lf_engine_double_tap(h, uvX, uvY)
    }

    @discardableResult
    func placeTripodAtPickedSpot() -> Bool {
        guard let h = handle else { return false }
        return lf_engine_place_tripod_at_picked_spot(h)
    }

    func clearPickedSpot() {
        guard let h = handle else { return }
        lf_engine_clear_picked_spot(h)
    }

    func setDeviceAttitude(headingDeg: Float, pitchDeg: Float) {
        guard let h = handle else { return }
        lf_engine_set_device_attitude(h, headingDeg, pitchDeg)
    }

    // MARK: - Scene & Time Controls

    func selectPreset(slug: String) {
        guard let h = handle else { return }
        slug.withCString { lf_engine_select_preset(h, $0) }
    }

    func selectLocation(name: String, region: String, lat: Double, lon: Double, elevM: Double) {
        guard let h = handle else { return }
        name.withCString { nCStr in
            region.withCString { rCStr in
                lf_engine_select_location(h, nCStr, rCStr, lat, lon, elevM)
            }
        }
    }

    func setCameraMode(_ mode: MobileCameraMode) {
        guard let h = handle else { return }
        lf_engine_set_camera_mode(h, mode.ffiCode)
    }

    func resetNorthUp() {
        guard let h = handle else { return }
        lf_engine_reset_north_up(h)
    }

    func setFocalLengthMM(_ mm: Float) {
        guard let h = handle else { return }
        lf_engine_set_focal_length_mm(h, mm)
    }

    func setLocalHour(_ hour: Float) {
        guard let h = handle else { return }
        lf_engine_set_local_hour(h, hour)
    }

    func setDate(_ dateStr: String) {
        guard let h = handle else { return }
        dateStr.withCString { lf_engine_set_date(h, $0) }
    }

    func stepDate(deltaDays: Int32) {
        guard let h = handle else { return }
        lf_engine_step_date(h, deltaDays)
    }

    func jumpSunrise() {
        guard let h = handle else { return }
        lf_engine_jump_sunrise(h)
    }

    func jumpSunset() {
        guard let h = handle else { return }
        lf_engine_jump_sunset(h)
    }

    func jumpAstro() {
        guard let h = handle else { return }
        lf_engine_jump_astro(h)
    }

    func setTimelapse(_ playing: Bool) {
        guard let h = handle else { return }
        lf_engine_set_timelapse(h, playing)
    }

    func setSurfaceStyle(_ style: MobileSurfaceStyle) {
        guard let h = handle else { return }
        lf_engine_set_surface_style(h, style.ffiCode)
    }

    func setWeatherOverride(_ override: MobileWeatherOverride) {
        guard let h = handle else { return }
        lf_engine_set_weather_override(h, override.ffiCode)
    }

    func setQuantile(_ quantile: MobileQuantile) {
        guard let h = handle else { return }
        lf_engine_set_quantile(h, quantile.ffiCode)
    }

    func setLayers(clouds: Bool, rays: Bool, trails: Bool, trees: Bool, precip: Bool) {
        guard let h = handle else { return }
        lf_engine_set_layers(h, clouds, rays, trails, trees, precip)
    }
}
