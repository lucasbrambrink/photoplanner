import Foundation

/// Synced TripStop matching PhotoPlanner Mac Desktop (`~/.cache/photoplanner/trip_stops.json`)
public struct SyncedTripStop: Codable, Identifiable, Hashable {
    public let id: String
    public let name: String
    public let region: String
    public let lat: Double
    public let lon: Double
    public let elev_m: Double
}

/// Synced SavedShot matching PhotoPlanner Mac Desktop (`~/.cache/photoplanner/saved_shots.json`)
public struct SyncedSavedShot: Codable, Identifiable, Hashable {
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
}

public struct DesktopSyncPayload: Codable {
    public let trip_stops: [SyncedTripStop]
    public let saved_shots: [SyncedSavedShot]
}

public struct FieldForecastBrief: Codable {
    public struct Verdict: Codable {
        public struct ArchetypeRank: Codable, Identifiable {
            public var id: String { label ?? code ?? UUID().uuidString }
            public let code: String?
            public let label: String?
            public let prob_pct: Int
        }
        public struct Archetypes: Codable {
            public let dominant: String
            public let ranked: [ArchetypeRank]
        }
        public let headline: String
        public let brief_line: String
        public let conditions_pill: String
        public let light_quality_score: Int
        public let light_archetypes: Archetypes?
    }
    public struct Orographic: Codable {
        public let summary: String?
    }
    public let sun_azimuth_deg: Double
    public let sun_elevation_deg: Double
    public let orographic_adjustment: Orographic?
    public let verdict: Verdict
}

public struct TripMatrixResponse: Codable {
    public struct Row: Codable, Identifiable {
        public var id: String { "\(stop_name)_\(date_str)_\(phase)" }
        public let stop_name: String
        public let lat: Double
        public let lon: Double
        public let date_str: String
        public let phase: String
        public let score: Int
        public let dominant_archetype: String?
        public let headline: String
        public let ics_url: String?
    }
    public let best_windows: [Row]
    public let total_evaluated: Int
}

public struct VantagesResponse: Codable {
    public struct Vantage: Codable, Identifiable {
        public var id: String { "\(rank)_\(label)_\(lat)_\(lon)" }
        public let rank: Int
        public let label: String
        public let lat: Double
        public let lon: Double
        public let elev_m: Double
        public let dist_to_subject_mi: Double
        public let recommended_focal_mm: Int
        public let score: Int
        public let light_angle_label: String
        public let reason: String
    }
    public let vantages: [Vantage]
}

/// Async/await client for `pp-api` with automatic offline disk caching for zero-signal backcountry use.
public final class PhotoPlannerAPI {
    public var baseURL: URL
    private let cacheDir: URL

    public init(baseURLString: String) {
        self.baseURL = URL(string: baseURLString) ?? URL(string: "http://localhost:8787")!
        let docs = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first!
        self.cacheDir = docs.appendingPathComponent("PhotoPlannerFieldCache", isDirectory: true)
        try? FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
    }

    private func cachePath(_ key: String) -> URL {
        let safe = key.replacingOccurrences(of: "[^a-zA-Z0-9._-]", with: "_", options: .regularExpression)
        return cacheDir.appendingPathComponent("\(safe).json")
    }

    private func fetchCached<T: Codable>(request: URLRequest, cacheKey: String) async throws -> T {
        let path = cachePath(cacheKey)
        do {
            let (data, resp) = try await URLSession.shared.data(for: request)
            if let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) {
                try? data.write(to: path)
                return try JSONDecoder().decode(T.self, from: data)
            }
        } catch {
            if let cached = try? Data(contentsOf: path) {
                return try JSONDecoder().decode(T.self, from: cached)
            }
            throw error
        }
        if let cached = try? Data(contentsOf: path) {
            return try JSONDecoder().decode(T.self, from: cached)
        }
        throw URLError(.badServerResponse)
    }

    public func fetchMacSyncState() async throws -> DesktopSyncPayload {
        let url = baseURL.appendingPathComponent("v1/sync/state")
        return try await fetchCached(request: URLRequest(url: url), cacheKey: "sync_state")
    }

    public func fetchBrief(stop: SyncedTripStop, dateStr: String, hour: Int) async throws -> FieldForecastBrief {
        var comps = URLComponents(url: baseURL.appendingPathComponent("v1/forecast"), resolvingAgainstBaseURL: false)!
        comps.queryItems = [
            URLQueryItem(name: "lat", value: String(format: "%.4f", stop.lat)),
            URLQueryItem(name: "lon", value: String(format: "%.4f", stop.lon)),
            URLQueryItem(name: "elev_m", value: String(Int(stop.elev_m.rounded()))),
            URLQueryItem(name: "date", value: dateStr),
            URLQueryItem(name: "hour", value: "\(hour)"),
        ]
        return try await fetchCached(
            request: URLRequest(url: comps.url!),
            cacheKey: "brief_\(stop.id)_\(dateStr)"
        )
    }

    public func fetchTripMatrix(stops: [SyncedTripStop], targetArchetype: String?) async throws -> TripMatrixResponse {
        struct SpotReq: Encodable { let name: String; let lat: Double; let lon: Double; let elev_m: Double }
        struct MatrixReq: Encodable { let stops: [SpotReq]; let archetype: String?; let min_alert_score: Int }
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/trip-matrix"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let body = MatrixReq(
            stops: stops.map { SpotReq(name: $0.name, lat: $0.lat, lon: $0.lon, elev_m: $0.elev_m) },
            archetype: targetArchetype,
            min_alert_score: 72
        )
        req.httpBody = try JSONEncoder().encode(body)
        return try await fetchCached(request: req, cacheKey: "trip_matrix_\(targetArchetype ?? "all")")
    }

    public func fetchVantages(stop: SyncedTripStop, dateStr: String) async throws -> VantagesResponse {
        var comps = URLComponents(url: baseURL.appendingPathComponent("v1/vantages"), resolvingAgainstBaseURL: false)!
        comps.queryItems = [
            URLQueryItem(name: "lat", value: String(format: "%.4f", stop.lat)),
            URLQueryItem(name: "lon", value: String(format: "%.4f", stop.lon)),
            URLQueryItem(name: "date", value: dateStr),
        ]
        return try await fetchCached(
            request: URLRequest(url: comps.url!),
            cacheKey: "vantages_\(stop.id)_\(dateStr)"
        )
    }
}
