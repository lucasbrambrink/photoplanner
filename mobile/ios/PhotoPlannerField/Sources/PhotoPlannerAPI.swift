import Foundation

public struct CachedResult<T: Sendable>: Sendable {
    public let value: T
    public let fromCache: Bool
    public let timestamp: Date
}

/// Async/await HTTP client for PhotoPlanner's Rust Edge API (`photoplanner-server`)
/// with automatic offline disk JSON caching for zero-signal backcountry reliability.
public final class PhotoPlannerAPI: Sendable {
    public let baseURL: URL
    private let cacheDir: URL
    private let session: URLSession

    public init(baseURLString: String) {
        let trimmed = baseURLString.trimmingCharacters(in: .whitespacesAndNewlines)
        let normalized = trimmed.hasSuffix("/") ? String(trimmed.dropLast()) : trimmed
        self.baseURL = URL(string: normalized) ?? URL(string: "http://localhost:8787")!

        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first!
        self.cacheDir = caches.appendingPathComponent("PhotoPlannerFieldCache", isDirectory: true)
        try? FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)

        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest = 12
        cfg.timeoutIntervalForResource = 25
        cfg.waitsForConnectivity = false
        self.session = URLSession(configuration: cfg)
    }

    private func cachePath(_ key: String) -> URL {
        let safe = key.replacingOccurrences(of: "[^a-zA-Z0-9._-]", with: "_", options: .regularExpression)
        return cacheDir.appendingPathComponent("\(safe).json")
    }

    private func fileModifiedDate(_ url: URL) -> Date {
        let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
        return (attrs?[.modificationDate] as? Date) ?? Date()
    }

    private func fetchCached<T: Codable & Sendable>(request: URLRequest, cacheKey: String) async throws -> CachedResult<T> {
        let path = cachePath(cacheKey)
        do {
            let (data, resp) = try await session.data(for: request)
            if let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) {
                try? data.write(to: path, options: .atomic)
                let decoded = try JSONDecoder().decode(T.self, from: data)
                return CachedResult(value: decoded, fromCache: false, timestamp: Date())
            }
        } catch {
            if let cached = try? Data(contentsOf: path),
               let decoded = try? JSONDecoder().decode(T.self, from: cached)
            {
                return CachedResult(value: decoded, fromCache: true, timestamp: fileModifiedDate(path))
            }
            throw error
        }

        if let cached = try? Data(contentsOf: path),
           let decoded = try? JSONDecoder().decode(T.self, from: cached)
        {
            return CachedResult(value: decoded, fromCache: true, timestamp: fileModifiedDate(path))
        }
        throw URLError(.badServerResponse)
    }

    public func fetchMacSyncState() async throws -> CachedResult<DesktopSyncPayload> {
        let url = baseURL.appendingPathComponent("v1/sync/state")
        return try await fetchCached(request: URLRequest(url: url), cacheKey: "sync_state")
    }

    public func pushMacSyncState(_ payload: DesktopSyncPayload) async throws -> DesktopSyncPayload {
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/sync/state"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONEncoder().encode(payload)
        let (data, resp) = try await session.data(for: req)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            throw URLError(.badServerResponse)
        }
        try? data.write(to: cachePath("sync_state"), options: .atomic)
        return try JSONDecoder().decode(DesktopSyncPayload.self, from: data)
    }

    public func fetchBrief(stop: SyncedTripStop, dateStr: String, hour: Int) async throws -> CachedResult<FieldForecastBrief> {
        var comps = URLComponents(url: baseURL.appendingPathComponent("v1/forecast"), resolvingAgainstBaseURL: false)!
        comps.queryItems = [
            URLQueryItem(name: "lat", value: String(format: "%.4f", stop.lat)),
            URLQueryItem(name: "lon", value: String(format: "%.4f", stop.lon)),
            URLQueryItem(name: "elev_m", value: String(Int(stop.elev_m.rounded()))),
            URLQueryItem(name: "date", value: dateStr),
            URLQueryItem(name: "hour", value: "\(hour)"),
            URLQueryItem(name: "compact", value: "true"),
        ]
        return try await fetchCached(
            request: URLRequest(url: comps.url!),
            cacheKey: "brief_\(stop.id)_\(dateStr)_\(hour)"
        )
    }

    public func fetchVantages(
        stop: SyncedTripStop,
        dateStr: String,
        hour: Int,
        archetype: LightArchetypeId? = nil
    ) async throws -> CachedResult<VantagesResponse> {
        var comps = URLComponents(url: baseURL.appendingPathComponent("v1/vantages"), resolvingAgainstBaseURL: false)!
        var items = [
            URLQueryItem(name: "lat", value: String(format: "%.4f", stop.lat)),
            URLQueryItem(name: "lon", value: String(format: "%.4f", stop.lon)),
            URLQueryItem(name: "date", value: dateStr),
            URLQueryItem(name: "hour", value: "\(hour)"),
            URLQueryItem(name: "limit", value: "8"),
        ]
        if let arch = archetype {
            items.append(URLQueryItem(name: "archetype", value: arch.rawValue))
        }
        comps.queryItems = items
        return try await fetchCached(
            request: URLRequest(url: comps.url!),
            cacheKey: "vantages_\(stop.id)_\(dateStr)_\(archetype?.rawValue ?? "auto")"
        )
    }

    public func fetchTripMatrix(
        stops: [SyncedTripStop],
        targetArchetype: LightArchetypeId?
    ) async throws -> CachedResult<TripMatrixResponse> {
        struct SpotReq: Encodable {
            let name: String
            let lat: Double
            let lon: Double
            let elev_m: Double
        }
        struct MatrixReq: Encodable {
            let stops: [SpotReq]
            let archetype: String?
            let min_alert_score: Int
        }
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/trip-matrix"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let body = MatrixReq(
            stops: stops.prefix(12).map { SpotReq(name: $0.name, lat: $0.lat, lon: $0.lon, elev_m: $0.elev_m) },
            archetype: targetArchetype?.rawValue,
            min_alert_score: 72
        )
        req.httpBody = try JSONEncoder().encode(body)
        return try await fetchCached(
            request: req,
            cacheKey: "trip_matrix_\(targetArchetype?.rawValue ?? "all")"
        )
    }

    public func searchPlaces(
        query: String,
        kind: String? = nil,
        near: (lat: Double, lon: Double)? = nil
    ) async throws -> [PlaceSearchResult] {
        var comps = URLComponents(url: baseURL.appendingPathComponent("v1/geocode"), resolvingAgainstBaseURL: false)!
        var items = [URLQueryItem(name: "q", value: query)]
        if let kind, !kind.isEmpty, kind != "all" {
            items.append(URLQueryItem(name: "kind", value: kind))
        }
        if let near {
            items.append(URLQueryItem(name: "lat", value: String(format: "%.4f", near.lat)))
            items.append(URLQueryItem(name: "lon", value: String(format: "%.4f", near.lon)))
        }
        comps.queryItems = items
        let (data, resp) = try await session.data(from: comps.url!)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            throw URLError(.badServerResponse)
        }
        return try JSONDecoder().decode([PlaceSearchResult].self, from: data)
    }

    public func fetchTrailheadsNear(stop: SyncedTripStop, radiusKm: Double = 10.5) async throws -> CachedResult<[TrailheadPoi]> {
        var comps = URLComponents(url: baseURL.appendingPathComponent("v1/trailheads"), resolvingAgainstBaseURL: false)!
        comps.queryItems = [
            URLQueryItem(name: "lat", value: String(format: "%.4f", stop.lat)),
            URLQueryItem(name: "lon", value: String(format: "%.4f", stop.lon)),
            URLQueryItem(name: "radius_km", value: String(format: "%.1f", radiusKm)),
        ]
        return try await fetchCached(request: URLRequest(url: comps.url!), cacheKey: "trailheads_\(stop.id)")
    }

    public func searchTrailheads(
        query: String,
        near: (lat: Double, lon: Double)? = nil
    ) async throws -> [TrailheadPoi] {
        var comps = URLComponents(url: baseURL.appendingPathComponent("v1/trailheads"), resolvingAgainstBaseURL: false)!
        var items = [URLQueryItem(name: "q", value: query)]
        if let near {
            items.append(URLQueryItem(name: "lat", value: String(format: "%.4f", near.lat)))
            items.append(URLQueryItem(name: "lon", value: String(format: "%.4f", near.lon)))
        }
        comps.queryItems = items
        let (data, resp) = try await session.data(from: comps.url!)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            throw URLError(.badServerResponse)
        }
        return try JSONDecoder().decode([TrailheadPoi].self, from: data)
    }

    public func submitFieldReport(_ payload: FieldReportPayload) async throws -> FieldReportSummary {
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/field-reports"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONEncoder().encode(payload)
        let (data, resp) = try await session.data(for: req)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            throw URLError(.badServerResponse)
        }
        return try JSONDecoder().decode(FieldReportSummary.self, from: data)
    }

    public func fetchHealth() async throws -> (health: ServerHealthResponse, latencyMs: Int) {
        let start = Date()
        let url = baseURL.appendingPathComponent("v1/health")
        let (data, resp) = try await session.data(from: url)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            throw URLError(.badServerResponse)
        }
        let decoded = try JSONDecoder().decode(ServerHealthResponse.self, from: data)
        let ms = Int((Date().timeIntervalSince(start) * 1000.0).rounded())
        return (decoded, max(1, ms))
    }

    public func fetchTrails(stop: SyncedTripStop, radiusKm: Double = 10.5) async throws -> CachedResult<[TrailRouteRecord]> {
        var comps = URLComponents(url: baseURL.appendingPathComponent("v1/trails"), resolvingAgainstBaseURL: false)!
        comps.queryItems = [
            URLQueryItem(name: "lat", value: String(format: "%.4f", stop.lat)),
            URLQueryItem(name: "lon", value: String(format: "%.4f", stop.lon)),
            URLQueryItem(name: "radius_km", value: String(format: "%.1f", radiusKm)),
        ]
        return try await fetchCached(request: URLRequest(url: comps.url!), cacheKey: "trails_\(stop.id)")
    }

    public func fetchWebcams(stop: SyncedTripStop) async throws -> CachedResult<[WebcamCandidate]> {
        var comps = URLComponents(url: baseURL.appendingPathComponent("v1/webcams"), resolvingAgainstBaseURL: false)!
        comps.queryItems = [
            URLQueryItem(name: "lat", value: String(format: "%.4f", stop.lat)),
            URLQueryItem(name: "lon", value: String(format: "%.4f", stop.lon)),
        ]
        return try await fetchCached(request: URLRequest(url: comps.url!), cacheKey: "webcams_\(stop.id)")
    }

    public func fetchAstro(stop: SyncedTripStop, dateStr: String) async throws -> CachedResult<AstroCalendarReport> {
        var comps = URLComponents(url: baseURL.appendingPathComponent("v1/astro"), resolvingAgainstBaseURL: false)!
        comps.queryItems = [
            URLQueryItem(name: "lat", value: String(format: "%.4f", stop.lat)),
            URLQueryItem(name: "lon", value: String(format: "%.4f", stop.lon)),
            URLQueryItem(name: "date", value: dateStr),
            URLQueryItem(name: "name", value: stop.name),
        ]
        return try await fetchCached(request: URLRequest(url: comps.url!), cacheKey: "astro_\(stop.id)_\(dateStr)")
    }

    public func fetchRegionalHunt(
        around stop: SyncedTripStop,
        dateStr: String,
        phase: String,
        radiusMiles: Int = 150,
        archetype: LightArchetypeId? = nil
    ) async throws -> CachedResult<RegionalHuntReport> {
        var comps = URLComponents(url: baseURL.appendingPathComponent("v1/hunt"), resolvingAgainstBaseURL: false)!
        var items = [
            URLQueryItem(name: "lat", value: String(format: "%.4f", stop.lat)),
            URLQueryItem(name: "lon", value: String(format: "%.4f", stop.lon)),
            URLQueryItem(name: "scope", value: "radius:\(radiusMiles)"),
            URLQueryItem(name: "date", value: dateStr),
            URLQueryItem(name: "phase", value: phase.lowercased()),
        ]
        if let arch = archetype {
            items.append(URLQueryItem(name: "archetype", value: arch.rawValue))
        }
        comps.queryItems = items
        return try await fetchCached(
            request: URLRequest(url: comps.url!),
            cacheKey: "hunt_\(stop.id)_\(dateStr)_\(phase)_\(archetype?.rawValue ?? "any")"
        )
    }

    public func cacheSummary() -> (fileCount: Int, totalKB: Int) {
        guard let urls = try? FileManager.default.contentsOfDirectory(at: cacheDir, includingPropertiesForKeys: [.fileSizeKey]) else {
            return (0, 0)
        }
        var bytes = 0
        for u in urls {
            let sz = (try? u.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            bytes += sz
        }
        return (urls.count, max(0, bytes / 1024))
    }

    public func calendarICSURL(
        name: String,
        lat: Double,
        lon: Double,
        dateStr: String,
        localHour: Double,
        archetype: LightArchetypeId? = nil,
        focalMM: Int = 50,
        note: String? = nil
    ) -> URL? {
        var comps = URLComponents(url: baseURL.appendingPathComponent("v1/calendar.ics"), resolvingAgainstBaseURL: false)
        var items = [
            URLQueryItem(name: "name", value: name),
            URLQueryItem(name: "lat", value: String(format: "%.5f", lat)),
            URLQueryItem(name: "lon", value: String(format: "%.5f", lon)),
            URLQueryItem(name: "date", value: dateStr),
            URLQueryItem(name: "hour", value: String(format: "%.2f", localHour)),
            URLQueryItem(name: "focal_mm", value: "\(focalMM)"),
        ]
        if let arch = archetype {
            items.append(URLQueryItem(name: "archetype", value: arch.rawValue))
        }
        if let note, !note.isEmpty {
            items.append(URLQueryItem(name: "note", value: note))
        }
        comps?.queryItems = items
        return comps?.url
    }

    public func absoluteURL(forRelativePath path: String) -> URL? {
        if path.hasPrefix("http://") || path.hasPrefix("https://") {
            return URL(string: path)
        }
        let cleaned = path.hasPrefix("/") ? String(path.dropFirst()) : path
        return URL(string: "\(baseURL.absoluteString)/\(cleaned)")
    }
}
