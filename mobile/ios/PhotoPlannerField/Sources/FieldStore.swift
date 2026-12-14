import CoreLocation
import Foundation
import SwiftUI
import UserNotifications
import WidgetKit

public enum SyncMode: String, Sendable {
    case live = "Live Mac Sync"
    case offlineCache = "Offline Cache"
    case demo = "Preview Mode"
}

public struct DepartureCountdownInfo: Sendable {
    public let title: String
    public let targetClockLabel: String
    public let leaveInMinutes: Int
    public let isUrgent: Bool
    public let eventHourLocal: Double
}

/// Central reactive store driving all four tabs (Brief, Map, Trip 7d, AR Sky) and WidgetKit snapshots.
@MainActor
public final class FieldStore: ObservableObject {
    private static let apiURLKey = "pp_api_url"
    private static let bufferMinKey = "pp_trailhead_buffer_min"

    @Published public var apiURL: String {
        didSet { UserDefaults.standard.set(apiURL, forKey: Self.apiURLKey) }
    }
    @Published public var trailheadBufferMin: Int {
        didSet { UserDefaults.standard.set(trailheadBufferMin, forKey: Self.bufferMinKey) }
    }

    @Published public var stops: [SyncedTripStop] = FieldSampleData.defaultStops
    @Published public var savedShots: [SyncedSavedShot] = []
    @Published public var activeStopId: String = FieldSampleData.defaultStops[0].id
    @Published public var selectedDate: Date = Date()
    @Published public var selectedTab: Int = 0
    @Published public var targetArchetype: LightArchetypeId? = nil

    @Published public var brief: FieldForecastBrief?
    @Published public var vantagesResponse: VantagesResponse?
    @Published public var selectedVantageId: String?
    @Published public var matrix: TripMatrixResponse?
    @Published public var trails: [TrailRouteRecord] = []
    @Published public var trailheads: [TrailheadPoi] = []
    @Published public var activeApproachName: String? = nil
    @Published public var webcams: [WebcamCandidate] = []
    @Published public var astroReport: AstroCalendarReport?
    @Published public var huntReport: RegionalHuntReport?
    @Published public var huntPhase: String = "sunset"

    @Published public var isDownloadingOfflinePack: Bool = false
    @Published public var offlinePackProgress: Double = 0.0
    @Published public var offlinePackStatus: String = ""
    @Published public var lastOfflinePackAt: Date?

    @Published public var syncMode: SyncMode = .demo
    @Published public var lastSyncedAt: Date?
    @Published public var isLoading: Bool = false
    @Published public var toastMessage: String?

    public init() {
        self.apiURL = UserDefaults.standard.string(forKey: Self.apiURLKey) ?? "http://localhost:8787"
        let savedBuf = UserDefaults.standard.integer(forKey: Self.bufferMinKey)
        self.trailheadBufferMin = savedBuf > 0 ? savedBuf : 45
        let initialStop = FieldSampleData.defaultStops[0]
        let dateStr = Self.isoFormatter.string(from: Date())
        self.brief = FieldSampleData.sampleBrief(for: initialStop, dateStr: dateStr)
        self.vantagesResponse = FieldSampleData.sampleVantages(for: initialStop, dateStr: dateStr)
        self.selectedVantageId = self.vantagesResponse?.vantages.first?.id
        self.matrix = FieldSampleData.sampleTripMatrix(stops: stops, dateStr: dateStr)
        self.trails = FieldSampleData.sampleTrails(for: initialStop)
        self.trailheads = FieldSampleData.sampleTrailheads(for: initialStop)
        self.astroReport = FieldSampleData.sampleAstro(for: initialStop, dateStr: dateStr)
        self.huntReport = FieldSampleData.sampleHunt(around: initialStop, dateStr: dateStr, phase: "sunset")
        publishWidgetSnapshot()
    }

    public static let isoFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd"
        f.locale = Locale(identifier: "en_US_POSIX")
        return f
    }()

    public var dateStr: String {
        Self.isoFormatter.string(from: selectedDate)
    }

    public var activeStop: SyncedTripStop {
        stops.first(where: { $0.id == activeStopId }) ?? stops[0]
    }

    public var vantages: [VantagesResponse.Vantage] {
        vantagesResponse?.vantages ?? []
    }

    public var selectedVantage: VantagesResponse.Vantage? {
        if let id = selectedVantageId, let match = vantages.first(where: { $0.id == id }) {
            return match
        }
        return vantages.first
    }

    /// Best 360-degree 3D DEM terrain horizon ring available (prefers live forecast or vantage DEM ring).
    public var activeHorizonRingDeg: [Double] {
        if let ring = vantagesResponse?.horizon_ring_deg, ring.count >= 360 {
            return ring
        }
        if let ring = brief?.terrain_horizon_ring_deg, ring.count >= 360 {
            return ring
        }
        return FieldSampleData.sampleHorizonRing()
    }

    public var utcOffsetSeconds: Int {
        brief?.utc_offset_seconds ?? Int((activeStop.lon / 15.0).rounded()) * 3600
    }

    public var currentSolarEvents: SolarMath.SolarEvents {
        SolarMath.solarEvents(
            lat: activeStop.lat,
            lon: activeStop.lon,
            dateStr: dateStr,
            utcOffsetSeconds: utcOffsetSeconds,
            horizonRingDeg: activeHorizonRingDeg
        )
    }

    /// Computes live countdown to the next major 3D terrain light window minus `trailheadBufferMin`.
    public var nextDepartureCountdown: DepartureCountdownInfo? {
        let nowLocal = currentLocalHour()
        let script = vantagesResponse?.light_script
        let events = currentSolarEvents

        let candidates: [(String, Double)] = [
            ("First Direct Light", script?.first_light_h ?? events.trueFirstLightHour ?? 6.75),
            ("Morning Raking Peak", script?.morning_raking_peak_h ?? ((events.trueFirstLightHour ?? 6.75) + 0.5)),
            ("Afternoon Raking Peak", script?.afternoon_raking_peak_h ?? ((events.trueCutoffHour ?? 17.2) - 0.5)),
            ("Ridge Shadow Cutoff", script?.last_direct_light_h ?? events.trueCutoffHour ?? 17.2),
        ]

        if let next = candidates.first(where: { $0.1 > nowLocal + 0.05 }) {
            let minsUntilEvent = Int(((next.1 - nowLocal) * 60.0).rounded())
            let leaveIn = minsUntilEvent - trailheadBufferMin
            return DepartureCountdownInfo(
                title: next.0,
                targetClockLabel: SolarMath.formatClockHour(next.1),
                leaveInMinutes: leaveIn,
                isUrgent: leaveIn <= 30,
                eventHourLocal: next.1
            )
        }

        // After sunset -> target tomorrow's first direct light
        let firstLight = script?.first_light_h ?? events.trueFirstLightHour ?? 6.75
        let minsUntilTomorrow = Int((((24.0 - nowLocal) + firstLight) * 60.0).rounded())
        return DepartureCountdownInfo(
            title: "Tomorrow First Light",
            targetClockLabel: SolarMath.formatClockHour(firstLight),
            leaveInMinutes: minsUntilTomorrow - trailheadBufferMin,
            isUrgent: false,
            eventHourLocal: firstLight
        )
    }

    public func currentLocalHour() -> Double {
        let sec = (Date().timeIntervalSince1970 + Double(utcOffsetSeconds)).truncatingRemainder(dividingBy: 86400.0)
        return (sec < 0 ? sec + 86400.0 : sec) / 3600.0
    }

    public func apiClient() -> PhotoPlannerAPI {
        PhotoPlannerAPI(baseURLString: apiURL)
    }

    // MARK: - Sync & Fetch Actions

    public func syncAndRefreshAll() async {
        isLoading = true
        defer { isLoading = false }

        let api = apiClient()
        do {
            let syncRes = try await api.fetchMacSyncState()
            if !syncRes.value.trip_stops.isEmpty {
                stops = syncRes.value.trip_stops
                if !stops.contains(where: { $0.id == activeStopId }) {
                    activeStopId = stops[0].id
                }
            }
            savedShots = syncRes.value.saved_shots
            syncMode = syncRes.fromCache ? .offlineCache : .live
            lastSyncedAt = syncRes.timestamp
        } catch {
            if syncMode != .offlineCache {
                syncMode = .demo
            }
        }

        await refreshActiveStop()
        await refreshTripMatrix()
    }

    public func selectStop(_ stop: SyncedTripStop) {
        activeStopId = stop.id
        Task { await refreshActiveStop() }
    }

    public func jumpToWindow(_ row: TripMatrixResponse.Row) {
        if let existing = stops.first(where: { $0.name.caseInsensitiveCompare(row.stop_name) == .orderedSame }) {
            activeStopId = existing.id
        }
        if let parsed = Self.isoFormatter.date(from: row.date_str) {
            selectedDate = parsed
        }
        selectedTab = 0
        Task { await refreshActiveStop() }
    }

    public func refreshActiveStop() async {
        let api = apiClient()
        let stop = activeStop
        let date = dateStr
        let hr = Calendar.current.component(.hour, from: Date())

        async let briefTask = try? api.fetchBrief(stop: stop, dateStr: date, hour: hr)
        async let vantageTask = try? api.fetchVantages(stop: stop, dateStr: date, hour: hr, archetype: targetArchetype)
        async let trailsTask = try? api.fetchTrails(stop: stop)
        async let trailheadsTask = try? api.fetchTrailheadsNear(stop: stop)
        async let webcamsTask = try? api.fetchWebcams(stop: stop)
        async let astroTask = try? api.fetchAstro(stop: stop, dateStr: date)

        let (bRes, vRes, tRes, thRes, wRes, aRes) = await (briefTask, vantageTask, trailsTask, trailheadsTask, webcamsTask, astroTask)
        if let bRes {
            brief = bRes.value
            syncMode = bRes.fromCache ? .offlineCache : .live
            lastSyncedAt = bRes.timestamp
        } else if brief?.lat != stop.lat {
            brief = FieldSampleData.sampleBrief(for: stop, dateStr: date)
        }

        if let vRes {
            vantagesResponse = vRes.value
            selectedVantageId = vRes.value.vantages.first?.id
        } else if vantagesResponse?.target_lat != stop.lat {
            let fallback = FieldSampleData.sampleVantages(for: stop, dateStr: date)
            vantagesResponse = fallback
            selectedVantageId = fallback.vantages.first?.id
        }

        if let tRes {
            trails = tRes.value
        } else {
            trails = FieldSampleData.sampleTrails(for: stop)
        }

        if let thRes {
            trailheads = thRes.value
        } else {
            trailheads = FieldSampleData.sampleTrailheads(for: stop)
        }

        if let wRes {
            webcams = wRes.value
        } else {
            webcams = []
        }

        if let aRes {
            astroReport = aRes.value
        } else {
            astroReport = FieldSampleData.sampleAstro(for: stop, dateStr: date)
        }

        publishWidgetSnapshot()
    }

    /// Syncs a selected trailhead's Tobler hike duration (+20 min tripod/setup buffer) into Departure Countdown.
    public func applyTrailheadApproach(name: String, hikeMinutes: Int) {
        let total = max(15, min(240, hikeMinutes + 20))
        trailheadBufferMin = total
        activeApproachName = name
        publishWidgetSnapshot()
        showToast("Departure buffer set to \(total)m (\(name))")
    }

    public func addStopFromTrailhead(_ th: TrailheadPoi) async {
        let newStop = SyncedTripStop(
            id: "th_\(Int(Date().timeIntervalSince1970))",
            name: th.name,
            region: th.nearest_trail_name ?? th.source,
            lat: th.lat,
            lon: th.lon,
            elev_m: th.elevation_m
        )
        stops.append(newStop)
        activeStopId = newStop.id
        if let mins = th.estimated_hike_minutes {
            trailheadBufferMin = max(15, min(240, mins + 20))
            activeApproachName = th.name
        }
        await pushStopsToMac()
        await refreshActiveStop()
        await refreshTripMatrix()
        showToast("Added trailhead \(th.name) & synced")
    }

    public func refreshTripMatrix() async {
        let api = apiClient()
        if let mRes = try? await api.fetchTripMatrix(stops: stops, targetArchetype: targetArchetype) {
            matrix = mRes.value
            if !mRes.fromCache {
                syncMode = .live
                lastSyncedAt = mRes.timestamp
            }
        } else if matrix == nil {
            matrix = FieldSampleData.sampleTripMatrix(stops: stops, dateStr: dateStr)
        }
    }

    public func refreshRegionalHunt() async {
        let api = apiClient()
        let stop = activeStop
        if let hRes = try? await api.fetchRegionalHunt(
            around: stop,
            dateStr: dateStr,
            phase: huntPhase,
            radiusMiles: 150,
            archetype: targetArchetype
        ) {
            huntReport = hRes.value
        } else {
            huntReport = FieldSampleData.sampleHunt(around: stop, dateStr: dateStr, phase: huntPhase)
        }
    }

    public func addStopFromHunt(_ spot: RegionalHuntReport.Spot) async {
        if let existing = stops.first(where: { $0.name.caseInsensitiveCompare(spot.name) == .orderedSame }) {
            activeStopId = existing.id
            selectedTab = 0
            await refreshActiveStop()
            showToast("Switched to \(existing.name)")
            return
        }
        let newStop = SyncedTripStop(
            id: "hunt_\(spot.id)",
            name: spot.name,
            region: spot.state.isEmpty ? "Light Hunt" : spot.state,
            lat: spot.lat,
            lon: spot.lon,
            elev_m: spot.elev_m
        )
        stops.append(newStop)
        activeStopId = newStop.id
        await pushStopsToMac()
        await refreshActiveStop()
        await refreshTripMatrix()
        showToast("Added \(spot.name) to Trip & synced")
    }

    /// Pre-downloads forecasts (3 days), 3D vantages + 360° horizon rings, trails, astro, and 7-day matrix
    /// for every synced trip stop so Airplane Mode backcountry shoots have full data on disk.
    public func downloadOfflineBackcountryPack() async {
        guard !isDownloadingOfflinePack else { return }
        isDownloadingOfflinePack = true
        offlinePackProgress = 0.02
        defer { isDownloadingOfflinePack = false }

        let api = apiClient()
        let cal = Calendar.current
        let today = Date()
        let targetDates: [String] = (0..<3).compactMap { offset in
            cal.date(byAdding: .day, value: offset, to: today).map { Self.isoFormatter.string(from: $0) }
        }
        let totalSteps = Double(max(1, stops.count * (targetDates.count + 3) + 1))
        var doneSteps = 0.0
        var cachedCount = 0

        for stop in stops {
            for d in targetDates {
                offlinePackStatus = "Caching \(stop.name) forecast (\(d))..."
                if (try? await api.fetchBrief(stop: stop, dateStr: d, hour: 17)) != nil {
                    cachedCount += 1
                }
                doneSteps += 1
                offlinePackProgress = min(0.98, doneSteps / totalSteps)
            }
            offlinePackStatus = "Caching \(stop.name) 3D vantages & ridge ring..."
            if (try? await api.fetchVantages(stop: stop, dateStr: dateStr, hour: 17, archetype: nil)) != nil {
                cachedCount += 1
            }
            doneSteps += 1
            offlinePackProgress = min(0.98, doneSteps / totalSteps)

            offlinePackStatus = "Caching \(stop.name) trails, trailheads & astro..."
            if (try? await api.fetchTrails(stop: stop)) != nil { cachedCount += 1 }
            if (try? await api.fetchTrailheadsNear(stop: stop)) != nil { cachedCount += 1 }
            doneSteps += 1
            if (try? await api.fetchAstro(stop: stop, dateStr: dateStr)) != nil { cachedCount += 1 }
            doneSteps += 1
            offlinePackProgress = min(0.98, doneSteps / totalSteps)
        }

        offlinePackStatus = "Caching 7-day trip matrix..."
        if (try? await api.fetchTripMatrix(stops: stops, targetArchetype: targetArchetype)) != nil {
            cachedCount += 1
        }
        offlinePackProgress = 1.0
        lastOfflinePackAt = Date()
        offlinePackStatus = cachedCount > 0
            ? "Downloaded \(cachedCount) backcountry payloads"
            : "Server unreachable — using offline ephemeris & prior cache"
        showToast(cachedCount > 0 ? "Offline Pack ready (\(cachedCount) items)" : "Connect to Mac server to download live pack")
    }

    public func publishWidgetSnapshot() {
        let stop = activeStop
        let dominant = brief?.verdict.light_archetypes?.dominant ?? .filteredGold
        let peak = nextDepartureCountdown
        let snap = FieldWidgetSnapshot(
            spotName: stop.name,
            region: stop.region,
            score: brief?.verdict.light_quality_score ?? 80,
            archetypeCode: dominant.rawValue,
            archetypeLabel: dominant.label,
            archetypeSymbol: dominant.sfSymbol,
            headline: brief?.verdict.headline ?? "Golden Light Window",
            conditionsPill: brief?.verdict.conditions_pill ?? "",
            horizonGatePct: brief?.verdict.why_score?.horizon_gate_pct ?? 75,
            nextPeakTitle: peak?.title ?? "Golden Peak",
            nextPeakClock: peak?.targetClockLabel ?? "5:00 PM",
            updatedAt: Date()
        )
        snap.save()
        WidgetCenter.shared.reloadAllTimelines()
    }

    public func addSpotFromSearch(_ place: PlaceSearchResult) async {
        let newStop = SyncedTripStop(
            id: "ios_\(Int(Date().timeIntervalSince1970))",
            name: place.name,
            region: place.regionLabel.isEmpty ? "Added on iPhone" : place.regionLabel,
            lat: place.lat,
            lon: place.lon,
            elev_m: place.elevation_m
        )
        stops.append(newStop)
        activeStopId = newStop.id
        await pushStopsToMac()
        await refreshActiveStop()
        await refreshTripMatrix()
        showToast("Added \(place.name) & synced to Mac")
    }

    public func removeStop(at offsets: IndexSet) {
        guard stops.count > 1 else { return }
        stops.remove(atOffsets: offsets)
        if !stops.contains(where: { $0.id == activeStopId }) {
            activeStopId = stops[0].id
        }
        Task {
            await pushStopsToMac()
            await refreshActiveStop()
            await refreshTripMatrix()
        }
    }

    public func handleDeepLink(_ url: URL) {
        guard url.scheme?.lowercased() == "photoplanner" else { return }
        let comps = URLComponents(url: url, resolvingAgainstBaseURL: false)
        guard let items = comps?.queryItems,
              let latStr = items.first(where: { $0.name == "lat" })?.value,
              let lonStr = items.first(where: { $0.name == "lon" })?.value,
              let lat = Double(latStr),
              let lon = Double(lonStr)
        else { return }
        let name = items.first(where: { $0.name == "name" })?.value ?? "Shared Spot"
        let elev = Double(items.first(where: { $0.name == "elev_m" })?.value ?? "") ?? 1500.0
        let stop = SyncedTripStop(id: "link_\(Int(Date().timeIntervalSince1970))", name: name, region: "Deep Link", lat: lat, lon: lon, elev_m: elev)
        stops.insert(stop, at: 0)
        activeStopId = stop.id
        selectedTab = 0
        Task { await refreshActiveStop() }
        showToast("Opened \(name)")
    }

    public func logFieldReport(outcome: String, crowd: String) async {
        let payload = FieldReportPayload(
            spot_name: activeStop.name,
            lat: activeStop.lat,
            lon: activeStop.lon,
            date_str: dateStr,
            outcome: outcome,
            crowd: crowd
        )
        do {
            let summary = try await apiClient().submitFieldReport(payload)
            showToast("Logged \(outcome.capitalized) (\(summary.total_reports) total reports)")
        } catch {
            showToast("Saved locally (connect to Mac server to upload)")
        }
    }

    public func scheduleDepartureReminder(title: String, eventHourLocal: Double) async {
        let center = UNUserNotificationCenter.current()
        let granted = (try? await center.requestAuthorization(options: [.alert, .sound, .badge])) ?? false
        guard granted else {
            showToast("Enable Notifications in iOS Settings for departure alerts")
            return
        }

        let triggerHour = max(0.0, eventHourLocal - Double(trailheadBufferMin) / 60.0)
        let hr = Int(floor(triggerHour)) % 24
        let min = Int(((triggerHour - floor(triggerHour)) * 60.0).rounded()) % 60

        var dc = Calendar.current.dateComponents([.year, .month, .day], from: selectedDate)
        dc.hour = hr
        dc.minute = min

        let content = UNMutableNotificationContent()
        content.title = "Time to Head Out · \(activeStop.name)"
        content.body = "\(title) begins at \(SolarMath.formatClockHour(eventHourLocal)). Grab your tripod & lenses!"
        content.sound = .default

        let trigger = UNCalendarNotificationTrigger(dateMatching: dc, repeats: false)
        let req = UNNotificationRequest(identifier: "pp_depart_\(activeStop.id)_\(dateStr)", content: content, trigger: trigger)
        do {
            try await center.add(req)
            showToast("Reminder set for \(SolarMath.formatClockHour(triggerHour))")
        } catch {
            showToast("Could not schedule reminder")
        }
    }

    private func pushStopsToMac() async {
        let payload = DesktopSyncPayload(trip_stops: stops, saved_shots: savedShots)
        if let updated = try? await apiClient().pushMacSyncState(payload) {
            stops = updated.trip_stops.isEmpty ? stops : updated.trip_stops
            savedShots = updated.saved_shots
            syncMode = .live
            lastSyncedAt = Date()
        }
    }

    public func showToast(_ msg: String) {
        withAnimation(.easeInOut(duration: 0.2)) {
            toastMessage = msg
        }
        Task {
            try? await Task.sleep(for: .seconds(2.8))
            if toastMessage == msg {
                withAnimation(.easeInOut(duration: 0.25)) {
                    toastMessage = nil
                }
            }
        }
    }
}
