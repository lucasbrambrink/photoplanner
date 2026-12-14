import SwiftUI

@main
struct PhotoPlannerFieldApp: App {
    var body: some Scene {
        WindowGroup {
            FieldRootView()
                .preferredColorScheme(.dark)
        }
    }
}

struct FieldRootView: View {
    @AppStorage("pp_api_url") private var apiURL: String = "http://localhost:8787"
    @State private var stops: [SyncedTripStop] = [
        SyncedTripStop(id: "hd", name: "Half Dome", region: "Yosemite, CA", lat: 37.7459, lon: -119.5332, elev_m: 2694),
        SyncedTripStop(id: "mh", name: "Marin Headlands", region: "San Francisco, CA", lat: 37.8266, lon: -122.4995, elev_m: 281),
        SyncedTripStop(id: "gt", name: "Grand Teton", region: "Jackson Hole, WY", lat: 43.7412, lon: -110.8024, elev_m: 2100),
    ]
    @State private var activeStopIdx: Int = 0
    @State private var brief: FieldForecastBrief?
    @State private var matrix: TripMatrixResponse?
    @State private var vantages: [VantagesResponse.Vantage] = []
    @State private var statusText: String = "Ready"

    private var activeStop: SyncedTripStop {
        stops.indices.contains(activeStopIdx) ? stops[activeStopIdx] : stops[0]
    }

    private var todayStr: String {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd"
        return f.string(from: Date())
    }

    var body: some View {
        TabView {
            briefTab
                .tabItem { Label("Brief", systemImage: "sun.horizon.fill") }

            tripTab
                .tabItem { Label("Trip 7d", systemImage: "calendar") }

            vantagesTab
                .tabItem { Label("Vantages", systemImage: "mountain.2.fill") }

            SunCompassView(
                sunAzimuthDeg: brief?.sun_azimuth_deg ?? 245.0,
                sunElevationDeg: brief?.sun_elevation_deg ?? 4.0,
                targetName: activeStop.name
            )
            .tabItem { Label("Compass", systemImage: "safari.fill") }
        }
        .tint(.yellow)
        .task { await syncAndRefresh() }
    }

    private var briefTab: some View {
        NavigationStack {
            List {
                Section("Synced Mac Stops (\(statusText))") {
                    Picker("Active Spot", selection: $activeStopIdx) {
                        ForEach(stops.indices, id: \.self) { idx in
                            Text(stops[idx].name).tag(idx)
                        }
                    }
                    .onChange(of: activeStopIdx) { _, _ in
                        Task { await loadBriefAndVantages() }
                    }
                }

                if let b = brief {
                    Section("Light Verdict · \(b.verdict.light_quality_score)/100") {
                        Text(b.verdict.headline).font(.headline).foregroundStyle(.yellow)
                        Text(b.verdict.conditions_pill).font(.caption).foregroundStyle(.secondary)
                        Text(b.verdict.brief_line).font(.subheadline)
                        if let oro = b.orographic_adjustment?.summary {
                            Text("Orographic: \(oro)").font(.caption).foregroundStyle(.cyan)
                        }
                    }

                    if let arch = b.verdict.light_archetypes {
                        Section("7-Archetype Probabilities") {
                            ForEach(arch.ranked.prefix(4)) { a in
                                HStack {
                                    Text(a.label ?? a.code ?? "Light")
                                    Spacer()
                                    Text("\(a.prob_pct)%").monospacedDigit().foregroundStyle(.yellow)
                                }
                            }
                        }
                    }
                }

                Section("Mac Sync Server (`pp-api`)") {
                    TextField("http://my-mac.local:8787", text: $apiURL)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    Button("Sync with Mac & Refresh") {
                        Task { await syncAndRefresh() }
                    }
                }
            }
            .navigationTitle("PhotoPlanner Field")
        }
    }

    private var tripTab: some View {
        NavigationStack {
            List {
                ForEach(matrix?.best_windows.prefix(12) ?? []) { row in
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text(row.stop_name).font(.headline)
                            Spacer()
                            Text("\(row.score)/100").bold().foregroundStyle(.yellow)
                        }
                        Text("\(row.date_str) · \(row.phase) · \(row.dominant_archetype ?? row.headline)")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .navigationTitle("7-Day Trip Matrix")
            .toolbar {
                Button("Scan") { Task { await loadMatrix() } }
            }
        }
    }

    private var vantagesTab: some View {
        NavigationStack {
            List {
                ForEach(vantages.prefix(8)) { v in
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("#\(v.rank) \(v.label)").font(.headline)
                            Spacer()
                            Text("\(v.score)/100").bold().foregroundStyle(.yellow)
                        }
                        Text(String(format: "%dmm · %@ · %.1f mi", v.recommended_focal_mm, v.light_angle_label, v.dist_to_subject_mi))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Text(v.reason).font(.caption2)
                    }
                }
            }
            .navigationTitle("3D Vantages")
            .toolbar {
                Button("Solve") { Task { await loadBriefAndVantages() } }
            }
        }
    }

    private func syncAndRefresh() async {
        let api = PhotoPlannerAPI(baseURLString: apiURL)
        do {
            let sync = try await api.fetchMacSyncState()
            if !sync.trip_stops.isEmpty {
                stops = sync.trip_stops
                activeStopIdx = min(activeStopIdx, stops.count - 1)
            }
            statusText = "Synced"
        } catch {
            statusText = "Offline Cache"
        }
        await loadBriefAndVantages()
        await loadMatrix()
    }

    private func loadBriefAndVantages() async {
        let api = PhotoPlannerAPI(baseURLString: apiURL)
        let hr = Calendar.current.component(.hour, from: Date())
        if let b = try? await api.fetchBrief(stop: activeStop, dateStr: todayStr, hour: hr) {
            brief = b
        }
        if let v = try? await api.fetchVantages(stop: activeStop, dateStr: todayStr) {
            vantages = v.vantages
        }
    }

    private func loadMatrix() async {
        let api = PhotoPlannerAPI(baseURLString: apiURL)
        if let m = try? await api.fetchTripMatrix(stops: stops, targetArchetype: nil) {
            matrix = m
        }
    }
}
