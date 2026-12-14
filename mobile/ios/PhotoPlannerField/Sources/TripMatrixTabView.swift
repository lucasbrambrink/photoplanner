import SwiftUI

public struct TripMatrixTabView: View {
    @EnvironmentObject private var store: FieldStore
    @Environment(\.openURL) private var openURL
    @State private var showAddSpot = false
    @State private var tabMode: Int = 0 // 0 = My Trip (7d), 1 = Light Hunt (150 mi)

    private var themeBg: Color { Color(red: 0.04, green: 0.055, blue: 0.095) }
    private var cardBg: Color { Color(red: 0.085, green: 0.11, blue: 0.175) }

    public init() {}

    public var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    Picker("Mode", selection: $tabMode) {
                        Text("My Trip (7d)").tag(0)
                        Text("Light Hunt (150 mi)").tag(1)
                    }
                    .pickerStyle(.segmented)
                    .onChange(of: tabMode) { _, newVal in
                        if newVal == 1 {
                            Task { await store.refreshRegionalHunt() }
                        }
                    }

                    archetypeFilterBar

                    if tabMode == 0 {
                        if let alerts = store.matrix?.alerts, !alerts.isEmpty {
                            alertsCarousel(alerts)
                        }

                        rankedWindowsSection

                        syncedStopsSection

                        if !store.savedShots.isEmpty {
                            savedShotsSection
                        }
                    } else {
                        regionalHuntSection
                    }
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 12)
            }
            .background(themeBg.ignoresSafeArea())
            .refreshable {
                if tabMode == 0 {
                    await store.refreshTripMatrix()
                } else {
                    await store.refreshRegionalHunt()
                }
            }
            .navigationTitle(tabMode == 0 ? "7-Day Trip Matrix" : "Regional Light Hunt")
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button {
                        showAddSpot = true
                    } label: {
                        Label("Add", systemImage: "plus.circle.fill")
                            .foregroundStyle(.yellow)
                    }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Rescan") {
                        Task {
                            if tabMode == 0 {
                                await store.refreshTripMatrix()
                            } else {
                                await store.refreshRegionalHunt()
                            }
                        }
                    }
                    .foregroundStyle(.yellow)
                }
            }
            .sheet(isPresented: $showAddSpot) {
                AddSpotSearchSheet()
                    .environmentObject(store)
            }
        }
    }

    // MARK: - Archetype Filter Chips

    private var archetypeFilterBar: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("TARGET LIGHT ARCHETYPE")
                .font(.caption2.weight(.bold))
                .foregroundStyle(.secondary)
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    filterChip(title: "Any Light", symbol: "sparkles", tint: .yellow, selected: store.targetArchetype == nil) {
                        store.targetArchetype = nil
                        Task {
                            if tabMode == 0 {
                                await store.refreshTripMatrix()
                            } else {
                                await store.refreshRegionalHunt()
                            }
                        }
                    }
                    ForEach(LightArchetypeId.allCases) { arch in
                        filterChip(
                            title: arch.shortLabel,
                            symbol: arch.sfSymbol,
                            tint: arch.tintColor,
                            selected: store.targetArchetype == arch
                        ) {
                            store.targetArchetype = arch
                            Task {
                                if tabMode == 0 {
                                    await store.refreshTripMatrix()
                                } else {
                                    await store.refreshRegionalHunt()
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private func filterChip(title: String, symbol: String, tint: Color, selected: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(title, systemImage: symbol)
                .font(.caption.weight(.semibold))
                .padding(.horizontal, 11)
                .padding(.vertical, 7)
                .background(selected ? tint : cardBg, in: Capsule())
                .foregroundStyle(selected ? .black : .white)
                .overlay(
                    Capsule().stroke(selected ? .clear : tint.opacity(0.3), lineWidth: 1)
                )
        }
    }

    // MARK: - Proactive Alerts Carousel

    private func alertsCarousel(_ alerts: [TripMatrixResponse.Alert]) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Label("Proactive Shoot Alerts", systemImage: "bell.badge.fill")
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(.orange)

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 10) {
                    ForEach(alerts.prefix(6)) { alert in
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text(alert.priority)
                                    .font(.caption2.bold())
                                    .padding(.horizontal, 7)
                                    .padding(.vertical, 2)
                                    .background(alert.priority == "HIGH" ? Color.orange : Color.cyan, in: Capsule())
                                    .foregroundStyle(.black)
                                Spacer()
                                Text("\(alert.score)/100")
                                    .font(.caption.bold().monospacedDigit())
                                    .foregroundStyle(.yellow)
                            }
                            Text(alert.title)
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(.white)
                                .lineLimit(2)
                            Text(alert.detail)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                                .lineLimit(2)
                            HStack {
                                Spacer()
                                if let ics = alert.ics_url, let url = store.apiClient().absoluteURL(forRelativePath: ics) {
                                    Button {
                                        openURL(url)
                                    } label: {
                                        Label("Calendar", systemImage: "calendar.badge.plus")
                                            .font(.caption2.weight(.semibold))
                                            .foregroundStyle(.cyan)
                                    }
                                }
                            }
                        }
                        .padding(12)
                        .frame(width: 245, alignment: .leading)
                        .background(cardBg, in: RoundedRectangle(cornerRadius: 14))
                        .overlay(
                            RoundedRectangle(cornerRadius: 14)
                                .stroke(Color.orange.opacity(0.32), lineWidth: 1)
                        )
                    }
                }
            }
        }
    }

    // MARK: - Ranked 7-Day Shoot Windows

    private var rankedWindowsSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("TOP WINDOWS ACROSS \(store.stops.count) STOPS")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(.secondary)
                Spacer()
                if let total = store.matrix?.total_evaluated {
                    Text("\(total) evaluated")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            }

            ForEach(Array((store.matrix?.best_windows ?? []).prefix(14))) { row in
                Button {
                    store.jumpToWindow(row)
                } label: {
                    HStack(spacing: 12) {
                        VStack(spacing: 2) {
                            Image(systemName: row.isSunrise ? "sunrise.fill" : "sunset.fill")
                                .foregroundStyle(row.isSunrise ? .orange : .pink)
                                .font(.title3)
                            Text(row.isSunrise ? "AM" : "PM")
                                .font(.system(size: 9, weight: .bold))
                                .foregroundStyle(.secondary)
                        }
                        .frame(width: 34)

                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 6) {
                                Text(row.stop_name)
                                    .font(.subheadline.weight(.semibold))
                                    .foregroundStyle(.white)
                                Text("· \(row.date_str)")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                            if let arch = row.dominant_archetype {
                                HStack(spacing: 5) {
                                    Image(systemName: arch.sfSymbol)
                                        .font(.caption2)
                                    Text(arch.label)
                                        .font(.caption2.weight(.semibold))
                                    if let pct = row.dominant_archetype_pct, pct > 0 {
                                        Text("(\(pct)%)")
                                            .font(.caption2)
                                    }
                                }
                                .foregroundStyle(arch.tintColor)
                            }
                            Text(row.headline)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                        }

                        Spacer()

                        VStack(alignment: .trailing, spacing: 6) {
                            Text("\(row.score)")
                                .font(.headline.bold().monospacedDigit())
                                .padding(.horizontal, 9)
                                .padding(.vertical, 3)
                                .background(scoreColor(row.score).opacity(0.2), in: Capsule())
                                .foregroundStyle(scoreColor(row.score))

                            if let ics = row.ics_url, let url = store.apiClient().absoluteURL(forRelativePath: ics) {
                                Button {
                                    openURL(url)
                                } label: {
                                    Image(systemName: "calendar.badge.plus")
                                        .font(.caption)
                                        .foregroundStyle(.cyan)
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }
                    .padding(12)
                    .background(cardBg, in: RoundedRectangle(cornerRadius: 14))
                }
                .buttonStyle(.plain)
            }
        }
    }

    // MARK: - Synced Mac Stops & Saved Shots

    private var syncedStopsSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("SYNCED MAC TRIP STOPS")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(.secondary)
                Spacer()
                Button("+ Add Stop") {
                    showAddSpot = true
                }
                .font(.caption.weight(.semibold))
                .foregroundStyle(.yellow)
            }

            ForEach(Array(store.stops.enumerated()), id: \.element.id) { idx, stop in
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(stop.name).font(.subheadline.weight(.semibold)).foregroundStyle(.white)
                        Text(String(format: "%@ · %d ft · %.3f, %.3f", stop.region, stop.elevationFeet, stop.lat, stop.lon))
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    if store.stops.count > 1 {
                        Button(role: .destructive) {
                            store.removeStop(at: IndexSet(integer: idx))
                        } label: {
                            Image(systemName: "trash")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                .padding(10)
                .background(cardBg, in: RoundedRectangle(cornerRadius: 12))
            }
        }
    }

    private var savedShotsSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("SYNCED MAC SAVED SHOTS")
                .font(.caption2.weight(.bold))
                .foregroundStyle(.secondary)

            ForEach(store.savedShots) { shot in
                HStack {
                    Image(systemName: "camera.viewfinder")
                        .foregroundStyle(.purple)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(shot.name).font(.subheadline.weight(.semibold)).foregroundStyle(.white)
                        Text(String(format: "%@ · %@ · %@ · %.0fmm", shot.location_name, shot.date_str, SolarMath.formatClockHour(shot.local_hour), shot.focal_mm))
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                }
                .padding(10)
                .background(cardBg, in: RoundedRectangle(cornerRadius: 12))
            }
        }
    }

    private var regionalHuntSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("BEST LIGHT WITHIN 150 MI OF \(store.activeStop.name.uppercased())")
                        .font(.caption2.weight(.bold))
                        .foregroundStyle(.secondary)
                    if let rep = store.huntReport {
                        Text("\(rep.scope_label) · \(rep.date_str) · \(rep.phase)")
                            .font(.caption2)
                            .foregroundStyle(.cyan)
                    }
                }
                Spacer()
                Picker("Phase", selection: $store.huntPhase) {
                    Text("Sunrise").tag("sunrise")
                    Text("Sunset").tag("sunset")
                }
                .pickerStyle(.segmented)
                .frame(width: 150)
                .onChange(of: store.huntPhase) { _, _ in
                    Task { await store.refreshRegionalHunt() }
                }
            }

            ForEach(Array((store.huntReport?.spots ?? []).prefix(12))) { spot in
                VStack(alignment: .leading, spacing: 8) {
                    HStack(alignment: .top) {
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 6) {
                                Text(spot.name)
                                    .font(.headline)
                                    .foregroundStyle(.white)
                                if !spot.state.isEmpty {
                                    Text(spot.state)
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                            }
                            Text(String(format: "%.0f mi away · %.0f°F · %d%% clouds", spot.distance_miles, spot.temp_f, Int(spot.cloud_pct.rounded())))
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        Text("\(spot.scoreInt)/100")
                            .font(.headline.bold().monospacedDigit())
                            .padding(.horizontal, 10)
                            .padding(.vertical, 4)
                            .background(scoreColor(spot.scoreInt).opacity(0.2), in: Capsule())
                            .foregroundStyle(scoreColor(spot.scoreInt))
                    }

                    if let arch = spot.dominant_archetype {
                        HStack(spacing: 5) {
                            Image(systemName: arch.sfSymbol).font(.caption2)
                            Text("\(arch.label)\(spot.dominant_archetype_pct.map { " (\($0)%)" } ?? "")")
                                .font(.caption2.weight(.semibold))
                            if let gate = spot.corridor_gate_open_pct {
                                Text(String(format: "· Gate %.0f%%", gate))
                                    .font(.caption2)
                                    .foregroundStyle(.cyan)
                            }
                        }
                        .foregroundStyle(arch.tintColor)
                    }

                    Text(spot.causal_note)
                        .font(.caption)
                        .foregroundStyle(.white.opacity(0.88))

                    HStack {
                        if let hike = spot.signature_hike_name, !hike.isEmpty {
                            Label(
                                String(format: "%@ (%.1f mi · +%d ft)", hike, spot.signature_hike_rt_mi ?? 0, spot.signature_gain_ft ?? 0),
                                systemImage: "figure.hiking"
                            )
                            .font(.caption2)
                            .foregroundStyle(.green)
                            .lineLimit(1)
                        }
                        Spacer()
                        Button {
                            Task { await store.addStopFromHunt(spot) }
                        } label: {
                            Label("Add to Trip", systemImage: "plus.circle.fill")
                                .font(.caption.weight(.semibold))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 5)
                                .background(Color.yellow, in: Capsule())
                                .foregroundStyle(.black)
                        }
                    }
                }
                .padding(12)
                .background(cardBg, in: RoundedRectangle(cornerRadius: 14))
            }
        }
    }

    private func scoreColor(_ score: Int) -> Color {
        if score >= 82 { return .yellow }
        if score >= 68 { return .cyan }
        return .secondary
    }
}
