import Charts
import SwiftUI

public struct BriefTabView: View {
    @EnvironmentObject private var store: FieldStore
    @Environment(\.openURL) private var openURL
    @State private var showSettings = false
    @State private var showAddSpot = false
    @State private var showReportSheet = false
    @State private var showToolsSheet = false
    @State private var selectedWebcam: WebcamCandidate?

    private var themeBg: Color { Color(red: 0.04, green: 0.055, blue: 0.095) }
    private var cardBg: Color { Color(red: 0.085, green: 0.11, blue: 0.175) }

    public init() {}

    public var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 14) {
                    spotPickerStrip
                    syncStatusBar

                    if let brief = store.brief {
                        heroVerdictCard(brief)
                    }

                    if let countdown = store.nextDepartureCountdown {
                        departureCountdownCard(countdown)
                    }

                    if let script = store.vantagesResponse?.light_script {
                        lightScriptChartCard(script: script, gateHourly: store.brief?.hourly_gate_trans_pct)
                    }

                    if let astro = store.astroReport {
                        astroSummaryCard(astro)
                    }

                    if !store.webcams.isEmpty {
                        webcamsStrip(store.webcams)
                    }

                    if let brief = store.brief {
                        if let why = brief.verdict.why_score {
                            whyScoreCard(why: why, orographic: brief.orographic_adjustment)
                        }
                        if let arch = brief.verdict.light_archetypes {
                            archetypeBreakdownCard(arch)
                        }
                    }

                    fieldActionsFooter
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 12)
            }
            .background(themeBg.ignoresSafeArea())
            .refreshable {
                await store.syncAndRefreshAll()
            }
            .navigationTitle("Field Brief")
            .navigationBarTitleDisplayMode(.large)
            .toolbar {
                ToolbarItemGroup(placement: .topBarLeading) {
                    Button {
                        showAddSpot = true
                    } label: {
                        Image(systemName: "plus.circle.fill")
                            .foregroundStyle(.yellow)
                    }
                    .accessibilityLabel("Add Spot")

                    Button {
                        showToolsSheet = true
                    } label: {
                        Image(systemName: "camera.aperture")
                            .foregroundStyle(.cyan)
                    }
                    .accessibilityLabel("Field Toolkit")
                }
                ToolbarItemGroup(placement: .topBarTrailing) {
                    DatePicker(
                        "",
                        selection: $store.selectedDate,
                        displayedComponents: .date
                    )
                    .labelsHidden()
                    .tint(.yellow)
                    .onChange(of: store.selectedDate) { _, _ in
                        Task { await store.refreshActiveStop() }
                    }

                    Button {
                        showSettings = true
                    } label: {
                        Image(systemName: "slider.horizontal.3")
                            .foregroundStyle(.secondary)
                    }
                    .accessibilityLabel("Server Settings")
                }
            }
            .sheet(isPresented: $showSettings) {
                MacSyncSettingsSheet()
                    .environmentObject(store)
            }
            .sheet(isPresented: $showAddSpot) {
                AddSpotSearchSheet()
                    .environmentObject(store)
            }
            .sheet(isPresented: $showReportSheet) {
                FieldReportSheet()
                    .environmentObject(store)
            }
            .sheet(isPresented: $showToolsSheet) {
                FieldToolsView()
                    .environmentObject(store)
            }
            .sheet(item: $selectedWebcam) { cam in
                WebcamLightboxSheet(cam: cam)
            }
        }
    }

    // MARK: - Spot Selector Strip

    private var spotPickerStrip: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(store.stops) { stop in
                    let isSelected = stop.id == store.activeStop.id
                    Button {
                        store.selectStop(stop)
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: isSelected ? "mappin.circle.fill" : "mountain.2")
                                .font(.caption)
                            Text(stop.name)
                                .font(.subheadline.weight(isSelected ? .semibold : .regular))
                        }
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                        .background(
                            Capsule()
                                .fill(isSelected ? Color.yellow : cardBg)
                        )
                        .foregroundStyle(isSelected ? Color.black : Color.white)
                        .overlay(
                            Capsule()
                                .stroke(isSelected ? Color.clear : Color.white.opacity(0.1), lineWidth: 1)
                        )
                    }
                }
            }
        }
    }

    private var syncStatusBar: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(syncDotColor)
                .frame(width: 8, height: 8)
            Text(store.syncMode.rawValue)
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
            if let synced = store.lastSyncedAt {
                Text("· \(synced, style: .relative) ago")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Text("\(store.activeStop.elevationFeet) ft · \(store.activeStop.region)")
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
        .padding(.horizontal, 4)
    }

    private var syncDotColor: Color {
        switch store.syncMode {
        case .live: return .green
        case .offlineCache: return .orange
        case .demo: return .cyan
        }
    }

    // MARK: - Hero Verdict Card

    private func heroVerdictCard(_ brief: FieldForecastBrief) -> some View {
        let score = brief.verdict.light_quality_score
        let dominant = brief.verdict.light_archetypes?.dominant ?? .filteredGold

        return VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .center, spacing: 14) {
                ZStack {
                    Circle()
                        .stroke(Color.white.opacity(0.12), lineWidth: 7)
                    Circle()
                        .trim(from: 0, to: CGFloat(max(0, min(100, score))) / 100.0)
                        .stroke(
                            AngularGradient(
                                colors: [dominant.tintColor.opacity(0.65), dominant.tintColor, .yellow],
                                center: .center
                            ),
                            style: StrokeStyle(lineWidth: 7, lineCap: .round)
                        )
                        .rotationEffect(.degrees(-90))
                    VStack(spacing: 0) {
                        Text("\(score)")
                            .font(.title2.bold().monospacedDigit())
                        Text("/100")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                }
                .frame(width: 68, height: 68)

                VStack(alignment: .leading, spacing: 5) {
                    HStack(spacing: 6) {
                        Label(dominant.label, systemImage: dominant.sfSymbol)
                            .font(.caption.weight(.semibold))
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(dominant.tintColor.opacity(0.2), in: Capsule())
                            .foregroundStyle(dominant.tintColor)

                        if let pct = brief.verdict.light_archetypes?.dominant_prob_pct {
                            Text("\(pct)%")
                                .font(.caption.bold().monospacedDigit())
                                .foregroundStyle(dominant.tintColor)
                        }
                    }

                    Text(brief.verdict.headline)
                        .font(.headline)
                        .foregroundStyle(.white)

                    Text(brief.verdict.conditions_pill)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
            }

            Text(brief.verdict.brief_line)
                .font(.subheadline)
                .foregroundStyle(.white.opacity(0.9))

            if let p10 = brief.verdict.light_p10_pct,
               let p50 = brief.verdict.light_p50_pct,
               let p90 = brief.verdict.light_p90_pct
            {
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Ensemble Light Range (p10 – p50 – p90)")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text(String(format: "%.0f%% · %.0f%% · %.0f%%", p10, p50, p90))
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.yellow)
                    }
                    GeometryReader { geo in
                        let w = geo.size.width
                        let x10 = w * CGFloat(max(0, min(100, p10)) / 100.0)
                        let x50 = w * CGFloat(max(0, min(100, p50)) / 100.0)
                        let x90 = w * CGFloat(max(0, min(100, p90)) / 100.0)
                        ZStack(alignment: .leading) {
                            Capsule().fill(Color.white.opacity(0.1)).frame(height: 6)
                            Capsule()
                                .fill(LinearGradient(colors: [.orange.opacity(0.6), .yellow], startPoint: .leading, endPoint: .trailing))
                                .frame(width: max(8, x90 - x10), height: 6)
                                .offset(x: x10)
                            Circle()
                                .fill(Color.white)
                                .frame(width: 10, height: 10)
                                .offset(x: max(0, min(w - 10, x50 - 5)))
                        }
                    }
                    .frame(height: 10)
                }
            }

            if let split = brief.verdict.bimodal_split {
                HStack(spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(.orange)
                    Text(split.headline)
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
            }

            let tip = brief.verdict.light_archetypes?.field_tip ?? dominant.defaultTip
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: "camera.aperture")
                    .font(.caption)
                    .foregroundStyle(.yellow)
                    .padding(.top, 2)
                Text(tip)
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.82))
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 10))
        }
        .padding(14)
        .background(cardBg, in: RoundedRectangle(cornerRadius: 16))
        .overlay(
            RoundedRectangle(cornerRadius: 16)
                .stroke(dominant.tintColor.opacity(0.28), lineWidth: 1)
        )
    }

    // MARK: - Departure Countdown Card

    private func departureCountdownCard(_ info: DepartureCountdownInfo) -> some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text(info.title.uppercased())
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(info.isUrgent ? .orange : .cyan)
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Text(countdownText(info.leaveInMinutes))
                        .font(.title3.bold().monospacedDigit())
                        .foregroundStyle(.white)
                    Text("· Peak \(info.targetClockLabel)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Text(
                    store.activeApproachName.map { "Includes \(store.trailheadBufferMin) min approach from \($0)" }
                        ?? "Includes \(store.trailheadBufferMin) min trailhead setup buffer"
                )
                .font(.caption2)
                .foregroundStyle(.secondary)
                .lineLimit(1)
            }

            Spacer()

            VStack(spacing: 6) {
                Button {
                    Task {
                        await store.scheduleDepartureReminder(
                            title: info.title,
                            eventHourLocal: info.eventHourLocal
                        )
                    }
                } label: {
                    Label("Remind", systemImage: "bell.badge.fill")
                        .font(.caption.weight(.semibold))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(Color.yellow, in: Capsule())
                        .foregroundStyle(.black)
                }

                Button {
                    if let url = store.apiClient().calendarICSURL(
                        name: store.activeStop.name,
                        lat: store.activeStop.lat,
                        lon: store.activeStop.lon,
                        dateStr: store.dateStr,
                        localHour: info.eventHourLocal,
                        archetype: store.brief?.verdict.light_archetypes?.dominant,
                        focalMM: store.selectedVantage?.recommended_focal_mm ?? 50,
                        note: store.vantagesResponse?.light_script?.summary
                    ) {
                        openURL(url)
                    }
                } label: {
                    Label("Cal .ics", systemImage: "calendar.badge.plus")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.cyan)
                }
            }
        }
        .padding(14)
        .background(
            LinearGradient(
                colors: [
                    (info.isUrgent ? Color.orange : Color.cyan).opacity(0.16),
                    cardBg,
                ],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            ),
            in: RoundedRectangle(cornerRadius: 16)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 16)
                .stroke((info.isUrgent ? Color.orange : Color.cyan).opacity(0.32), lineWidth: 1)
        )
    }

    private func countdownText(_ mins: Int) -> String {
        if mins <= 0 { return "Head Out Now" }
        let h = mins / 60
        let m = mins % 60
        return h > 0 ? "Leave in \(h)h \(m)m" : "Leave in \(m)m"
    }

    // MARK: - 3D Light Script Timeline Chart

    private func lightScriptChartCard(script: SubjectLightScript, gateHourly: [Double]?) -> some View {
        let nowH = store.currentLocalHour()

        return VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("3D Terrain Light Script", systemImage: "chart.xyaxis.line")
                    .font(.subheadline.weight(.semibold))
                Spacer()
                Text(String(format: "E +%.1f° · W +%.1f°", script.east_ridge_el_deg, script.west_ridge_el_deg))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.cyan)
            }

            Text(script.summary)
                .font(.caption)
                .foregroundStyle(.secondary)

            Chart {
                if let gate = gateHourly, gate.count == 24 {
                    ForEach(5..<21, id: \.self) { hr in
                        LineMark(
                            x: .value("Hour", Double(hr)),
                            y: .value("Gate %", gate[hr]),
                            series: .value("Series", "Horizon Gate")
                        )
                        .foregroundStyle(Color.cyan.opacity(0.55))
                        .lineStyle(StrokeStyle(lineWidth: 1.5, dash: [4, 3]))
                        .interpolationMethod(.catmullRom)
                    }
                }

                ForEach(script.moments) { m in
                    AreaMark(
                        x: .value("Hour", m.local_hour),
                        y: .value("Raking %", Double(m.raking_pct))
                    )
                    .foregroundStyle(
                        LinearGradient(
                            colors: [Color.yellow.opacity(0.38), Color.orange.opacity(0.04)],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    )
                    .interpolationMethod(.catmullRom)

                    LineMark(
                        x: .value("Hour", m.local_hour),
                        y: .value("Raking %", Double(m.raking_pct)),
                        series: .value("Series", "Raking Light")
                    )
                    .foregroundStyle(Color.yellow)
                    .lineStyle(StrokeStyle(lineWidth: 2.5))
                    .interpolationMethod(.catmullRom)

                    PointMark(
                        x: .value("Hour", m.local_hour),
                        y: .value("Raking %", Double(m.raking_pct))
                    )
                    .foregroundStyle(m.swatchColor)
                    .symbolSize(34)
                }

                if let first = script.first_light_h {
                    RuleMark(x: .value("First Light", first))
                        .foregroundStyle(Color.orange.opacity(0.55))
                        .lineStyle(StrokeStyle(lineWidth: 1, dash: [2, 2]))
                }
                if let cutoff = script.last_direct_light_h {
                    RuleMark(x: .value("Cutoff", cutoff))
                        .foregroundStyle(Color.purple.opacity(0.75))
                        .lineStyle(StrokeStyle(lineWidth: 1, dash: [2, 2]))
                }
                if nowH >= 5 && nowH <= 21 {
                    RuleMark(x: .value("Now", nowH))
                        .foregroundStyle(Color.white.opacity(0.7))
                        .lineStyle(StrokeStyle(lineWidth: 1.2))
                }
            }
            .chartYScale(domain: 0.0...100.0)
            .chartXScale(domain: 5.0...21.0)
            .chartXAxis {
                AxisMarks(values: [6.0, 9.0, 12.0, 15.0, 18.0, 20.0]) { val in
                    AxisGridLine().foregroundStyle(.white.opacity(0.08))
                    AxisValueLabel {
                        if let hd = val.as(Double.self) {
                            let h = Int(hd.rounded())
                            Text(h == 12 ? "12p" : (h > 12 ? "\(h - 12)p" : "\(h)a"))
                                .font(.caption2)
                        }
                    }
                }
            }
            .chartYAxis {
                AxisMarks(values: [0.0, 50.0, 100.0]) { val in
                    AxisGridLine().foregroundStyle(.white.opacity(0.08))
                    AxisValueLabel {
                        if let vd = val.as(Double.self) {
                            Text("\(Int(vd.rounded()))%").font(.caption2)
                        }
                    }
                }
            }
            .frame(height: 150)

            HStack(spacing: 14) {
                HStack(spacing: 4) {
                    Circle().fill(.yellow).frame(width: 7, height: 7)
                    Text("3D Raking Sidelight").font(.caption2).foregroundStyle(.secondary)
                }
                HStack(spacing: 4) {
                    Rectangle().fill(.cyan.opacity(0.7)).frame(width: 12, height: 2)
                    Text("Horizon Gate").font(.caption2).foregroundStyle(.secondary)
                }
                Spacer()
                Button("AR Sky →") {
                    store.selectedTab = 3
                }
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.yellow)
            }

            // Chronological light beats strip
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(script.moments) { beat in
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 5) {
                                Circle().fill(beat.swatchColor).frame(width: 7, height: 7)
                                Text(SolarMath.formatClockHour(beat.local_hour))
                                    .font(.caption.bold().monospacedDigit())
                            }
                            Text(beat.label)
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(.white)
                            Text("Rake \(beat.raking_pct)% · Sun \(String(format: "%.1f°", beat.solar_el_deg))")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                        .padding(9)
                        .background(Color.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 10))
                    }
                }
            }
        }
        .padding(14)
        .background(cardBg, in: RoundedRectangle(cornerRadius: 16))
    }

    // MARK: - Why This Score & Orographic Physics

    private func whyScoreCard(why: FieldForecastBrief.WhyThisScore, orographic: FieldForecastBrief.Orographic?) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("WHY THIS SCORE · MULTI-MODEL PHYSICS")
                .font(.caption2.weight(.bold))
                .foregroundStyle(.secondary)

            Text(why.primary_driver)
                .font(.caption)
                .foregroundStyle(.white.opacity(0.9))

            HStack(spacing: 10) {
                factorGauge(title: "Horizon Gate", value: why.horizon_gate_pct, tint: .yellow)
                factorGauge(title: "Cloud Canvas", value: why.cloud_canvas_pct, tint: .orange)
                factorGauge(title: "Clarity", value: why.clarity_pct, tint: .cyan)
            }

            if !why.model_votes.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(why.model_votes) { vote in
                            HStack(spacing: 4) {
                                Text(vote.model)
                                    .font(.caption2.weight(.semibold))
                                    .foregroundStyle(.secondary)
                                Text("\(vote.score)")
                                    .font(.caption2.bold().monospacedDigit())
                                    .foregroundStyle(.yellow)
                            }
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(Color.white.opacity(0.06), in: Capsule())
                        }
                    }
                }
            }

            if let summary = orographic?.summary, !summary.isEmpty {
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: "wind")
                        .foregroundStyle(.cyan)
                        .font(.caption)
                        .padding(.top, 2)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("3D Wind × Terrain Orographic Downscaling")
                            .font(.caption2.weight(.bold))
                            .foregroundStyle(.cyan)
                        Text(summary)
                            .font(.caption2)
                            .foregroundStyle(.white.opacity(0.85))
                    }
                }
                .padding(9)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.cyan.opacity(0.1), in: RoundedRectangle(cornerRadius: 10))
            }
        }
        .padding(14)
        .background(cardBg, in: RoundedRectangle(cornerRadius: 16))
    }

    private func factorGauge(title: String, value: Int, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title).font(.caption2).foregroundStyle(.secondary)
                Spacer()
                Text("\(value)%").font(.caption2.bold().monospacedDigit()).foregroundStyle(tint)
            }
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Capsule().fill(Color.white.opacity(0.1))
                    Capsule()
                        .fill(tint)
                        .frame(width: geo.size.width * CGFloat(max(0, min(100, value))) / 100.0)
                }
            }
            .frame(height: 5)
        }
        .frame(maxWidth: .infinity)
    }

    // MARK: - 7-Archetype Probabilities

    private func archetypeBreakdownCard(_ profile: FieldForecastBrief.LightArchetypeProfile) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("7-ARCHETYPE LIGHT DISTRIBUTION")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(.secondary)
                Spacer()
                if profile.in_terrain_shadow == true {
                    Label("Ridge Shadow", systemImage: "shadow")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.purple)
                }
            }

            ForEach(Array(profile.ranked.prefix(5))) { entry in
                HStack(spacing: 8) {
                    Image(systemName: entry.id.sfSymbol)
                        .font(.caption)
                        .foregroundStyle(entry.id.tintColor)
                        .frame(width: 18)
                    Text(entry.id.label)
                        .font(.caption)
                        .frame(width: 138, alignment: .leading)
                    GeometryReader { geo in
                        ZStack(alignment: .leading) {
                            Capsule().fill(Color.white.opacity(0.08))
                            Capsule()
                                .fill(entry.id.tintColor)
                                .frame(width: geo.size.width * CGFloat(max(2, entry.prob_pct)) / 100.0)
                        }
                    }
                    .frame(height: 7)
                    Text("\(entry.prob_pct)%")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                        .frame(width: 34, alignment: .trailing)
                }
            }
        }
        .padding(14)
        .background(cardBg, in: RoundedRectangle(cornerRadius: 16))
    }

    // MARK: - Tonight's Moon & Astro Card

    private func astroSummaryCard(_ astro: AstroCalendarReport) -> some View {
        let n = astro.astro_night
        return Button {
            showToolsSheet = true
        } label: {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Label("Tonight · \(n.moon_phase_name)", systemImage: "moon.stars.fill")
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(Color(red: 0.68, green: 0.74, blue: 1.0))
                    Spacer()
                    Text(String(format: "%.0f%% Lit", n.moon_illumination_pct))
                        .font(.caption.bold().monospacedDigit())
                        .foregroundStyle(.yellow)
                }
                HStack(spacing: 14) {
                    Text("3D Moonrise \(n.terrain_moonrise_local ?? n.flat_moonrise_local ?? "—")")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    if let darkWin = n.shadowed_dark_sky_window_local {
                        Text("· Dark Sky \(darkWin)")
                            .font(.caption2)
                            .foregroundStyle(.cyan)
                            .lineLimit(1)
                    }
                }
                HStack {
                    Text("Open DoF · ND Bulb · Milky Way NPF · Offline Pack →")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.yellow)
                    Spacer()
                }
            }
            .padding(14)
            .background(cardBg, in: RoundedRectangle(cornerRadius: 16))
            .overlay(
                RoundedRectangle(cornerRadius: 16)
                    .stroke(Color.indigo.opacity(0.32), lineWidth: 1)
            )
        }
        .buttonStyle(.plain)
    }

    // MARK: - Live Nearby Sky Webcams

    private func webcamsStrip(_ cams: [WebcamCandidate]) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Label("Live Nearby Sky Webcams", systemImage: "video.fill")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(.cyan)
                Spacer()
                Text("Ground-truth clouds")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 10) {
                    ForEach(Array(cams.prefix(6))) { cam in
                        Button {
                            selectedWebcam = cam
                        } label: {
                            VStack(alignment: .leading, spacing: 5) {
                                AsyncImage(url: URL(string: cam.image_url)) { phase in
                                    switch phase {
                                    case .success(let image):
                                        image.resizable().scaledToFill()
                                    default:
                                        ZStack {
                                            Color.black.opacity(0.35)
                                            Image(systemName: "camera.metering.unknown")
                                                .foregroundStyle(.secondary)
                                        }
                                    }
                                }
                                .frame(width: 176, height: 100)
                                .clipShape(RoundedRectangle(cornerRadius: 10))

                                Text(cam.name)
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(.white)
                                    .lineLimit(1)
                                Text(String(format: "%.1f mi · %d ft · %@", cam.distanceMiles, cam.elevationFeet, cam.source))
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                            }
                            .frame(width: 176, alignment: .leading)
                            .padding(8)
                            .background(cardBg, in: RoundedRectangle(cornerRadius: 12))
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
        }
    }

    // MARK: - Field Actions Footer

    private var fieldActionsFooter: some View {
        HStack(spacing: 10) {
            Button {
                showToolsSheet = true
            } label: {
                Label("Field Toolkit", systemImage: "camera.aperture")
                    .font(.subheadline.weight(.semibold))
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 11)
                    .background(cardBg, in: RoundedRectangle(cornerRadius: 12))
                    .foregroundStyle(.cyan)
            }

            Button {
                showReportSheet = true
            } label: {
                Label("Log Light", systemImage: "checkmark.seal.fill")
                    .font(.subheadline.weight(.semibold))
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 11)
                    .background(Color.yellow, in: RoundedRectangle(cornerRadius: 12))
                    .foregroundStyle(.black)
            }
        }
    }
}

// MARK: - Sheets

struct WebcamLightboxSheet: View {
    let cam: WebcamCandidate
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            VStack(spacing: 14) {
                AsyncImage(url: URL(string: cam.image_url)) { phase in
                    switch phase {
                    case .success(let image):
                        image.resizable().scaledToFit().clipShape(RoundedRectangle(cornerRadius: 14))
                    case .failure:
                        ContentUnavailableView("Webcam Unavailable", systemImage: "wifi.slash")
                    default:
                        ProgressView().tint(.yellow)
                    }
                }
                .padding()

                VStack(alignment: .leading, spacing: 4) {
                    Text(cam.name).font(.headline)
                    Text(String(format: "%@ · %.1f mi away · %d ft elevation", cam.source, cam.distanceMiles, cam.elevationFeet))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    if let az = cam.azimuth_deg {
                        Text(String(format: "Camera Bearing: %.0f° %@", az, SolarMath.cardinalLabel(for: az)))
                            .font(.caption)
                            .foregroundStyle(.cyan)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal)

                Spacer()
            }
            .background(Color(red: 0.04, green: 0.055, blue: 0.095).ignoresSafeArea())
            .navigationTitle("Live Sky Webcam")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
    }
}

struct MacSyncSettingsSheet: View {
    @EnvironmentObject private var store: FieldStore
    @Environment(\.dismiss) private var dismiss
    @State private var draftURL: String = ""
    @State private var pingStatus: String?
    @State private var isPinging = false

    var body: some View {
        NavigationStack {
            Form {
                Section("Mac Edge API (`photoplanner-server`)") {
                    TextField("http://my-mac.local:8787", text: $draftURL)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .keyboardType(.URL)
                    Text("Run on your Mac: `cargo run --release --bin photoplanner-server -- --bind 0.0.0.0:8787`")
                        .font(.caption)
                        .foregroundStyle(.secondary)

                    Button {
                        Task { await testConnection() }
                    } label: {
                        HStack {
                            Label(isPinging ? "Pinging server..." : "Test Connection (/v1/health)", systemImage: "antenna.radiowaves.left.and.right")
                            Spacer()
                            if isPinging { ProgressView() }
                        }
                    }
                    if let pingStatus {
                        Text(pingStatus)
                            .font(.caption)
                            .foregroundStyle(pingStatus.hasPrefix("Connected") ? .green : .orange)
                    }
                }

                Section("Trailhead Departure Buffer") {
                    Stepper("\(store.trailheadBufferMin) min before light peak", value: $store.trailheadBufferMin, in: 10...180, step: 5)
                }

                Section("Backcountry Offline Cache") {
                    let stats = store.apiClient().cacheSummary()
                    Text("\(stats.fileCount) cached payloads (\(stats.totalKB) KB on disk)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Button("Download 3-Day Offline Pack Now") {
                        Task { await store.downloadOfflineBackcountryPack() }
                    }
                    .foregroundStyle(.cyan)
                }

                Section {
                    Button("Save & Sync with Mac") {
                        store.apiURL = draftURL.trimmingCharacters(in: .whitespacesAndNewlines)
                        Task {
                            await store.syncAndRefreshAll()
                            dismiss()
                        }
                    }
                    .foregroundStyle(.yellow)
                }
            }
            .navigationTitle("Mac Sync & Field Setup")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Done") { dismiss() }
                }
            }
            .onAppear { draftURL = store.apiURL }
        }
    }

    private func testConnection() async {
        isPinging = true
        defer { isPinging = false }
        let api = PhotoPlannerAPI(baseURLString: draftURL)
        do {
            let (health, ms) = try await api.fetchHealth()
            pingStatus = "Connected (\(ms) ms) · v\(health.version) · \(health.cached_forecasts) cached · \(health.prewarmed_corridors) HRRR"
        } catch {
            pingStatus = "Unreachable — verify Mac Wi-Fi / Tailscale & port 8787"
        }
    }
}

struct AddSpotSearchSheet: View {
    @EnvironmentObject private var store: FieldStore
    @Environment(\.dismiss) private var dismiss
    @State private var query: String = ""
    @State private var searchMode: String = "trailhead" // "all", "trailhead", "peak"
    @State private var biasNearActiveSpot: Bool = true
    @State private var placeResults: [PlaceSearchResult] = []
    @State private var trailheadResults: [TrailheadPoi] = []
    @State private var isSearching = false
    @State private var errorMsg: String?

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Picker("Search Type", selection: $searchMode) {
                        Text("Trailheads").tag("trailhead")
                        Text("All").tag("all")
                        Text("Peaks").tag("peak")
                    }
                    .pickerStyle(.segmented)
                    .onChange(of: searchMode) { _, _ in
                        if !query.trimmingCharacters(in: .whitespaces).isEmpty {
                            Task { await runSearch() }
                        }
                    }

                    HStack {
                        TextField(
                            searchMode == "trailhead"
                                ? "Search trailhead or parking lot..."
                                : "Search peak, trailhead, or park...",
                            text: $query
                        )
                        .submitLabel(.search)
                        .onSubmit { Task { await runSearch() } }
                        if isSearching {
                            ProgressView()
                        } else {
                            Button("Search") { Task { await runSearch() } }
                                .foregroundStyle(.yellow)
                        }
                    }

                    Toggle("Bias near \(store.activeStop.name)", isOn: $biasNearActiveSpot)
                        .font(.caption)
                        .tint(.yellow)
                }

                if let errorMsg {
                    Text(errorMsg).font(.caption).foregroundStyle(.orange)
                }

                if !trailheadResults.isEmpty {
                    Section("Verified Trailheads & Parking") {
                        ForEach(trailheadResults) { th in
                            Button {
                                Task {
                                    await store.addStopFromTrailhead(th)
                                    dismiss()
                                }
                            } label: {
                                VStack(alignment: .leading, spacing: 4) {
                                    HStack(spacing: 6) {
                                        Image(systemName: th.kind == "parking" ? "parkingsign.circle.fill" : "figure.hiking")
                                            .foregroundStyle(.green)
                                            .font(.caption)
                                        Text(th.name)
                                            .font(.headline)
                                            .foregroundStyle(.white)
                                        Spacer()
                                        Text(th.source)
                                            .font(.caption2.weight(.semibold))
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 2)
                                            .background(Color.green.opacity(0.18), in: Capsule())
                                            .foregroundStyle(.green)
                                    }
                                    if let trail = th.nearest_trail_name {
                                        Text(trail)
                                            .font(.caption)
                                            .foregroundStyle(.cyan)
                                    }
                                    HStack(spacing: 10) {
                                        if let mi = th.nearest_trail_miles {
                                            Text(String(format: "%.1f mi", mi))
                                        }
                                        if let gain = th.nearest_trail_gain_ft, gain > 0 {
                                            Text(String(format: "+%.0f ft", gain))
                                        }
                                        if let mins = th.estimated_hike_minutes {
                                            Text("~\(mins) min")
                                                .foregroundStyle(.yellow)
                                        }
                                        Text(String(format: "%.3f, %.3f", th.lat, th.lon))
                                    }
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                                }
                            }
                        }
                    }
                }

                if !placeResults.isEmpty {
                    Section(searchMode == "trailhead" ? "More Matching Locations" : "Places & Peaks") {
                        ForEach(placeResults) { place in
                            Button {
                                Task {
                                    await store.addSpotFromSearch(place)
                                    dismiss()
                                }
                            } label: {
                                VStack(alignment: .leading, spacing: 3) {
                                    HStack(spacing: 6) {
                                        Image(systemName: place.kindSymbol)
                                            .foregroundStyle(place.kindColor)
                                            .font(.caption)
                                        Text(place.name)
                                            .font(.headline)
                                            .foregroundStyle(.white)
                                        Spacer()
                                        Text(place.kindBadge)
                                            .font(.caption2.weight(.semibold))
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 2)
                                            .background(place.kindColor.opacity(0.18), in: Capsule())
                                            .foregroundStyle(place.kindColor)
                                    }
                                    Text(
                                        String(
                                            format: "%@ · %.0f m · %.3f, %.3f",
                                            place.regionLabel.isEmpty ? (place.source ?? "OSM") : place.regionLabel,
                                            place.elevation_m,
                                            place.lat,
                                            place.lon
                                        )
                                    )
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                }
                            }
                        }
                    }
                }

                if trailheadResults.isEmpty && placeResults.isEmpty && !store.trailheads.isEmpty {
                    Section("Nearby Trailheads around \(store.activeStop.name)") {
                        ForEach(Array(store.trailheads.prefix(6))) { th in
                            Button {
                                Task {
                                    await store.addStopFromTrailhead(th)
                                    dismiss()
                                }
                            } label: {
                                HStack {
                                    Image(systemName: th.kind == "parking" ? "parkingsign.circle.fill" : "figure.hiking")
                                        .foregroundStyle(.green)
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(th.name).font(.subheadline.weight(.semibold)).foregroundStyle(.white)
                                        if let trail = th.nearest_trail_name {
                                            Text(trail).font(.caption2).foregroundStyle(.secondary)
                                        }
                                    }
                                    Spacer()
                                    if let mins = th.estimated_hike_minutes {
                                        Text("~\(mins)m").font(.caption.bold()).foregroundStyle(.yellow)
                                    }
                                }
                            }
                        }
                    }
                }
            }
            .navigationTitle("Search Peaks & Trailheads")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
            }
        }
    }

    private func runSearch() async {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return }
        isSearching = true
        errorMsg = nil
        defer { isSearching = false }
        let nearBias: (lat: Double, lon: Double)? = biasNearActiveSpot
            ? (store.activeStop.lat, store.activeStop.lon)
            : nil
        do {
            if searchMode == "trailhead" {
                trailheadResults = try await store.apiClient().searchTrailheads(query: q, near: nearBias)
                placeResults = (try? await store.apiClient().searchPlaces(query: q, kind: "trailhead", near: nearBias)) ?? []
            } else {
                trailheadResults = []
                placeResults = try await store.apiClient().searchPlaces(query: q, kind: searchMode, near: nearBias)
            }
            if trailheadResults.isEmpty && placeResults.isEmpty {
                errorMsg = "No matching trailheads or places found."
            }
        } catch {
            errorMsg = "Connect to your Mac server (`pp-api`) to search global trailheads & peaks."
        }
    }
}

struct FieldReportSheet: View {
    @EnvironmentObject private var store: FieldStore
    @Environment(\.dismiss) private var dismiss
    @State private var outcome: String = "epic"
    @State private var crowd: String = "moderate"

    var body: some View {
        NavigationStack {
            Form {
                Section("How Was the Light at \(store.activeStop.name)?") {
                    Picker("Outcome", selection: $outcome) {
                        Text("🔥 Epic").tag("epic")
                        Text("⛅ Partial").tag("partial")
                        Text("☁ Bust").tag("bust")
                    }
                    .pickerStyle(.segmented)
                }

                Section("Trailhead / Overlook Crowd") {
                    Picker("Crowd", selection: $crowd) {
                        Text("Empty").tag("empty")
                        Text("Moderate").tag("moderate")
                        Text("Packed").tag("packed")
                    }
                    .pickerStyle(.segmented)
                }

                Section {
                    Button("Submit Verification Report") {
                        Task {
                            await store.logFieldReport(outcome: outcome, crowd: crowd)
                            dismiss()
                        }
                    }
                    .foregroundStyle(.yellow)
                }
            }
            .navigationTitle("Field Report")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
            }
        }
    }
}
