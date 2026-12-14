import SwiftUI
import UIKit

public enum CameraSensorPreset: String, CaseIterable, Identifiable {
    case fullFrame = "Full Frame (36×24)"
    case apsc = "APS-C (1.5×)"
    case mft = "Micro 4/3 (2×)"
    case mediumFormat = "Medium Format (44×33)"

    public var id: String { rawValue }

    /// Standard Circle of Confusion in millimeters
    public var cocMm: Double {
        switch self {
        case .fullFrame: return 0.030
        case .apsc: return 0.020
        case .mft: return 0.015
        case .mediumFormat: return 0.036
        }
    }

    /// Typical pixel pitch (µm) for Milky Way NPF rule
    public var pixelPitchUm: Double {
        switch self {
        case .fullFrame: return 5.9
        case .apsc: return 3.8
        case .mft: return 3.3
        case .mediumFormat: return 3.8
        }
    }

    public var shortLabel: String {
        switch self {
        case .fullFrame: return "FF"
        case .apsc: return "APS-C"
        case .mft: return "M4/3"
        case .mediumFormat: return "MF"
        }
    }
}

/// Pro Field Optical Toolkit: DoF / Hyperfocal, ND Filter Long-Exposure + Haptic Bulb Timer,
/// Milky Way NPF Rule + Astro Alignments, and 3-Day Backcountry Offline Pack Downloader.
public struct FieldToolsView: View {
    @EnvironmentObject private var store: FieldStore
    @Environment(\.dismiss) private var dismiss

    @State private var selectedTool: Int = 0 // 0: DoF, 1: ND & Bulb, 2: Astro, 3: Offline Pack

    // DoF / Hyperfocal state
    @State private var sensor: CameraSensorPreset = .fullFrame
    @State private var focalMm: Double = 35
    @State private var apertureIdx: Int = 5 // f/8
    @State private var focusDistFt: Double = 25

    // ND Filter + Bulb Timer state
    @State private var baseShutterIdx: Int = 6 // 1/30s
    @State private var ndStops: Int = 10
    @State private var timerRemainingSec: Double = 0
    @State private var timerTotalSec: Double = 0
    @State private var isTimerRunning: Bool = false
    @State private var timerTask: Task<Void, Never>?

    private let apertures: [Double] = [1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0, 22.0]
    private let baseShutters: [(label: String, seconds: Double)] = [
        ("1/1000s", 1.0 / 1000.0),
        ("1/500s", 1.0 / 500.0),
        ("1/250s", 1.0 / 250.0),
        ("1/125s", 1.0 / 125.0),
        ("1/60s", 1.0 / 60.0),
        ("1/30s", 1.0 / 30.0),
        ("1/15s", 1.0 / 15.0),
        ("1/8s", 1.0 / 8.0),
        ("1/4s", 0.25),
        ("1/2s", 0.5),
        ("1s", 1.0),
        ("2s", 2.0),
    ]

    private var themeBg: Color { Color(red: 0.04, green: 0.055, blue: 0.095) }
    private var cardBg: Color { Color(red: 0.085, green: 0.11, blue: 0.175) }

    public init() {}

    public var body: some View {
        NavigationStack {
            VStack(spacing: 12) {
                Picker("Tool", selection: $selectedTool) {
                    Text("DoF").tag(0)
                    Text("ND Bulb").tag(1)
                    Text("Astro").tag(2)
                    Text("Offline").tag(3)
                }
                .pickerStyle(.segmented)
                .padding(.horizontal, 16)
                .padding(.top, 8)

                ScrollView {
                    VStack(spacing: 14) {
                        switch selectedTool {
                        case 0: dofCalculatorSection
                        case 1: ndBulbTimerSection
                        case 2: astroToolkitSection
                        default: offlinePackSection
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.bottom, 20)
                }
            }
            .background(themeBg.ignoresSafeArea())
            .navigationTitle("Field Toolkit")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                        .foregroundStyle(.yellow)
                }
            }
            .onDisappear {
                stopBulbTimer()
            }
            .onAppear {
                if let rec = store.selectedVantage?.recommended_focal_mm {
                    focalMm = Double(max(14, min(200, rec)))
                }
            }
        }
    }

    // MARK: - 1. Depth of Field & Hyperfocal Calculator

    private var dofCalculatorSection: some View {
        let fNum = apertures[apertureIdx]
        let fMm = focalMm
        let coc = sensor.cocMm
        let hyperfocalMm = (fMm * fMm) / (fNum * coc) + fMm
        let hyperfocalFt = hyperfocalMm / 304.8
        let sMm = max(fMm * 2.0, focusDistFt * 304.8)

        let nearMm = (hyperfocalMm * sMm) / (hyperfocalMm + (sMm - fMm))
        let farIsInf = sMm >= hyperfocalMm
        let farMm = farIsInf ? Double.infinity : (hyperfocalMm * sMm) / max(1.0, hyperfocalMm - (sMm - fMm))
        let nearFt = nearMm / 304.8
        let farFt = farMm / 304.8

        return VStack(spacing: 14) {
            VStack(spacing: 10) {
                HStack {
                    metricBox(title: "HYPERFOCAL", value: formatDistanceFeet(hyperfocalFt), tint: .yellow)
                    metricBox(title: "NEAR SHARP", value: formatDistanceFeet(nearFt), tint: .cyan)
                    metricBox(title: "FAR SHARP", value: farIsInf ? "∞ Infinity" : formatDistanceFeet(farFt), tint: farIsInf ? .green : .white)
                }

                // Visual Sharp Zone Bar
                VStack(alignment: .leading, spacing: 4) {
                    Text(farIsInf ? "Sharp from \(formatDistanceFeet(nearFt)) to ∞ — ideal for landscape!" : "Focus closer to \(formatDistanceFeet(hyperfocalFt)) for ∞ background sharpness")
                        .font(.caption2)
                        .foregroundStyle(farIsInf ? .green : .orange)
                    GeometryReader { geo in
                        let maxScale = max(hyperfocalFt * 2.0, focusDistFt * 1.5, 40.0)
                        let xNear = geo.size.width * CGFloat(min(1.0, nearFt / maxScale))
                        let xFocus = geo.size.width * CGFloat(min(1.0, focusDistFt / maxScale))
                        let xFar = farIsInf ? geo.size.width : geo.size.width * CGFloat(min(1.0, farFt / maxScale))
                        ZStack(alignment: .leading) {
                            Capsule().fill(Color.white.opacity(0.1)).frame(height: 8)
                            Capsule()
                                .fill(Color.green.opacity(0.75))
                                .frame(width: max(8, xFar - xNear), height: 8)
                                .offset(x: xNear)
                            Circle()
                                .fill(Color.yellow)
                                .frame(width: 12, height: 12)
                                .offset(x: max(0, min(geo.size.width - 12, xFocus - 6)))
                        }
                    }
                    .frame(height: 12)
                }
            }
            .padding(14)
            .background(cardBg, in: RoundedRectangle(cornerRadius: 16))

            VStack(alignment: .leading, spacing: 12) {
                Picker("Sensor", selection: $sensor) {
                    ForEach(CameraSensorPreset.allCases) { s in
                        Text(s.shortLabel).tag(s)
                    }
                }
                .pickerStyle(.segmented)

                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Focal Length").font(.caption).foregroundStyle(.secondary)
                        Spacer()
                        Text("\(Int(focalMm)) mm").font(.subheadline.bold().monospacedDigit()).foregroundStyle(.yellow)
                    }
                    Slider(value: $focalMm, in: 14...200, step: 1).tint(.yellow)
                }

                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Aperture").font(.caption).foregroundStyle(.secondary)
                        Spacer()
                        Text("f/\(formatAperture(fNum))").font(.subheadline.bold().monospacedDigit()).foregroundStyle(.yellow)
                    }
                    HStack(spacing: 6) {
                        ForEach(apertures.indices, id: \.self) { idx in
                            Button {
                                apertureIdx = idx
                            } label: {
                                Text(formatAperture(apertures[idx]))
                                    .font(.caption2.bold().monospacedDigit())
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 6)
                                    .background(apertureIdx == idx ? Color.yellow : Color.white.opacity(0.08), in: RoundedRectangle(cornerRadius: 7))
                                    .foregroundStyle(apertureIdx == idx ? .black : .white)
                            }
                        }
                    }
                }

                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Focus Distance").font(.caption).foregroundStyle(.secondary)
                        Spacer()
                        Text(formatDistanceFeet(focusDistFt)).font(.subheadline.bold().monospacedDigit()).foregroundStyle(.cyan)
                    }
                    Slider(value: $focusDistFt, in: 2...200, step: 1).tint(.cyan)
                }

                Button {
                    focusDistFt = min(200, max(2, hyperfocalFt.rounded()))
                } label: {
                    Label("Snap Focus to Hyperfocal (\(formatDistanceFeet(hyperfocalFt)))", systemImage: "scope")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 10)
                        .background(Color.yellow, in: RoundedRectangle(cornerRadius: 12))
                        .foregroundStyle(.black)
                }
            }
            .padding(14)
            .background(cardBg, in: RoundedRectangle(cornerRadius: 16))
        }
    }

    // MARK: - 2. ND Filter Calculator & Live Haptic Bulb Timer

    private var ndBulbTimerSection: some View {
        let baseSec = baseShutters[baseShutterIdx].seconds
        let ndFactor = pow(2.0, Double(ndStops))
        let resultSec = baseSec * ndFactor

        return VStack(spacing: 14) {
            VStack(spacing: 12) {
                Text("EXPOSURE WITH \(ndStops)-STOP ND FILTER")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(.secondary)

                ZStack {
                    Circle()
                        .stroke(Color.white.opacity(0.1), lineWidth: 9)
                    if isTimerRunning && timerTotalSec > 0 {
                        Circle()
                            .trim(from: 0, to: CGFloat(max(0, timerRemainingSec / timerTotalSec)))
                            .stroke(Color.yellow, style: StrokeStyle(lineWidth: 9, lineCap: .round))
                            .rotationEffect(.degrees(-90))
                    }
                    VStack(spacing: 3) {
                        Text(isTimerRunning ? formatShutterDuration(timerRemainingSec) : formatShutterDuration(resultSec))
                            .font(.system(size: 32, weight: .bold, design: .rounded).monospacedDigit())
                            .foregroundStyle(isTimerRunning ? .yellow : .white)
                        Text(isTimerRunning ? "SHUTTER OPEN" : "ND\(Int(ndFactor)) (\(ndStops) stops)")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(isTimerRunning ? .orange : .cyan)
                    }
                }
                .frame(width: 170, height: 170)

                HStack(spacing: 10) {
                    if isTimerRunning {
                        Button {
                            stopBulbTimer()
                        } label: {
                            Label("Stop Shutter", systemImage: "stop.fill")
                                .font(.subheadline.weight(.semibold))
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 11)
                                .background(Color.orange, in: RoundedRectangle(cornerRadius: 12))
                                .foregroundStyle(.black)
                        }
                    } else {
                        Button {
                            startBulbTimer(seconds: max(1.0, resultSec))
                        } label: {
                            Label("Start Bulb Timer", systemImage: "timer")
                                .font(.subheadline.weight(.semibold))
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 11)
                                .background(Color.yellow, in: RoundedRectangle(cornerRadius: 12))
                                .foregroundStyle(.black)
                        }
                    }
                }
            }
            .padding(16)
            .background(cardBg, in: RoundedRectangle(cornerRadius: 16))

            VStack(alignment: .leading, spacing: 12) {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Base Metered Shutter (No Filter)").font(.caption).foregroundStyle(.secondary)
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 6) {
                            ForEach(baseShutters.indices, id: \.self) { idx in
                                Button {
                                    baseShutterIdx = idx
                                } label: {
                                    Text(baseShutters[idx].label)
                                        .font(.caption.bold().monospacedDigit())
                                        .padding(.horizontal, 10)
                                        .padding(.vertical, 7)
                                        .background(baseShutterIdx == idx ? Color.cyan : Color.white.opacity(0.08), in: Capsule())
                                        .foregroundStyle(baseShutterIdx == idx ? .black : .white)
                                }
                            }
                        }
                    }
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("ND Filter Density").font(.caption).foregroundStyle(.secondary)
                    HStack(spacing: 8) {
                        ForEach([3, 6, 10, 15], id: \.self) { stops in
                            Button {
                                ndStops = stops
                            } label: {
                                VStack(spacing: 2) {
                                    Text("\(stops)-Stop").font(.caption.bold())
                                    Text("ND\(Int(pow(2.0, Double(stops))))").font(.caption2)
                                }
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 8)
                                .background(ndStops == stops ? Color.yellow : Color.white.opacity(0.08), in: RoundedRectangle(cornerRadius: 10))
                                .foregroundStyle(ndStops == stops ? .black : .white)
                            }
                        }
                    }
                }
            }
            .padding(14)
            .background(cardBg, in: RoundedRectangle(cornerRadius: 16))
        }
    }

    // MARK: - 3. Milky Way NPF Rule & Tonight's Astro Alignments

    private var astroToolkitSection: some View {
        let fNum = apertures[apertureIdx]
        // NPF Rule for pinpoint stars (declination 0° worst case): t = (35*N + 30*p) / f
        let npfSec = (35.0 * fNum + 30.0 * sensor.pixelPitchUm) / max(10.0, focalMm)
        let rule500Sec = 500.0 / max(10.0, focalMm)
        let moonNow = SolarMath.moonPosition(lat: store.activeStop.lat, lon: store.activeStop.lon, date: Date(), utcOffsetSeconds: store.utcOffsetSeconds)

        return VStack(spacing: 14) {
            VStack(alignment: .leading, spacing: 10) {
                Label("Milky Way Star-Pinpoint Shutter (NPF)", systemImage: "sparkles")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(.yellow)
                HStack {
                    metricBox(title: "NPF MAX SHUTTER", value: String(format: "%.1f s", npfSec), tint: .yellow)
                    metricBox(title: "500-RULE EST", value: String(format: "%.1f s", rule500Sec), tint: .cyan)
                    metricBox(title: "LENS / F-STOP", value: "\(Int(focalMm))mm f/\(formatAperture(fNum))", tint: .white)
                }
                Text("Adjust Focal Length, Aperture & Sensor in the DoF tab to tune pinpoint star trailing limits.")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            .padding(14)
            .background(cardBg, in: RoundedRectangle(cornerRadius: 16))

            if let astro = store.astroReport {
                let n = astro.astro_night
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Label("Tonight · \(n.moon_phase_name)", systemImage: "moon.stars.fill")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(.indigo)
                        Spacer()
                        Text(String(format: "%.0f%% Lit", n.moon_illumination_pct))
                            .font(.caption.bold().monospacedDigit())
                            .foregroundStyle(.yellow)
                    }

                    HStack {
                        metricBox(title: "3D MOONRISE", value: n.terrain_moonrise_local ?? n.flat_moonrise_local ?? "—", tint: .white)
                        metricBox(title: "3D MOONSET", value: n.terrain_moonset_local ?? n.flat_moonset_local ?? "—", tint: .white)
                    }

                    if let darkWin = n.shadowed_dark_sky_window_local {
                        HStack {
                            Image(systemName: "moon.zzz.fill").foregroundStyle(.cyan)
                            Text("3D Shadowed Dark-Sky Window: \(darkWin) (\(n.shadowed_dark_sky_duration_minutes) min)")
                                .font(.caption)
                                .foregroundStyle(.cyan)
                        }
                    }

                    if n.galactic_core_visible, let gcWin = n.galactic_core_window_local {
                        HStack {
                            Image(systemName: "star.leadinghalf.filled").foregroundStyle(.yellow)
                            Text("Galactic Core: \(gcWin) · Peak \(n.galactic_core_peak_local ?? "") @ \(Int(n.galactic_core_peak_az_deg.rounded()))°")
                                .font(.caption)
                                .foregroundStyle(.white.opacity(0.9))
                        }
                    }
                }
                .padding(14)
                .background(cardBg, in: RoundedRectangle(cornerRadius: 16))

                if !astro.annual_alignments.isEmpty {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("ANNUAL 3D TERRAIN-NOTCH SOLAR ALIGNMENTS")
                            .font(.caption2.weight(.bold))
                            .foregroundStyle(.secondary)
                        ForEach(Array(astro.annual_alignments.prefix(6))) { align in
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text("\(align.date_str) · \(align.phase)")
                                        .font(.caption.bold())
                                        .foregroundStyle(.white)
                                    Text(String(format: "Peak %@ · Az %.1f° · El %.1f°", align.peak_local_time, align.sun_azimuth_deg, align.sun_elevation_deg))
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                }
                                Spacer()
                                Text(String(format: "Notch %.0f°", align.notch_azimuth_deg))
                                    .font(.caption2.weight(.semibold))
                                    .foregroundStyle(.yellow)
                            }
                            .padding(.vertical, 4)
                        }
                    }
                    .padding(14)
                    .background(cardBg, in: RoundedRectangle(cornerRadius: 16))
                }
            } else {
                VStack(alignment: .leading, spacing: 6) {
                    Label("Offline Moon Now · \(moonNow.phaseName)", systemImage: "moon.fill")
                        .font(.subheadline.weight(.semibold))
                    Text(String(format: "%.0f%% Illuminated · Az %.0f° %@ · El %+.1f°", moonNow.illuminationPct, moonNow.azimuthDeg, SolarMath.cardinalLabel(for: moonNow.azimuthDeg), moonNow.elevationDeg))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .padding(14)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(cardBg, in: RoundedRectangle(cornerRadius: 16))
            }
        }
    }

    // MARK: - 4. Backcountry Offline Pack Downloader

    private var offlinePackSection: some View {
        let stats = store.apiClient().cacheSummary()

        return VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Label("Backcountry Offline Pack", systemImage: "arrow.down.circle.fill")
                        .font(.headline)
                        .foregroundStyle(.cyan)
                    Spacer()
                    Text("\(stats.fileCount) cached · \(stats.totalKB) KB")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }

                Text("Pre-downloads today + next 2 days of forecasts, 3D vantages, 360° DEM horizon ridge rings, nearby trails, astro schedules, and the 7-day trip matrix for all \(store.stops.count) synced stops so everything runs in Airplane Mode.")
                    .font(.caption)
                    .foregroundStyle(.secondary)

                if store.isDownloadingOfflinePack {
                    VStack(alignment: .leading, spacing: 6) {
                        ProgressView(value: store.offlinePackProgress)
                            .tint(.yellow)
                        Text(store.offlinePackStatus)
                            .font(.caption2)
                            .foregroundStyle(.yellow)
                    }
                } else {
                    Button {
                        Task { await store.downloadOfflineBackcountryPack() }
                    } label: {
                        Label("Download 3-Day Offline Pack (\(store.stops.count) Stops)", systemImage: "icloud.and.arrow.down.fill")
                            .font(.subheadline.weight(.semibold))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 12)
                            .background(Color.yellow, in: RoundedRectangle(cornerRadius: 12))
                            .foregroundStyle(.black)
                    }
                }

                if let lastPack = store.lastOfflinePackAt {
                    Label("Offline Pack ready · Updated \(lastPack, style: .relative) ago", systemImage: "checkmark.shield.fill")
                        .font(.caption)
                        .foregroundStyle(.green)
                }
            }
            .padding(14)
            .background(cardBg, in: RoundedRectangle(cornerRadius: 16))

            VStack(alignment: .leading, spacing: 6) {
                Text("ALWAYS AVAILABLE OFFLINE (ZERO NETWORK)")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(.secondary)
                offlineFeatureRow("Live NOAA Sun & Meeus Moon Ephemeris (365 days)")
                offlineFeatureRow("AR Sky Sun & Moon Path + Cached 360° DEM Ridge Silhouette")
                offlineFeatureRow("DoF / Hyperfocal, NPF Star Rule & Haptic ND Bulb Timer")
                offlineFeatureRow("Local iOS Departure Notifications & Saved Mac Trip Stops")
            }
            .padding(14)
            .background(cardBg, in: RoundedRectangle(cornerRadius: 16))
        }
    }

    private func offlineFeatureRow(_ text: String) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "checkmark.circle.fill")
                .font(.caption)
                .foregroundStyle(.green)
            Text(text)
                .font(.caption)
                .foregroundStyle(.white.opacity(0.88))
        }
    }

    // MARK: - Helpers

    private func metricBox(title: String, value: String, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.system(size: 9, weight: .bold))
                .foregroundStyle(.secondary)
            Text(value)
                .font(.subheadline.bold().monospacedDigit())
                .foregroundStyle(tint)
                .lineLimit(1)
                .minimumScaleFactor(0.8)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 10))
    }

    private func formatAperture(_ f: Double) -> String {
        f.truncatingRemainder(dividingBy: 1.0) == 0 ? String(format: "%.0f", f) : String(format: "%.1f", f)
    }

    private func formatDistanceFeet(_ ft: Double) -> String {
        if !ft.isFinite || ft > 9999 { return "∞" }
        if ft < 10 { return String(format: "%.1f ft", ft) }
        return String(format: "%.0f ft", ft)
    }

    private func formatShutterDuration(_ sec: Double) -> String {
        if sec < 1.0 {
            let denom = Int((1.0 / max(0.0005, sec)).rounded())
            return "1/\(denom)s"
        }
        if sec < 60.0 {
            return sec < 10.0 ? String(format: "%.1fs", sec) : String(format: "%.0fs", sec)
        }
        let m = Int(sec) / 60
        let s = Int(sec) % 60
        return String(format: "%dm %02ds", m, s)
    }

    private func startBulbTimer(seconds: Double) {
        stopBulbTimer()
        timerTotalSec = seconds
        timerRemainingSec = seconds
        isTimerRunning = true
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()

        timerTask = Task { @MainActor in
            while isTimerRunning && timerRemainingSec > 0.05 {
                try? await Task.sleep(for: .milliseconds(100))
                if Task.isCancelled { return }
                timerRemainingSec = max(0, timerRemainingSec - 0.1)
            }
            if isTimerRunning {
                isTimerRunning = false
                UINotificationFeedbackGenerator().notificationOccurred(.success)
            }
        }
    }

    private func stopBulbTimer() {
        timerTask?.cancel()
        timerTask = nil
        isTimerRunning = false
    }
}
