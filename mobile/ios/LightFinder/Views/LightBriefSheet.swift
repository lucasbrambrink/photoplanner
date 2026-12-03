import SwiftUI

struct LightBriefSheet: View {
    @ObservedObject var viewModel: LightFinderViewModel
    @Environment(\.dismiss) private var dismiss

    private var snap: MobileStateSnapshot? { viewModel.snapshot }
    private var fc: MobileForecastSummary? { snap?.forecast }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    verdictHeroCard
                    probabilisticSpreadCard
                    weatherSimulationSection
                    surfaceAndLayersSection
                    if let windows = fc?.seven_day_windows, !windows.isEmpty {
                        sevenDayOutlookSection(windows)
                    }
                }
                .padding(16)
            }
            .background(Color(red: 0.06, green: 0.07, blue: 0.10))
            .navigationTitle(snap?.location_name ?? "Light Brief")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                        .foregroundStyle(.orange)
                        .fontWeight(.semibold)
                }
            }
        }
        .preferredColorScheme(.dark)
    }

    private var verdictHeroCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(fc?.headline ?? "Loading Live Forecast…")
                        .font(.title3.weight(.bold))
                        .foregroundStyle(.white)
                    Text(fc?.conditions_pill ?? "Syncing NWS + HRRR 3 km corridor")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.white.opacity(0.75))
                }
                Spacer()
                if let fc, fc.available {
                    VStack(alignment: .trailing, spacing: 2) {
                        Text("\(fc.quality_score)")
                            .font(.system(size: 28, weight: .black, design: .rounded))
                            .foregroundStyle(gradeColor(fc.quality_grade))
                        Text(fc.quality_grade.uppercased())
                            .font(.system(size: 10, weight: .bold))
                            .foregroundStyle(gradeColor(fc.quality_grade))
                    }
                }
            }

            if let brief = fc?.brief_line, !brief.isEmpty {
                Text(brief)
                    .font(.subheadline)
                    .foregroundStyle(.white.opacity(0.88))
            }

            if let sat = fc?.satellite_callout, !sat.isEmpty {
                HStack(spacing: 6) {
                    Image(systemName: "satellite.fill")
                        .foregroundStyle(.cyan)
                    Text(sat)
                        .font(.caption)
                        .foregroundStyle(.cyan.opacity(0.95))
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(Color.cyan.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
            }

            if let hazards = fc?.hazards, !hazards.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(hazards) { h in
                            Text("\(h.icon) \(h.label)")
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(.white)
                                .padding(.horizontal, 9)
                                .padding(.vertical, 5)
                                .background(hazardTint(h.severity).opacity(0.28), in: Capsule())
                                .overlay(Capsule().strokeBorder(hazardTint(h.severity).opacity(0.65), lineWidth: 0.75))
                        }
                    }
                }
            }
        }
        .padding(14)
        .background(Color.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(.white.opacity(0.1), lineWidth: 0.75))
    }

    private var probabilisticSpreadCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Probabilistic Light Scenario")
                    .font(.caption.weight(.bold))
                    .foregroundStyle(.white.opacity(0.75))
                    .textCase(.uppercase)
                Spacer()
                if let fc, fc.available {
                    Text(String(format: "Agreement %.0f%%", fc.model_agreement_pct))
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.orange)
                }
            }

            HStack(spacing: 8) {
                ForEach(MobileQuantile.allCases) { q in
                    let active = (snap?.quantile ?? .p50) == q
                    let score: UInt8 = {
                        guard let fc, fc.available else { return 0 }
                        switch q {
                        case .p10: return fc.p10_score
                        case .p50: return fc.p50_score
                        case .p90: return fc.p90_score
                        }
                    }()
                    Button {
                        viewModel.setQuantile(q)
                    } label: {
                        VStack(spacing: 3) {
                            Text(q.caption)
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(active ? .black : .white.opacity(0.72))
                            Text(fc?.available == true ? "\(score)%" : "—")
                                .font(.system(.headline, design: .rounded).weight(.bold))
                                .foregroundStyle(active ? .black : .white)
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 9)
                        .background(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .fill(active ? Color.orange : Color.white.opacity(0.06))
                        )
                    }
                    .buttonStyle(.plain)
                }
            }

            if let driver = fc?.uncertainty_driver, !driver.isEmpty {
                Text(driver)
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.68))
            }
        }
        .padding(14)
        .background(Color.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    private var weatherSimulationSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("3D Atmosphere Simulation")
                .font(.caption.weight(.bold))
                .foregroundStyle(.white.opacity(0.75))
                .textCase(.uppercase)

            HStack(spacing: 6) {
                ForEach(MobileWeatherOverride.allCases) { ov in
                    let active = (snap?.weather_override ?? .live) == ov
                    Button {
                        viewModel.setWeatherOverride(ov)
                    } label: {
                        VStack(spacing: 4) {
                            Image(systemName: ov.sfSymbol)
                                .font(.subheadline)
                            Text(ov.rawValue)
                                .font(.caption2.weight(.semibold))
                        }
                        .foregroundStyle(active ? .black : .white.opacity(0.82))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 8)
                        .background(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .fill(active ? Color.orange : Color.white.opacity(0.06))
                        )
                    }
                    .buttonStyle(.plain)
                }
            }
        }
    }

    private var surfaceAndLayersSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Terrain Surface & Layers")
                .font(.caption.weight(.bold))
                .foregroundStyle(.white.opacity(0.75))
                .textCase(.uppercase)

            HStack(spacing: 8) {
                ForEach(MobileSurfaceStyle.allCases) { style in
                    let active = (snap?.surface_style ?? .photoreal) == style
                    Button {
                        viewModel.setSurfaceStyle(style)
                    } label: {
                        Text(style.rawValue)
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(active ? .black : .white.opacity(0.85))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 8)
                            .background(
                                Capsule().fill(active ? Color.orange : Color.white.opacity(0.08))
                            )
                    }
                    .buttonStyle(.plain)
                }
            }

            if let s = snap {
                VStack(spacing: 0) {
                    layerRow("Volumetric 3D Clouds", isOn: s.show_volumetric_clouds) {
                        viewModel.toggleLayer(clouds: $0)
                    }
                    Divider().overlay(.white.opacity(0.08))
                    layerRow("Solar Light-Ray Field", isOn: s.show_light_rays) {
                        viewModel.toggleLayer(rays: $0)
                    }
                    Divider().overlay(.white.opacity(0.08))
                    layerRow("3D Ground-Draped Trails", isOn: s.show_trails) {
                        viewModel.toggleLayer(trails: $0)
                    }
                    Divider().overlay(.white.opacity(0.08))
                    layerRow("3D Conifer Forest", isOn: s.show_trees) {
                        viewModel.toggleLayer(trees: $0)
                    }
                    Divider().overlay(.white.opacity(0.08))
                    layerRow("Rain & Snow Particles", isOn: s.show_precip) {
                        viewModel.toggleLayer(precip: $0)
                    }
                }
                .padding(.horizontal, 12)
                .background(Color.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            }
        }
    }

    private func layerRow(_ title: String, isOn: Bool, onChange: @escaping (Bool) -> Void) -> some View {
        Toggle(title, isOn: Binding(get: { isOn }, set: onChange))
            .font(.subheadline)
            .tint(.orange)
            .padding(.vertical, 8)
    }

    private func sevenDayOutlookSection(_ windows: [MobileDayLightWindow]) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("7-Day Horizon-Gate Windows")
                .font(.caption.weight(.bold))
                .foregroundStyle(.white.opacity(0.75))
                .textCase(.uppercase)

            ForEach(windows.prefix(10)) { win in
                Button {
                    viewModel.jumpToWindow(date: win.date, localHour: win.local_hour)
                    dismiss()
                } label: {
                    HStack(spacing: 10) {
                        Image(systemName: win.phase == "Sunrise" ? "sunrise.fill" : "sunset.fill")
                            .foregroundStyle(win.phase == "Sunrise" ? .yellow : .orange)
                            .frame(width: 24)
                        VStack(alignment: .leading, spacing: 2) {
                            Text("\(win.date) · \(win.phase)")
                                .font(.subheadline.weight(.semibold))
                                .foregroundStyle(.white)
                            Text(win.summary)
                                .font(.caption)
                                .foregroundStyle(.white.opacity(0.7))
                                .lineLimit(1)
                        }
                        Spacer()
                        VStack(alignment: .trailing, spacing: 1) {
                            Text("\(win.quality_score)")
                                .font(.system(.headline, design: .rounded).weight(.bold))
                                .foregroundStyle(gradeColor(win.grade))
                            Text(String(format: "Gate %.0f%%", win.gate_trans_pct))
                                .font(.caption2)
                                .foregroundStyle(.white.opacity(0.6))
                        }
                    }
                    .padding(11)
                    .background(Color.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                }
                .buttonStyle(.plain)
            }
        }
    }

    private func gradeColor(_ grade: String) -> Color {
        switch grade {
        case "Spectacular": return Color(red: 1.0, green: 0.45, blue: 0.18)
        case "Great": return .orange
        case "Good": return .yellow
        case "Fair": return .mint
        default: return .gray
        }
    }

    private func hazardTint(_ severity: String) -> Color {
        switch severity {
        case "warning": return .red
        case "advisory": return .orange
        default: return .blue
        }
    }
}
