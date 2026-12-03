import SwiftUI

struct TimelineScrubberBar: View {
    @ObservedObject var viewModel: LightFinderViewModel

    private var snap: MobileStateSnapshot? { viewModel.snapshot }

    private var hourBinding: Binding<Double> {
        Binding(
            get: { Double(snap?.local_hour ?? 17.5) },
            set: { viewModel.setLocalHour(Float($0)) }
        )
    }

    var body: some View {
        VStack(spacing: 8) {
            // Top row: formatted time, solar elevation, date stepper & quick golden/astro jumps
            HStack(spacing: 8) {
                Button {
                    viewModel.toggleTimelapse()
                } label: {
                    Image(systemName: (snap?.is_timelapse_playing ?? false) ? "pause.fill" : "play.fill")
                        .font(.caption.weight(.bold))
                        .foregroundStyle(.black)
                        .frame(width: 28, height: 28)
                        .background(Circle().fill(Color.orange))
                }
                .buttonStyle(.plain)

                VStack(alignment: .leading, spacing: 1) {
                    Text(formatLocalHour(snap?.local_hour ?? 17.5))
                        .font(.system(.subheadline, design: .monospaced).weight(.bold))
                        .foregroundStyle(.white)
                    if let s = snap {
                        Text(String(format: "Sun %.1f° · Az %.0f°", s.sun_elevation_deg, s.sun_azimuth_deg))
                            .font(.system(size: 10, weight: .medium, design: .monospaced))
                            .foregroundStyle(.white.opacity(0.7))
                    }
                }

                Spacer(minLength: 4)

                // Quick jumps: Sunrise, Sunset, Milky Way
                HStack(spacing: 4) {
                    QuickPhaseButton(icon: "sunrise.fill", tint: .yellow) {
                        viewModel.jumpSunrise()
                    }
                    QuickPhaseButton(icon: "sunset.fill", tint: .orange) {
                        viewModel.jumpSunset()
                    }
                    QuickPhaseButton(icon: "sparkles", tint: .indigo) {
                        viewModel.jumpAstro()
                    }
                }

                // Date stepper
                HStack(spacing: 4) {
                    Button {
                        viewModel.stepDate(-1)
                    } label: {
                        Image(systemName: "chevron.left")
                            .font(.caption2.weight(.bold))
                            .foregroundStyle(.white.opacity(0.85))
                            .frame(width: 22, height: 24)
                    }
                    .buttonStyle(.plain)

                    Text(shortDateLabel(snap?.date_str ?? ""))
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .foregroundStyle(.white)

                    Button {
                        viewModel.stepDate(1)
                    } label: {
                        Image(systemName: "chevron.right")
                            .font(.caption2.weight(.bold))
                            .foregroundStyle(.white.opacity(0.85))
                            .frame(width: 22, height: 24)
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 6)
                .padding(.vertical, 3)
                .background(Color.white.opacity(0.08), in: Capsule())
            }

            // 24-hour gradient slider track with sunrise/sunset ticks
            ZStack(alignment: .leading) {
                LinearGradient(
                    stops: [
                        .init(color: Color(red: 0.06, green: 0.09, blue: 0.22), location: 0.0),
                        .init(color: Color(red: 0.12, green: 0.16, blue: 0.36), location: 0.22),
                        .init(color: Color.orange, location: 0.29),
                        .init(color: Color(red: 0.35, green: 0.68, blue: 0.96), location: 0.50),
                        .init(color: Color(red: 0.98, green: 0.45, blue: 0.16), location: 0.74),
                        .init(color: Color(red: 0.14, green: 0.13, blue: 0.34), location: 0.84),
                        .init(color: Color(red: 0.05, green: 0.08, blue: 0.20), location: 1.0),
                    ],
                    startPoint: .leading,
                    endPoint: .trailing
                )
                .frame(height: 6)
                .clipShape(Capsule())
                .allowsHitTesting(false)

                Slider(value: hourBinding, in: 0.0...23.95, step: 0.05)
                    .tint(.clear)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .strokeBorder(.white.opacity(0.14), lineWidth: 0.75)
        )
        .padding(.horizontal, 12)
    }

    private func formatLocalHour(_ hour: Float) -> String {
        let totalMin = Int((hour * 60.0).rounded()) % (24 * 60)
        let h24 = totalMin / 60
        let m = totalMin % 60
        let suffix = h24 >= 12 ? "PM" : "AM"
        let h12 = h24 % 12 == 0 ? 12 : h24 % 12
        return String(format: "%d:%02d %@", h12, m, suffix)
    }

    private func shortDateLabel(_ iso: String) -> String {
        let parts = iso.split(separator: "-")
        guard parts.count == 3 else { return "Today" }
        return "\(parts[1])/\(parts[2])"
    }
}

private struct QuickPhaseButton: View {
    let icon: String
    let tint: Color
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: icon)
                .font(.caption.weight(.semibold))
                .foregroundStyle(tint)
                .frame(width: 28, height: 28)
                .background(Color.white.opacity(0.09), in: Circle())
        }
        .buttonStyle(.plain)
    }
}
