import SwiftUI

struct ContentView: View {
    @StateObject private var viewModel = LightFinderViewModel()

    private var snap: MobileStateSnapshot? { viewModel.snapshot }

    var body: some View {
        ZStack {
            // Full-bleed native Metal 3D Terrain & Volumetric Cloud Viewport
            MetalViewportView(viewModel: viewModel)
                .ignoresSafeArea()

            // Optional Lens Viewfinder crop frame + focal length wheel
            if snap?.camera_mode == .lensViewfinder {
                LensViewfinderOverlay(viewModel: viewModel)
            }

            // Floating photography HUD (keeps >85% of viewport open)
            VStack(spacing: 10) {
                TopControlBar(viewModel: viewModel)
                    .padding(.top, 4)

                if let err = viewModel.engineError {
                    HStack(spacing: 8) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundStyle(.yellow)
                        Text(err)
                            .font(.caption2)
                            .foregroundStyle(.white)
                            .multilineTextAlignment(.leading)
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(Color.red.opacity(0.75), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                    .padding(.horizontal, 12)
                }

                // Floating tapped-spot inspection card with one-tap "Drop Tripod"
                if let pick = snap?.picked_spot {
                    SpotInspectionPill(
                        pick: pick,
                        onDropTripod: { viewModel.placeTripodAtPickedSpot() },
                        onDismiss: { viewModel.clearPickedSpot() }
                    )
                    .transition(.move(edge: .top).combined(with: .opacity))
                }

                Spacer()

                // Compact Light Brief launcher pill right above the timeline scrubber
                if snap?.camera_mode != .lensViewfinder {
                    VerdictLauncherPill(
                        forecast: snap?.forecast,
                        weatherOverride: snap?.weather_override ?? .live,
                        quantile: snap?.quantile ?? .p50
                    ) {
                        viewModel.showBriefSheet = true
                    }
                }

                TimelineScrubberBar(viewModel: viewModel)
                    .padding(.bottom, 6)
            }
            .animation(.spring(response: 0.3, dampingFraction: 0.85), value: snap?.picked_spot != nil)
        }
        .sheet(isPresented: $viewModel.showLocationPicker) {
            LocationPickerSheet(viewModel: viewModel)
                .presentationDetents([.medium, .large])
        }
        .sheet(isPresented: $viewModel.showBriefSheet) {
            LightBriefSheet(viewModel: viewModel)
                .presentationDetents([.medium, .large])
                .presentationDragIndicator(.visible)
        }
        .preferredColorScheme(.dark)
    }
}

private struct SpotInspectionPill: View {
    let pick: MobileSpotPick
    let onDropTripod: () -> Void
    let onDismiss: () -> Void

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: pick.is_sunlit ? "sun.max.fill" : "moon.fill")
                .foregroundStyle(pick.is_sunlit ? .orange : .indigo)

            VStack(alignment: .leading, spacing: 1) {
                Text(pick.label)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.white)
                    .lineLimit(1)
                Text(String(format: "%@ · Slope %.0f° · Aim %.0f°",
                            pick.is_sunlit ? "Sunlit" : "In Shadow",
                            pick.slope_deg,
                            pick.bearing_to_subject_deg))
                    .font(.caption2)
                    .foregroundStyle(.white.opacity(0.72))
            }

            Spacer(minLength: 4)

            Button(action: onDropTripod) {
                Label("Tripod", systemImage: "camera.viewfinder")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(.black)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(Color.orange, in: Capsule())
            }
            .buttonStyle(.plain)

            Button(action: onDismiss) {
                Image(systemName: "xmark")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(.white.opacity(0.7))
                    .padding(6)
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .strokeBorder(.white.opacity(0.16), lineWidth: 0.75)
        )
        .padding(.horizontal, 12)
    }
}

private struct VerdictLauncherPill: View {
    let forecast: MobileForecastSummary?
    let weatherOverride: MobileWeatherOverride
    let quantile: MobileQuantile
    let onTap: () -> Void

    var body: some View {
        Button(action: onTap) {
            HStack(spacing: 10) {
                if let fc = forecast, fc.available {
                    Text("\(fc.quality_score)")
                        .font(.system(.callout, design: .rounded).weight(.black))
                        .foregroundStyle(.black)
                        .frame(width: 34, height: 34)
                        .background(Circle().fill(Color.orange))

                    VStack(alignment: .leading, spacing: 1) {
                        HStack(spacing: 6) {
                            Text(fc.headline)
                                .font(.subheadline.weight(.semibold))
                                .foregroundStyle(.white)
                                .lineLimit(1)
                            if weatherOverride != .live {
                                Text(weatherOverride.rawValue.uppercased())
                                    .font(.system(size: 9, weight: .bold))
                                    .foregroundStyle(.orange)
                                    .padding(.horizontal, 5)
                                    .padding(.vertical, 2)
                                    .background(Color.orange.opacity(0.2), in: Capsule())
                            }
                        }
                        Text("\(fc.conditions_pill) · \(quantile.rawValue)")
                            .font(.caption2)
                            .foregroundStyle(.white.opacity(0.72))
                            .lineLimit(1)
                    }
                } else {
                    ProgressView().tint(.orange)
                    Text(forecast?.headline ?? "Syncing live atmosphere…")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.white.opacity(0.85))
                }

                Spacer(minLength: 4)

                Image(systemName: "chevron.up.circle.fill")
                    .font(.title3)
                    .foregroundStyle(.white.opacity(0.75))
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .strokeBorder(.white.opacity(0.14), lineWidth: 0.75)
            )
            .padding(.horizontal, 12)
        }
        .buttonStyle(.plain)
    }
}
