import SwiftUI

struct TopControlBar: View {
    @ObservedObject var viewModel: LightFinderViewModel

    private var snap: MobileStateSnapshot? { viewModel.snapshot }

    var body: some View {
        VStack(spacing: 8) {
            HStack(spacing: 8) {
                // Location selector pill
                Button {
                    viewModel.showLocationPicker = true
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "mountain.2.fill")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.orange)
                        VStack(alignment: .leading, spacing: 0) {
                            Text(snap?.location_name ?? "Half Dome")
                                .font(.subheadline.weight(.semibold))
                                .foregroundStyle(.white)
                                .lineLimit(1)
                            if let region = snap?.location_region, !region.isEmpty {
                                Text(region)
                                    .font(.caption2)
                                    .foregroundStyle(.white.opacity(0.68))
                                    .lineLimit(1)
                            }
                        }
                        Image(systemName: "chevron.down")
                            .font(.caption2.weight(.bold))
                            .foregroundStyle(.white.opacity(0.65))
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 7)
                    .background(.ultraThinMaterial, in: Capsule())
                    .overlay(Capsule().strokeBorder(.white.opacity(0.14), lineWidth: 0.75))
                }
                .buttonStyle(.plain)

                Spacer(minLength: 4)

                // 2D | 3D | Lens mode switcher
                HStack(spacing: 2) {
                    ForEach([MobileCameraMode.map2D, .orbit3D, .lensViewfinder]) { mode in
                        let isActive = (snap?.camera_mode ?? .orbit3D) == mode
                        Button {
                            viewModel.setCameraMode(mode)
                        } label: {
                            Text(mode.shortLabel)
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(isActive ? .black : .white.opacity(0.85))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(
                                    Capsule().fill(isActive ? Color.orange : Color.clear)
                                )
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(3)
                .background(.ultraThinMaterial, in: Capsule())
                .overlay(Capsule().strokeBorder(.white.opacity(0.14), lineWidth: 0.75))

                // Rotating North-up compass rose button
                Button {
                    viewModel.resetNorthUp()
                } label: {
                    ZStack {
                        Circle()
                            .fill(.ultraThinMaterial)
                            .frame(width: 36, height: 36)
                            .overlay(Circle().strokeBorder(.white.opacity(0.14), lineWidth: 0.75))
                        VStack(spacing: -2) {
                            Image(systemName: "location.north.fill")
                                .font(.system(size: 11, weight: .bold))
                                .foregroundStyle(.orange)
                            Text("N")
                                .font(.system(size: 8, weight: .black, design: .rounded))
                                .foregroundStyle(.white.opacity(0.9))
                        }
                        .rotationEffect(.degrees(Double(-(snap?.compass_heading_deg ?? 0))))
                    }
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Reset North Up")
            }

            // Second compact row: pipeline status + quick layer toggle chips
            HStack(spacing: 6) {
                if let pipe = snap?.pipeline, pipe.is_loading {
                    HStack(spacing: 6) {
                        ProgressView()
                            .scaleEffect(0.7)
                            .tint(.orange)
                        Text(pipe.status_label)
                            .font(.caption2.weight(.medium))
                            .foregroundStyle(.white.opacity(0.9))
                            .lineLimit(1)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(.ultraThinMaterial, in: Capsule())
                }

                Spacer(minLength: 0)

                QuickLayerChip(
                    icon: "cloud.sun.fill",
                    label: "Clouds",
                    active: snap?.show_volumetric_clouds ?? true
                ) {
                    viewModel.toggleLayer(clouds: !(snap?.show_volumetric_clouds ?? true))
                }

                QuickLayerChip(
                    icon: "sun.max.trianglebadge.exclamationmark",
                    label: "Rays",
                    active: snap?.show_light_rays ?? true
                ) {
                    viewModel.toggleLayer(rays: !(snap?.show_light_rays ?? true))
                }

                QuickLayerChip(
                    icon: "figure.hiking",
                    label: "Trails",
                    active: snap?.show_trails ?? true
                ) {
                    viewModel.toggleLayer(trails: !(snap?.show_trails ?? true))
                }
            }
        }
        .padding(.horizontal, 12)
    }
}

private struct QuickLayerChip: View {
    let icon: String
    let label: String
    let active: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 4) {
                Image(systemName: icon)
                    .font(.system(size: 10, weight: .semibold))
                Text(label)
                    .font(.caption2.weight(.semibold))
            }
            .foregroundStyle(active ? .white : .white.opacity(0.5))
            .padding(.horizontal, 9)
            .padding(.vertical, 5)
            .background(
                Capsule().fill(active ? Color.orange.opacity(0.28) : Color.black.opacity(0.32))
            )
            .background(.ultraThinMaterial, in: Capsule())
            .overlay(
                Capsule().strokeBorder(
                    active ? Color.orange.opacity(0.65) : Color.white.opacity(0.12),
                    lineWidth: 0.75
                )
            )
        }
        .buttonStyle(.plain)
    }
}
