import SwiftUI

struct LensViewfinderOverlay: View {
    @ObservedObject var viewModel: LightFinderViewModel

    private let focalLengths: [Float] = [14, 16, 24, 35, 50, 70, 85, 135, 200]
    private var snap: MobileStateSnapshot? { viewModel.snapshot }

    var body: some View {
        GeometryReader { geo in
            let frameRect = computeCropRect(in: geo.size, aspect: viewModel.viewfinderAspect.widthOverHeight)

            ZStack {
                // Subtle matte letterbox mask outside camera crop frame
                Path { path in
                    path.addRect(CGRect(origin: .zero, size: geo.size))
                    path.addRect(frameRect)
                }
                .fill(Color.black.opacity(0.45), style: FillStyle(eoFill: true))
                .allowsHitTesting(false)

                // Crisp viewfinder frame + rule-of-thirds grid + center crosshair
                ZStack {
                    Rectangle()
                        .strokeBorder(.white.opacity(0.65), lineWidth: 1.0)

                    if viewModel.showRuleOfThirds {
                        RuleOfThirdsGrid()
                            .stroke(.white.opacity(0.22), lineWidth: 0.75)
                    }

                    // Center focus bracket
                    Image(systemName: "plus")
                        .font(.system(size: 13, weight: .light))
                        .foregroundStyle(.orange.opacity(0.85))
                }
                .frame(width: frameRect.width, height: frameRect.height)
                .position(x: frameRect.midX, y: frameRect.midY)
                .allowsHitTesting(false)

                // Viewfinder telemetry + focal length wheel docked cleanly below top bar / above timeline
                VStack {
                    Spacer()

                    // Live optical telemetry & AR compass lock row
                    HStack(spacing: 8) {
                        if let s = snap {
                            Text(String(format: "%.0fmm · FOV %.0f°×%.0f° · Az %.0f° · Pitch %+.0f°",
                                        s.focal_length_mm, s.horizontal_fov_deg, s.vertical_fov_deg,
                                        s.compass_heading_deg, s.camera_pitch_deg))
                                .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                .foregroundStyle(.white.opacity(0.92))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 5)
                                .background(.ultraThinMaterial, in: Capsule())
                        }

                        Spacer(minLength: 4)

                        // Aspect ratio cycle pill
                        Button {
                            let all = ViewfinderAspectRatio.allCases
                            if let idx = all.firstIndex(of: viewModel.viewfinderAspect) {
                                viewModel.viewfinderAspect = all[(idx + 1) % all.count]
                            }
                        } label: {
                            Text(viewModel.viewfinderAspect.rawValue)
                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                                .foregroundStyle(.white)
                                .padding(.horizontal, 9)
                                .padding(.vertical, 5)
                                .background(.ultraThinMaterial, in: Capsule())
                        }
                        .buttonStyle(.plain)

                        // Live Compass / Gyro lock button
                        Button {
                            viewModel.liveCompassEnabled.toggle()
                        } label: {
                            HStack(spacing: 4) {
                                Image(systemName: viewModel.liveCompassEnabled ? "gyroscope" : "safari")
                                    .font(.caption2.weight(.bold))
                                Text(viewModel.liveCompassEnabled ? "Live Aim" : "Compass")
                                    .font(.caption2.weight(.semibold))
                            }
                            .foregroundStyle(viewModel.liveCompassEnabled ? .black : .white)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(
                                Capsule().fill(viewModel.liveCompassEnabled ? Color.orange : Color.black.opacity(0.45))
                            )
                            .overlay(Capsule().strokeBorder(.white.opacity(0.18), lineWidth: 0.75))
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(.horizontal, 12)

                    // Horizontal full-frame focal length wheel (14mm .. 200mm)
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 6) {
                            ForEach(focalLengths, id: \.self) { mm in
                                let selected = abs((snap?.focal_length_mm ?? 35) - mm) < 2.5
                                Button {
                                    viewModel.setFocalLength(mm)
                                } label: {
                                    Text("\(Int(mm))mm")
                                        .font(.system(size: 12, weight: .bold, design: .monospaced))
                                        .foregroundStyle(selected ? .black : .white.opacity(0.88))
                                        .padding(.horizontal, 11)
                                        .padding(.vertical, 6)
                                        .background(
                                            Capsule().fill(selected ? Color.orange : Color.black.opacity(0.48))
                                        )
                                        .overlay(
                                            Capsule().strokeBorder(
                                                selected ? Color.orange : Color.white.opacity(0.16),
                                                lineWidth: 0.75
                                            )
                                        )
                                }
                                .buttonStyle(.plain)
                            }
                        }
                        .padding(.horizontal, 14)
                    }
                    .padding(.bottom, 6)
                }
            }
        }
    }

    private func computeCropRect(in size: CGSize, aspect: CGFloat) -> CGRect {
        let safeW = max(120, size.width - 28)
        let safeH = max(120, size.height - 270)
        var w = safeW
        var h = w / aspect
        if h > safeH {
            h = safeH
            w = h * aspect
        }
        let x = (size.width - w) * 0.5
        let y = max(104, (size.height - h) * 0.44)
        return CGRect(x: x, y: y, width: w, height: h)
    }
}

private struct RuleOfThirdsGrid: Shape {
    func path(in rect: CGRect) -> Path {
        var p = Path()
        for i in 1...2 {
            let x = rect.minX + rect.width * CGFloat(i) / 3.0
            p.move(to: CGPoint(x: x, y: rect.minY))
            p.addLine(to: CGPoint(x: x, y: rect.maxY))
            let y = rect.minY + rect.height * CGFloat(i) / 3.0
            p.move(to: CGPoint(x: rect.minX, y: y))
            p.addLine(to: CGPoint(x: rect.maxX, y: y))
        }
        return p
    }
}
