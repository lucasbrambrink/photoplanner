import AVFoundation
import CoreLocation
import CoreMotion
import SwiftUI
import UIKit

// MARK: - 6-DOF Attitude & True-North Compass Sensor Manager

/// Combines `CMMotionManager` (`xTrueNorthZVertical` 60 Hz) for AR sky tracking
/// with `CLLocationManager` heading & GPS for 2D tripod compass alignment.
public final class SkyOrientationManager: NSObject, ObservableObject, CLLocationManagerDelegate {
    @Published public var azimuthDeg: Double = 240.0
    @Published public var pitchDeg: Double = 10.0
    @Published public var rollDeg: Double = 0.0
    @Published public var headingDeg: Double = 0.0
    @Published public var userCoordinate: CLLocationCoordinate2D?
    @Published public var isLiveMotionActive: Bool = false

    private let motionManager = CMMotionManager()
    private let locationManager = CLLocationManager()
    private var smoothSinAz: Double = sin(240.0 * .pi / 180.0)
    private var smoothCosAz: Double = cos(240.0 * .pi / 180.0)
    private var smoothPitch: Double = 10.0

    public override init() {
        super.init()
        locationManager.delegate = self
        locationManager.desiredAccuracy = kCLLocationAccuracyBest
    }

    public func start() {
        locationManager.requestWhenInUseAuthorization()
        if CLLocationManager.headingAvailable() {
            locationManager.startUpdatingHeading()
        }
        locationManager.startUpdatingLocation()

        guard motionManager.isDeviceMotionAvailable else {
            isLiveMotionActive = false
            return
        }
        let frame: CMAttitudeReferenceFrame =
            CMMotionManager.availableAttitudeReferenceFrames().contains(.xTrueNorthZVertical)
            ? .xTrueNorthZVertical
            : .xMagneticNorthZVertical

        motionManager.deviceMotionUpdateInterval = 1.0 / 30.0
        motionManager.startDeviceMotionUpdates(using: frame, to: .main) { [weak self] motion, _ in
            guard let self, let m = motion else { return }
            let r = m.attitude.rotationMatrix
            // Rear camera look direction in device frame is (0, 0, -1).
            // Transforming into world frame (X = North, Y = West, Z = Up) via R^T:
            let wx = -r.m31
            let wy = -r.m32
            let wz = -r.m33

            var az = atan2(-wy, wx) * 180.0 / .pi
            if az < 0 { az += 360.0 }
            let pitch = asin(max(-1.0, min(1.0, wz))) * 180.0 / .pi
            let roll = atan2(r.m13, r.m23) * 180.0 / .pi

            // Exponential angular smoothing without 0°/360° wraparound jumps
            let alpha = 0.25
            let azRad = az * .pi / 180.0
            self.smoothSinAz = self.smoothSinAz * (1.0 - alpha) + sin(azRad) * alpha
            self.smoothCosAz = self.smoothCosAz * (1.0 - alpha) + cos(azRad) * alpha
            var smoothedAz = atan2(self.smoothSinAz, self.smoothCosAz) * 180.0 / .pi
            if smoothedAz < 0 { smoothedAz += 360.0 }

            self.smoothPitch = self.smoothPitch * (1.0 - alpha) + pitch * alpha
            self.azimuthDeg = smoothedAz
            self.pitchDeg = self.smoothPitch
            self.rollDeg = roll
            self.isLiveMotionActive = true
        }
    }

    public func stop() {
        motionManager.stopDeviceMotionUpdates()
        locationManager.stopUpdatingHeading()
        locationManager.stopUpdatingLocation()
    }

    /// Allows touch-panning in Simulator or when device motion isn't active.
    public func applyManualPan(deltaAz: Double, deltaPitch: Double) {
        var nextAz = (azimuthDeg + deltaAz).truncatingRemainder(dividingBy: 360.0)
        if nextAz < 0 { nextAz += 360.0 }
        azimuthDeg = nextAz
        pitchDeg = max(-25.0, min(75.0, pitchDeg + deltaPitch))
        headingDeg = nextAz
    }

    public func locationManager(_ manager: CLLocationManager, didUpdateHeading newHeading: CLHeading) {
        let deg = newHeading.trueHeading >= 0 ? newHeading.trueHeading : newHeading.magneticHeading
        DispatchQueue.main.async {
            self.headingDeg = deg
            if !self.isLiveMotionActive {
                self.azimuthDeg = deg
            }
        }
    }

    public func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        if let loc = locations.last {
            DispatchQueue.main.async {
                self.userCoordinate = loc.coordinate
            }
        }
    }
}

// MARK: - Live AVFoundation Rear Camera Preview (Graceful Simulator Fallback)

private final class CameraPreviewUIView: UIView {
    override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
}

private struct LiveCameraBackdrop: UIViewRepresentable {
    let isAuthorized: Bool

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> CameraPreviewUIView {
        let view = CameraPreviewUIView()
        view.backgroundColor = .clear
        view.previewLayer.videoGravity = .resizeAspectFill
        if isAuthorized {
            context.coordinator.startSession(on: view.previewLayer)
        }
        return view
    }

    func updateUIView(_ uiView: CameraPreviewUIView, context: Context) {
        if isAuthorized {
            context.coordinator.startSession(on: uiView.previewLayer)
        }
    }

    static func dismantleUIView(_ uiView: CameraPreviewUIView, coordinator: Coordinator) {
        coordinator.stopSession()
    }

    final class Coordinator {
        private let session = AVCaptureSession()
        private let queue = DispatchQueue(label: "app.photoplanner.ar.camera")
        private var configured = false

        func startSession(on layer: AVCaptureVideoPreviewLayer) {
            layer.session = session
            queue.async { [weak self] in
                guard let self else { return }
                if !self.configured {
                    self.session.beginConfiguration()
                    self.session.sessionPreset = .high
                    if let cam = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
                       let input = try? AVCaptureDeviceInput(device: cam),
                       self.session.canAddInput(input)
                    {
                        self.session.addInput(input)
                    }
                    self.session.commitConfiguration()
                    self.configured = true
                }
                if !self.session.isRunning {
                    self.session.startRunning()
                }
            }
        }

        func stopSession() {
            queue.async { [weak self] in
                if self?.session.isRunning == true {
                    self?.session.stopRunning()
                }
            }
        }
    }
}

// MARK: - Combined AR Sky Sun-Path & 2D Horizon Compass Tab

public struct ARSkyCompassView: View {
    @EnvironmentObject private var store: FieldStore
    @StateObject private var sensors = SkyOrientationManager()

    @State private var mode: Int = 0 // 0 = AR Sky, 1 = 2D Compass
    @State private var scrubHour: Double = 16.5
    @State private var cameraAuthorized: Bool = false
    @State private var hasInitialized: Bool = false
    @State private var lastDrag: CGSize = .zero
    @State private var selectedLensMm: Int? = nil // nil = Off, or 24, 35, 50, 70, 135
    @State private var showToolsSheet: Bool = false

    public init() {}

    private var activeSun: SolarMath.SolarPosition {
        SolarMath.solarPositionAtLocalHour(
            lat: store.activeStop.lat,
            lon: store.activeStop.lon,
            dateStr: store.dateStr,
            localHour: scrubHour,
            utcOffsetSeconds: store.utcOffsetSeconds
        )
    }

    private var activeMoon: SolarMath.MoonPosition {
        SolarMath.moonPositionAtLocalHour(
            lat: store.activeStop.lat,
            lon: store.activeStop.lon,
            dateStr: store.dateStr,
            localHour: scrubHour,
            utcOffsetSeconds: store.utcOffsetSeconds
        )
    }

    private var dailyTrack: [SolarMath.SolarPosition] {
        SolarMath.dailySunTrack(
            lat: store.activeStop.lat,
            lon: store.activeStop.lon,
            dateStr: store.dateStr,
            utcOffsetSeconds: store.utcOffsetSeconds,
            stepMinutes: 15
        )
    }

    private var dailyMoonTrack: [SolarMath.MoonPosition] {
        SolarMath.dailyMoonTrack(
            lat: store.activeStop.lat,
            lon: store.activeStop.lon,
            dateStr: store.dateStr,
            utcOffsetSeconds: store.utcOffsetSeconds,
            stepMinutes: 25
        )
    }

    private var ridgeAtSunDeg: Double {
        SolarMath.sampleHorizon(ring: store.activeHorizonRingDeg, azimuthDeg: activeSun.azimuthDeg)
    }

    public var body: some View {
        NavigationStack {
            ZStack {
                if mode == 0 {
                    arSkyView
                } else {
                    compass2DView
                }

                VStack(spacing: 8) {
                    HStack {
                        Spacer()
                        Picker("View Mode", selection: $mode) {
                            Text("AR Sky + Ridge").tag(0)
                            Text("2D Compass").tag(1)
                        }
                        .pickerStyle(.segmented)
                        .frame(width: 224)
                        .padding(4)
                        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 10))
                        Spacer()
                    }
                    .padding(.top, 8)

                    if mode == 0 {
                        lensFrameSelectorBar
                    }

                    Spacer()
                }
            }
            .navigationTitle(store.activeStop.name)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        showToolsSheet = true
                    } label: {
                        Image(systemName: "camera.aperture")
                            .foregroundStyle(.yellow)
                    }
                    .accessibilityLabel("Field Toolkit")
                }
            }
            .sheet(isPresented: $showToolsSheet) {
                FieldToolsView()
                    .environmentObject(store)
            }
            .onAppear {
                sensors.start()
                requestCameraPermissionIfNeeded()
                if !hasInitialized {
                    let events = store.currentSolarEvents
                    scrubHour = store.vantagesResponse?.light_script?.afternoon_raking_peak_h
                        ?? events.trueCutoffHour
                        ?? store.currentLocalHour()
                    // Point default simulator view straight at the golden-hour sun!
                    let initialSun = SolarMath.solarPositionAtLocalHour(
                        lat: store.activeStop.lat,
                        lon: store.activeStop.lon,
                        dateStr: store.dateStr,
                        localHour: scrubHour,
                        utcOffsetSeconds: store.utcOffsetSeconds
                    )
                    if !sensors.isLiveMotionActive {
                        sensors.azimuthDeg = initialSun.azimuthDeg
                        sensors.pitchDeg = max(6.0, initialSun.elevationDeg + 4.0)
                    }
                    hasInitialized = true
                }
            }
            .onDisappear {
                sensors.stop()
            }
        }
    }

    private var lensFrameSelectorBar: some View {
        let presets: [(String, Int?)] = [("Wide", nil), ("35mm", 35), ("50mm", 50), ("70mm", 70), ("135mm", 135)]
        return HStack(spacing: 6) {
            ForEach(presets, id: \.0) { label, mm in
                let active = selectedLensMm == mm
                Button {
                    withAnimation(.easeInOut(duration: 0.18)) {
                        selectedLensMm = mm
                    }
                } label: {
                    Text(label)
                        .font(.caption2.bold())
                        .padding(.horizontal, 9)
                        .padding(.vertical, 5)
                        .background(active ? Color.yellow : Color.black.opacity(0.45), in: Capsule())
                        .foregroundStyle(active ? .black : .white)
                }
            }
        }
    }

    // MARK: - Live AR Sky + 3D Terrain Ridge Cutoff View

    private var arSkyView: some View {
        ZStack(alignment: .bottom) {
            // Synthetic twilight sky fallback (always beneath live camera feed; visible in Simulator!)
            LinearGradient(
                colors: [
                    Color(red: 0.04, green: 0.08, blue: 0.19),
                    Color(red: 0.14, green: 0.18, blue: 0.34),
                    Color(red: 0.36, green: 0.23, blue: 0.26),
                    Color(red: 0.08, green: 0.09, blue: 0.13),
                ],
                startPoint: .top,
                endPoint: .bottom
            )
            .ignoresSafeArea()

            #if !targetEnvironment(simulator)
            if cameraAuthorized {
                LiveCameraBackdrop(isAuthorized: cameraAuthorized)
                    .ignoresSafeArea()
            }
            #endif

            // Real-time AR Canvas Projection (3D DEM Ridge Silhouette + Full Sun/Moon Path + Lens Frame)
            arOverlayCanvas
                .ignoresSafeArea()
                .gesture(
                    DragGesture()
                        .onChanged { val in
                            guard !sensors.isLiveMotionActive else { return }
                            let dx = val.translation.width - lastDrag.width
                            let dy = val.translation.height - lastDrag.height
                            lastDrag = val.translation
                            sensors.applyManualPan(deltaAz: -Double(dx) * 0.25, deltaPitch: Double(dy) * 0.18)
                        }
                        .onEnded { _ in lastDrag = .zero }
                )

            // Bottom AR Telemetry & Time Scrubber
            arControlDock
                .padding(.horizontal, 14)
                .padding(.bottom, 12)
        }
    }

    private var arOverlayCanvas: some View {
        let horizonRing = store.activeHorizonRingDeg
        let track = dailyTrack
        let moonTrack = dailyMoonTrack
        let sunNow = activeSun
        let moonNow = activeMoon
        let lensMm = selectedLensMm
        let camAz = sensors.azimuthDeg
        let camPitch = sensors.pitchDeg
        let subjectBearing: Double? = {
            if let v = store.selectedVantage {
                return SolarMath.bearingDegrees(from: v.coordinate, to: store.activeStop.coordinate)
            }
            if let user = sensors.userCoordinate {
                return SolarMath.bearingDegrees(from: user, to: store.activeStop.coordinate)
            }
            return nil
        }()

        // Typical iPhone wide-angle lens FOV in portrait (~24mm eq.)
        let hFovDeg = 58.0
        let vFovDeg = 76.0

        return Canvas { ctx, size in
            func wrapDelta(_ deg: Double) -> Double {
                var d = (deg - camAz).truncatingRemainder(dividingBy: 360.0)
                if d > 180.0 { d -= 360.0 }
                if d < -180.0 { d += 360.0 }
                return d
            }

            func project(az: Double, el: Double) -> CGPoint? {
                let dAz = wrapDelta(az)
                guard abs(dAz) <= hFovDeg * 0.82 else { return nil }
                let x = size.width * 0.5 + CGFloat(dAz / hFovDeg) * size.width
                let y = size.height * 0.5 - CGFloat((el - camPitch) / vFovDeg) * size.height
                return CGPoint(x: x, y: y)
            }

            // 1. True 0° mathematical horizon line
            let yHorizon = size.height * 0.5 - CGFloat((0.0 - camPitch) / vFovDeg) * size.height
            var hLine = Path()
            hLine.move(to: CGPoint(x: 0, y: yHorizon))
            hLine.addLine(to: CGPoint(x: size.width, y: yHorizon))
            ctx.stroke(hLine, with: .color(.white.opacity(0.28)), style: StrokeStyle(lineWidth: 1, dash: [5, 5]))

            // 2. 3D DEM Terrain Ridge Silhouette from `horizon_ring_deg`
            if horizonRing.count >= 360 {
                var ridgePath = Path()
                var fillPath = Path()
                var started = false
                let steps = 90
                for i in 0...steps {
                    let frac = Double(i) / Double(steps)
                    let dAz = (frac - 0.5) * hFovDeg * 1.15
                    var az = (camAz + dAz).truncatingRemainder(dividingBy: 360.0)
                    if az < 0 { az += 360.0 }
                    let ridgeEl = SolarMath.sampleHorizon(ring: horizonRing, azimuthDeg: az)
                    let x = size.width * 0.5 + CGFloat(dAz / hFovDeg) * size.width
                    let y = size.height * 0.5 - CGFloat((ridgeEl - camPitch) / vFovDeg) * size.height
                    let pt = CGPoint(x: x, y: y)
                    if !started {
                        ridgePath.move(to: pt)
                        fillPath.move(to: CGPoint(x: x, y: size.height))
                        fillPath.addLine(to: pt)
                        started = true
                    } else {
                        ridgePath.addLine(to: pt)
                        fillPath.addLine(to: pt)
                    }
                }
                fillPath.addLine(to: CGPoint(x: size.width + 40, y: size.height))
                fillPath.closeSubpath()

                ctx.fill(fillPath, with: .color(Color.black.opacity(0.42)))
                ctx.stroke(ridgePath, with: .color(.cyan.opacity(0.85)), style: StrokeStyle(lineWidth: 2.2))
            }

            // 3. Cardinal Compass Ticks along 0° Horizon
            let cardinals: [(String, Double)] = [
                ("N", 0), ("NE", 45), ("E", 90), ("SE", 135),
                ("S", 180), ("SW", 225), ("W", 270), ("NW", 315),
            ]
            for (lbl, az) in cardinals {
                if let pt = project(az: az, el: 0.0) {
                    let tick = Path { p in
                        p.move(to: CGPoint(x: pt.x, y: pt.y - 6))
                        p.addLine(to: CGPoint(x: pt.x, y: pt.y + 6))
                    }
                    ctx.stroke(tick, with: .color(lbl == "N" ? .red : .white.opacity(0.6)), lineWidth: 1.5)
                    ctx.draw(
                        Text(lbl).font(.caption2.bold()).foregroundStyle(lbl == "N" ? .red : .white.opacity(0.8)),
                        at: CGPoint(x: pt.x, y: pt.y + 16)
                    )
                }
            }

            // 4a. Daily Moon Path Arc (indigo-silver dashed curve)
            let moonTint = Color(red: 0.72, green: 0.78, blue: 1.0)
            var moonArc = Path()
            var moonStarted = false
            for sample in moonTrack where sample.elevationDeg > -6.0 {
                if let pt = project(az: sample.azimuthDeg, el: sample.elevationDeg) {
                    if !moonStarted {
                        moonArc.move(to: pt)
                        moonStarted = true
                    } else {
                        moonArc.addLine(to: pt)
                    }
                } else {
                    moonStarted = false
                }
            }
            ctx.stroke(moonArc, with: .color(moonTint.opacity(0.55)), style: StrokeStyle(lineWidth: 1.8, dash: [4, 5]))

            // Active Moon Disk
            if moonNow.elevationDeg > -8.0, let mPt = project(az: moonNow.azimuthDeg, el: moonNow.elevationDeg) {
                let outer = CGRect(x: mPt.x - 16, y: mPt.y - 16, width: 32, height: 32)
                ctx.fill(Path(ellipseIn: outer), with: .color(moonTint.opacity(0.2)))
                let core = CGRect(x: mPt.x - 8, y: mPt.y - 8, width: 16, height: 16)
                ctx.fill(Path(ellipseIn: core), with: .color(moonTint))
                ctx.draw(
                    Text(String(format: "☾ %.0f%%", moonNow.illuminationPct))
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(moonTint),
                    at: CGPoint(x: mPt.x, y: mPt.y + 18)
                )
            }

            // 4b. Full Daily Sun Path Arc + Hourly Labels
            var sunArc = Path()
            var arcStarted = false
            for sample in track where sample.elevationDeg > -8.0 {
                if let pt = project(az: sample.azimuthDeg, el: sample.elevationDeg) {
                    if !arcStarted {
                        sunArc.move(to: pt)
                        arcStarted = true
                    } else {
                        sunArc.addLine(to: pt)
                    }
                    // Label whole hours cleanly
                    let nearestHour = sample.localHour.rounded()
                    if abs(sample.localHour - nearestHour) < 0.02 && sample.elevationDeg > -2.0 {
                        let hrInt = Int(nearestHour) % 24
                        let hrStr = hrInt == 12 ? "12p" : (hrInt > 12 ? "\(hrInt - 12)p" : "\(hrInt)a")
                        let dotRect = CGRect(x: pt.x - 3, y: pt.y - 3, width: 6, height: 6)
                        ctx.fill(Path(ellipseIn: dotRect), with: .color(.yellow.opacity(0.85)))
                        ctx.draw(
                            Text(hrStr).font(.system(size: 10, weight: .semibold)).foregroundStyle(.yellow),
                            at: CGPoint(x: pt.x, y: pt.y - 14)
                        )
                    }
                } else {
                    arcStarted = false
                }
            }
            ctx.stroke(sunArc, with: .color(.yellow.opacity(0.75)), style: StrokeStyle(lineWidth: 2.5, dash: [6, 4]))

            // 5. Glowing Active Solar Disk at `scrubHour`
            if let sunPt = project(az: sunNow.azimuthDeg, el: sunNow.elevationDeg) {
                let aboveRidge = sunNow.elevationDeg >= SolarMath.sampleHorizon(ring: horizonRing, azimuthDeg: sunNow.azimuthDeg)
                let glowColor = aboveRidge ? Color.yellow : Color.orange.opacity(0.6)
                let outer = CGRect(x: sunPt.x - 24, y: sunPt.y - 24, width: 48, height: 48)
                ctx.fill(Path(ellipseIn: outer), with: .color(glowColor.opacity(0.24)))
                let core = CGRect(x: sunPt.x - 11, y: sunPt.y - 11, width: 22, height: 22)
                ctx.fill(Path(ellipseIn: core), with: .color(glowColor))
                ctx.stroke(Path(ellipseIn: core), with: .color(.white), lineWidth: 1.5)
                ctx.draw(
                    Text(SolarMath.formatClockHour(scrubHour))
                        .font(.caption2.bold())
                        .foregroundStyle(.white),
                    at: CGPoint(x: sunPt.x, y: sunPt.y + 24)
                )
            }

            // 6. Subject Bearing Beacon
            if let sAz = subjectBearing, let pt = project(az: sAz, el: SolarMath.sampleHorizon(ring: horizonRing, azimuthDeg: sAz) + 2.0) {
                let pill = CGRect(x: pt.x - 4, y: pt.y - 4, width: 8, height: 8)
                ctx.fill(Path(ellipseIn: pill), with: .color(.cyan))
                ctx.draw(
                    Text("▲ \(store.activeStop.name)")
                        .font(.caption2.bold())
                        .foregroundStyle(.cyan),
                    at: CGPoint(x: pt.x, y: pt.y - 14)
                )
            }

            // 7. Optical Focal-Length Viewfinder Crop Frame (3:2 Full-Frame equivalent)
            if let mm = lensMm {
                let lensHFov = 2.0 * atan(36.0 / (2.0 * Double(mm))) * 180.0 / .pi
                let lensVFov = 2.0 * atan(24.0 / (2.0 * Double(mm))) * 180.0 / .pi
                let boxW = min(size.width * 0.92, max(68.0, CGFloat(lensHFov / hFovDeg) * size.width))
                let boxH = min(size.height * 0.60, max(46.0, CGFloat(lensVFov / vFovDeg) * size.height))
                let rect = CGRect(
                    x: (size.width - boxW) * 0.5,
                    y: (size.height - boxH) * 0.5,
                    width: boxW,
                    height: boxH
                )
                ctx.stroke(Path(rect), with: .color(.yellow.opacity(0.9)), lineWidth: 1.8)
                // Rule-of-thirds lines inside crop box
                var thirds = Path()
                thirds.move(to: CGPoint(x: rect.minX + boxW / 3, y: rect.minY))
                thirds.addLine(to: CGPoint(x: rect.minX + boxW / 3, y: rect.maxY))
                thirds.move(to: CGPoint(x: rect.minX + 2 * boxW / 3, y: rect.minY))
                thirds.addLine(to: CGPoint(x: rect.minX + 2 * boxW / 3, y: rect.maxY))
                thirds.move(to: CGPoint(x: rect.minX, y: rect.minY + boxH / 3))
                thirds.addLine(to: CGPoint(x: rect.maxX, y: rect.minY + boxH / 3))
                thirds.move(to: CGPoint(x: rect.minX, y: rect.minY + 2 * boxH / 3))
                thirds.addLine(to: CGPoint(x: rect.maxX, y: rect.minY + 2 * boxH / 3))
                ctx.stroke(thirds, with: .color(.yellow.opacity(0.32)), lineWidth: 0.9)
                ctx.draw(
                    Text("\(mm)mm FF · 3:2")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(.yellow),
                    at: CGPoint(x: rect.minX + 44, y: rect.minY - 10)
                )
            }

            // 8. Center Viewfinder Crosshair
            let cx = size.width * 0.5
            let cy = size.height * 0.5
            var cross = Path()
            cross.move(to: CGPoint(x: cx - 12, y: cy))
            cross.addLine(to: CGPoint(x: cx - 4, y: cy))
            cross.move(to: CGPoint(x: cx + 4, y: cy))
            cross.addLine(to: CGPoint(x: cx + 12, y: cy))
            cross.move(to: CGPoint(x: cx, y: cy - 12))
            cross.addLine(to: CGPoint(x: cx, y: cy - 4))
            cross.move(to: CGPoint(x: cx, y: cy + 4))
            cross.addLine(to: CGPoint(x: cx, y: cy + 12))
            ctx.stroke(cross, with: .color(.white.opacity(0.55)), lineWidth: 1.2)
        }
    }

    private var arControlDock: some View {
        let aboveRidge = activeSun.elevationDeg >= ridgeAtSunDeg
        let events = store.currentSolarEvents

        return VStack(spacing: 8) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(aboveRidge ? "DIRECT SUN ABOVE RIDGE" : "SUN BEHIND TERRAIN RIDGE")
                        .font(.caption2.bold())
                        .foregroundStyle(aboveRidge ? .yellow : .orange)
                    Text(
                        String(
                            format: "Cam %.0f° %@ · Pitch %+.0f° · Sun %+.1f° vs Ridge +%.1f°",
                            sensors.azimuthDeg,
                            SolarMath.cardinalLabel(for: sensors.azimuthDeg),
                            sensors.pitchDeg,
                            activeSun.elevationDeg,
                            ridgeAtSunDeg
                        )
                    )
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.white.opacity(0.9))
                }
                Spacer()
                if !sensors.isLiveMotionActive {
                    Text("Drag Sky")
                        .font(.caption2.weight(.semibold))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(Color.cyan.opacity(0.22), in: Capsule())
                        .foregroundStyle(.cyan)
                }
            }

            Slider(value: $scrubHour, in: 0.0...23.9, step: 0.05)
                .tint(.yellow)

            HStack(spacing: 8) {
                quickJumpButton("First Light", hour: store.vantagesResponse?.light_script?.first_light_h ?? events.trueFirstLightHour ?? 6.8)
                quickJumpButton("Now", hour: store.currentLocalHour())
                quickJumpButton("Ridge Cutoff", hour: store.vantagesResponse?.light_script?.last_direct_light_h ?? events.trueCutoffHour ?? 17.0)
                Spacer()
                Text(SolarMath.formatClockHour(scrubHour))
                    .font(.caption.bold().monospacedDigit())
                    .foregroundStyle(.yellow)
            }
        }
        .padding(12)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))
        .overlay(
            RoundedRectangle(cornerRadius: 16)
                .stroke(Color.white.opacity(0.15), lineWidth: 1)
        )
    }

    private func quickJumpButton(_ title: String, hour: Double) -> some View {
        Button {
            scrubHour = hour
            if !sensors.isLiveMotionActive {
                let targetSun = SolarMath.solarPositionAtLocalHour(
                    lat: store.activeStop.lat,
                    lon: store.activeStop.lon,
                    dateStr: store.dateStr,
                    localHour: hour,
                    utcOffsetSeconds: store.utcOffsetSeconds
                )
                sensors.azimuthDeg = targetSun.azimuthDeg
                sensors.pitchDeg = max(6.0, targetSun.elevationDeg + 4.0)
            }
        } label: {
            Text(title)
                .font(.caption2.weight(.semibold))
                .padding(.horizontal, 9)
                .padding(.vertical, 5)
                .background(Color.white.opacity(0.12), in: Capsule())
                .foregroundStyle(.white)
        }
    }

    // MARK: - Upgraded 2D Tripod Compass + 360° Horizon Radar

    private var compass2DView: some View {
        let events = store.currentSolarEvents
        let horizonRing = store.activeHorizonRingDeg
        let heading = sensors.headingDeg

        return VStack(spacing: 16) {
            Spacer().frame(height: 44)

            Text("TRIPOD SUN & RIDGE RADAR COMPASS")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)

            Text(
                String(
                    format: "Heading %.0f° %@  ·  Sun %.0f° / %+.1f°",
                    heading,
                    SolarMath.cardinalLabel(for: heading),
                    activeSun.azimuthDeg,
                    activeSun.elevationDeg
                )
            )
            .font(.subheadline.monospacedDigit())
            .foregroundStyle(.yellow)

            ZStack {
                Circle()
                    .fill(Color(red: 0.05, green: 0.08, blue: 0.16))
                    .overlay(Circle().stroke(Color.white.opacity(0.22), lineWidth: 2))

                // 360° Polar Terrain Horizon Obstruction Radar Polygon (higher ridge = closer to center!)
                Canvas { ctx, size in
                    let center = CGPoint(x: size.width * 0.5, y: size.height * 0.5)
                    let maxR = min(size.width, size.height) * 0.44
                    if horizonRing.count >= 360 {
                        var poly = Path()
                        for az in stride(from: 0, through: 360, by: 3) {
                            let ridgeDeg = horizonRing[az % 360]
                            // 0° horizon sits at outer ring; 25° steep ridge pushes inward to show sky blocking
                            let clamped = min(28.0, max(0.0, ridgeDeg))
                            let r = maxR * (1.0 - clamped / 34.0)
                            let theta = (Double(az) - heading - 90.0) * .pi / 180.0
                            let pt = CGPoint(x: center.x + cos(theta) * r, y: center.y + sin(theta) * r)
                            if az == 0 { poly.move(to: pt) } else { poly.addLine(to: pt) }
                        }
                        poly.closeSubpath()
                        ctx.fill(poly, with: .color(Color.cyan.opacity(0.14)))
                        ctx.stroke(poly, with: .color(Color.cyan.opacity(0.7)), lineWidth: 1.5)
                    }
                }

                // Rotating cardinal dial
                ZStack {
                    Text("N").foregroundStyle(.red).bold().offset(y: -112)
                    Text("E").foregroundStyle(.secondary).offset(x: 112)
                    Text("S").foregroundStyle(.secondary).offset(y: 112)
                    Text("W").foregroundStyle(.secondary).offset(x: -112)
                }
                .rotationEffect(.degrees(-heading))

                // Sunrise ray
                compassRay(color: .orange.opacity(0.7), length: 95, angleDeg: events.sunriseAzimuthDeg - heading)
                // Sunset ray
                compassRay(color: .pink.opacity(0.7), length: 95, angleDeg: events.sunsetAzimuthDeg - heading)
                // Active scrubbed sun vector
                VStack(spacing: 0) {
                    Circle().fill(.yellow).frame(width: 14, height: 14)
                    Rectangle().fill(.yellow).frame(width: 3, height: 92)
                    Spacer().frame(height: 106)
                }
                .rotationEffect(.degrees(activeSun.azimuthDeg - heading))

                // Phone lubber triangle
                Image(systemName: "arrowtriangle.up.fill")
                    .foregroundStyle(.cyan)
                    .offset(y: -134)

                Circle().fill(.white).frame(width: 8, height: 8)
            }
            .frame(width: 270, height: 270)

            Text("Cyan ring shows your 360° 3D DEM sky clearance — indents mark tall ridges blocking low sun.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 28)

            arControlDock
                .padding(.horizontal, 14)

            Spacer()
        }
        .background(Color(red: 0.04, green: 0.055, blue: 0.095).ignoresSafeArea())
    }

    private func compassRay(color: Color, length: CGFloat, angleDeg: Double) -> some View {
        VStack(spacing: 0) {
            Rectangle().fill(color).frame(width: 2, height: length)
            Spacer().frame(height: length)
        }
        .rotationEffect(.degrees(angleDeg))
    }

    private func requestCameraPermissionIfNeeded() {
        #if !targetEnvironment(simulator)
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            cameraAuthorized = true
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { granted in
                DispatchQueue.main.async { self.cameraAuthorized = granted }
            }
        default:
            cameraAuthorized = false
        }
        #endif
    }
}
