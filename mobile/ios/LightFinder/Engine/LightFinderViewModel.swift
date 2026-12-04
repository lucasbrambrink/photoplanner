import Combine
import CoreLocation
import CoreMotion
import Foundation
import QuartzCore
import UIKit

enum ViewfinderAspectRatio: String, CaseIterable, Identifiable {
    case fullFrame3x2 = "3:2"
    case cinema16x9 = "16:9"
    case portrait4x5 = "4:5"

    var id: String { rawValue }

    var widthOverHeight: CGFloat {
        switch self {
        case .fullFrame3x2: return 3.0 / 2.0
        case .cinema16x9: return 16.0 / 9.0
        case .portrait4x5: return 4.0 / 5.0
        }
    }
}

@MainActor
final class LightFinderViewModel: NSObject, ObservableObject {
    @Published private(set) var snapshot: MobileStateSnapshot?
    @Published private(set) var engineError: String?
    @Published var showLocationPicker: Bool = false
    @Published var showBriefSheet: Bool = false
    @Published var liveCompassEnabled: Bool = false {
        didSet { updateMotionSensors() }
    }
    @Published var viewfinderAspect: ViewfinderAspectRatio = .fullFrame3x2
    @Published var showRuleOfThirds: Bool = true
    @Published var placeSearchQuery: String = ""
    @Published private(set) var placeSearchResults: [MobilePlaceResult] = []
    @Published private(set) var isSearchingPlaces: Bool = false

    let bridge = LightFinderBridge()

    private var displayLink: CADisplayLink?
    private var lastFrameTimestamp: CFTimeInterval = 0
    private let impactLight = UIImpactFeedbackGenerator(style: .light)
    private let impactMedium = UIImpactFeedbackGenerator(style: .medium)

    private let locationManager = CLLocationManager()
    private let motionManager = CMMotionManager()
    private var pendingGpsSelection = false
    private var latestHeadingDeg: Float = 0

    override init() {
        super.init()
        locationManager.delegate = self
        locationManager.desiredAccuracy = kCLLocationAccuracyBest
    }

    deinit {
        displayLink?.invalidate()
        motionManager.stopDeviceMotionUpdates()
    }

    func attachMetalLayer(_ layer: CAMetalLayer, pixelWidth: UInt32, pixelHeight: UInt32) {
        guard !bridge.isAttached else {
            bridge.resize(width: pixelWidth, height: pixelHeight)
            return
        }
        if bridge.attach(metalLayer: layer, width: pixelWidth, height: pixelHeight, initialSlug: "half-dome") {
            engineError = nil
            refreshSnapshot()
            bridge.renderIfNeeded()
            startDisplayLink()
        } else {
            let err = bridge.lastError()
            engineError = err.isEmpty ? "Metal renderer failed to initialize." : err
        }
    }

    func resizeViewport(pixelWidth: UInt32, pixelHeight: UInt32) {
        bridge.resize(width: pixelWidth, height: pixelHeight)
    }

    private func startDisplayLink() {
        displayLink?.invalidate()
        lastFrameTimestamp = CACurrentMediaTime()
        let link = CADisplayLink(target: self, selector: #selector(handleDisplayLink(_:)))
        link.preferredFrameRateRange = CAFrameRateRange(minimum: 30, maximum: 60, preferred: 60)
        link.add(to: .main, forMode: .common)
        displayLink = link
    }

    @objc private func handleDisplayLink(_ link: CADisplayLink) {
        let now = link.timestamp
        let dt = Float(max(0.0, min(0.1, now - lastFrameTimestamp)))
        lastFrameTimestamp = now

        let stateChanged = bridge.tick(dtSecs: dt)
        bridge.renderIfNeeded()
        if stateChanged {
            refreshSnapshot()
        }
    }

    func refreshSnapshot() {
        snapshot = bridge.snapshot()
    }

    // MARK: - Scene & Time Commands

    func selectPreset(_ slug: String) {
        impactMedium.impactOccurred()
        bridge.selectPreset(slug: slug)
        refreshSnapshot()
        showLocationPicker = false
    }

    func selectPlace(_ place: MobilePlaceResult) {
        impactMedium.impactOccurred()
        bridge.selectLocation(
            name: place.name,
            region: place.subtitle,
            lat: place.lat,
            lon: place.lon,
            elevM: place.elev_m
        )
        refreshSnapshot()
        showLocationPicker = false
    }

    func requestCurrentGPSLocation() {
        pendingGpsSelection = true
        let status = locationManager.authorizationStatus
        if status == .notDetermined {
            locationManager.requestWhenInUseAuthorization()
        } else if status == .authorizedWhenInUse || status == .authorizedAlways {
            locationManager.requestLocation()
        }
    }

    func performPlaceSearch() {
        let query = placeSearchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard query.count >= 2 else {
            placeSearchResults = []
            return
        }
        isSearchingPlaces = true
        let bridgeRef = bridge
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let results = bridgeRef.searchPlaces(query: query)
            DispatchQueue.main.async {
                self?.placeSearchResults = results
                self?.isSearchingPlaces = false
            }
        }
    }

    func setCameraMode(_ mode: MobileCameraMode) {
        impactLight.impactOccurred()
        if mode != .lensViewfinder {
            liveCompassEnabled = false
        }
        bridge.setCameraMode(mode)
        refreshSnapshot()
    }

    func resetNorthUp() {
        impactLight.impactOccurred()
        bridge.resetNorthUp()
        refreshSnapshot()
    }

    func setFocalLength(_ mm: Float) {
        impactLight.impactOccurred()
        bridge.setFocalLengthMM(mm)
        refreshSnapshot()
    }

    func setLocalHour(_ hour: Float) {
        bridge.setLocalHour(hour)
        refreshSnapshot()
    }

    func stepDate(_ deltaDays: Int32) {
        impactLight.impactOccurred()
        bridge.stepDate(deltaDays: deltaDays)
        refreshSnapshot()
    }

    func jumpToWindow(date: String, localHour: Float) {
        impactMedium.impactOccurred()
        bridge.setDate(date)
        bridge.setLocalHour(localHour)
        refreshSnapshot()
    }

    func jumpSunrise() {
        impactLight.impactOccurred()
        bridge.jumpSunrise()
        refreshSnapshot()
    }

    func jumpSunset() {
        impactLight.impactOccurred()
        bridge.jumpSunset()
        refreshSnapshot()
    }

    func jumpAstro() {
        impactLight.impactOccurred()
        bridge.jumpAstro()
        refreshSnapshot()
    }

    func toggleTimelapse() {
        impactLight.impactOccurred()
        let next = !(snapshot?.is_timelapse_playing ?? false)
        bridge.setTimelapse(next)
        refreshSnapshot()
    }

    func setSurfaceStyle(_ style: MobileSurfaceStyle) {
        impactLight.impactOccurred()
        bridge.setSurfaceStyle(style)
        refreshSnapshot()
    }

    func setWeatherOverride(_ override: MobileWeatherOverride) {
        impactLight.impactOccurred()
        bridge.setWeatherOverride(override)
        refreshSnapshot()
    }

    func setQuantile(_ quantile: MobileQuantile) {
        impactLight.impactOccurred()
        bridge.setQuantile(quantile)
        refreshSnapshot()
    }

    func toggleLayer(
        clouds: Bool? = nil,
        rays: Bool? = nil,
        trails: Bool? = nil,
        trees: Bool? = nil,
        precip: Bool? = nil
    ) {
        guard let s = snapshot else { return }
        impactLight.impactOccurred()
        bridge.setLayers(
            clouds: clouds ?? s.show_volumetric_clouds,
            rays: rays ?? s.show_light_rays,
            trails: trails ?? s.show_trails,
            trees: trees ?? s.show_trees,
            precip: precip ?? s.show_precip
        )
        refreshSnapshot()
    }

    func placeTripodAtPickedSpot() {
        impactMedium.impactOccurred()
        if bridge.placeTripodAtPickedSpot() {
            refreshSnapshot()
        }
    }

    func clearPickedSpot() {
        bridge.clearPickedSpot()
        refreshSnapshot()
    }

    // MARK: - CoreMotion & CoreLocation Live Compass for Lens Viewfinder

    private func updateMotionSensors() {
        guard liveCompassEnabled else {
            motionManager.stopDeviceMotionUpdates()
            locationManager.stopUpdatingHeading()
            return
        }

        if locationManager.authorizationStatus == .notDetermined {
            locationManager.requestWhenInUseAuthorization()
        }
        if CLLocationManager.headingAvailable() {
            locationManager.startUpdatingHeading()
        }
        if motionManager.isDeviceMotionAvailable {
            motionManager.deviceMotionUpdateInterval = 1.0 / 30.0
            motionManager.startDeviceMotionUpdates(
                using: .xMagneticNorthZVertical,
                to: .main
            ) { [weak self] motion, _ in
                guard let self, let motion, self.liveCompassEnabled else { return }
                // Convert portrait phone attitude to photographer pitch (+up / -down)
                let pitchDeg = Float((motion.attitude.pitch - (.pi / 2.0)) * 180.0 / .pi)
                self.bridge.setDeviceAttitude(
                    headingDeg: self.latestHeadingDeg,
                    pitchDeg: max(-75.0, min(85.0, pitchDeg))
                )
                self.refreshSnapshot()
            }
        }
    }
}

extension LightFinderViewModel: CLLocationManagerDelegate {
    nonisolated func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        Task { @MainActor in
            let status = manager.authorizationStatus
            if pendingGpsSelection && (status == .authorizedWhenInUse || status == .authorizedAlways) {
                manager.requestLocation()
            }
        }
    }

    nonisolated func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard let loc = locations.last else { return }
        Task { @MainActor in
            if pendingGpsSelection {
                pendingGpsSelection = false
                bridge.selectLocation(
                    name: "My Location",
                    region: String(format: "%.3f°, %.3f°", loc.coordinate.latitude, loc.coordinate.longitude),
                    lat: loc.coordinate.latitude,
                    lon: loc.coordinate.longitude,
                    elevM: max(0.0, loc.altitude)
                )
                refreshSnapshot()
                showLocationPicker = false
            }
        }
    }

    nonisolated func locationManager(_ manager: CLLocationManager, didUpdateHeading newHeading: CLHeading) {
        let heading = newHeading.trueHeading >= 0 ? newHeading.trueHeading : newHeading.magneticHeading
        Task { @MainActor in
            latestHeadingDeg = Float(heading)
        }
    }

    nonisolated func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        Task { @MainActor in
            pendingGpsSelection = false
        }
    }
}
