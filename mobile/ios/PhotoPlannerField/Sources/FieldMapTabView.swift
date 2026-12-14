import MapKit
import SwiftUI

public struct FieldMapTabView: View {
    @EnvironmentObject private var store: FieldStore
    @State private var cameraPosition: MapCameraPosition = .automatic
    @State private var mapStyleIndex: Int = 0 // 0: Hybrid, 1: Imagery, 2: Standard
    @State private var scrubHour: Double = 16.5
    @State private var hasInitializedHour = false
    @State private var showTrails: Bool = true

    public init() {}

    private var activeMapStyle: MapStyle {
        switch mapStyleIndex {
        case 0: return .hybrid(elevation: .realistic)
        case 1: return .imagery(elevation: .realistic)
        default: return .standard(elevation: .realistic)
        }
    }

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

    private var rayAnchor: CLLocationCoordinate2D {
        store.selectedVantage?.coordinate ?? store.activeStop.coordinate
    }

    public var body: some View {
        NavigationStack {
            ZStack(alignment: .bottom) {
                mapCanvas
                    .ignoresSafeArea(edges: .bottom)

                VStack(spacing: 10) {
                    topControlsOverlay
                    Spacer()
                    sunScrubberHUD
                    if let vantage = store.selectedVantage {
                        selectedVantageCard(vantage)
                    }
                }
                .padding(.horizontal, 14)
                .padding(.bottom, 12)
                .padding(.top, 8)
            }
            .navigationTitle(store.activeStop.name)
            .navigationBarTitleDisplayMode(.inline)
            .onAppear {
                if !hasInitializedHour {
                    scrubHour = store.vantagesResponse?.light_script?.afternoon_raking_peak_h ?? store.currentLocalHour()
                    hasInitializedHour = true
                }
                recenterCamera()
            }
            .onChange(of: store.activeStopId) { _, _ in
                recenterCamera()
            }
        }
    }

    // MARK: - MapKit 3D Canvas

    private var mapCanvas: some View {
        let events = store.currentSolarEvents
        let sunriseEnd = SolarMath.destinationPoint(from: rayAnchor, bearingDeg: events.sunriseAzimuthDeg, distanceKm: 10.0)
        let sunsetEnd = SolarMath.destinationPoint(from: rayAnchor, bearingDeg: events.sunsetAzimuthDeg, distanceKm: 10.0)
        let activeSunEnd = SolarMath.destinationPoint(from: rayAnchor, bearingDeg: activeSun.azimuthDeg, distanceKm: 10.0)
        let activeMoonEnd = SolarMath.destinationPoint(from: rayAnchor, bearingDeg: activeMoon.azimuthDeg, distanceKm: 10.0)

        return Map(position: $cameraPosition) {
            // Real Hiking Trails from `/v1/trails`
            if showTrails {
                ForEach(Array(store.trails.prefix(8))) { trail in
                    let coords = trail.coordinates
                    if coords.count >= 2 {
                        MapPolyline(coordinates: coords)
                            .stroke(Color.green.opacity(0.82), lineWidth: 2.8)
                    }
                    Annotation(trail.trailhead_name, coordinate: trail.trailheadCoordinate) {
                        HStack(spacing: 3) {
                            Image(systemName: "figure.hiking")
                                .font(.system(size: 10, weight: .bold))
                            Text(String(format: "%.1f mi", trail.distance_miles))
                                .font(.system(size: 9, weight: .bold))
                        }
                        .padding(.horizontal, 6)
                        .padding(.vertical, 3)
                        .background(Color.green.opacity(0.9), in: Capsule())
                        .foregroundStyle(.black)
                    }
                }
            }

            // Sunrise & Sunset azimuth rays
            MapPolyline(coordinates: [rayAnchor, sunriseEnd])
                .stroke(Color.orange.opacity(0.75), style: StrokeStyle(lineWidth: 2.5, dash: [6, 4]))

            MapPolyline(coordinates: [rayAnchor, sunsetEnd])
                .stroke(Color.pink.opacity(0.75), style: StrokeStyle(lineWidth: 2.5, dash: [6, 4]))

            // Live scrubbed Sun azimuth ray
            MapPolyline(coordinates: [rayAnchor, activeSunEnd])
                .stroke(Color.yellow, lineWidth: 3.5)

            // Live scrubbed Moon azimuth ray
            MapPolyline(coordinates: [rayAnchor, activeMoonEnd])
                .stroke(Color(red: 0.7, green: 0.76, blue: 1.0).opacity(0.85), style: StrokeStyle(lineWidth: 2.4, dash: [3, 4]))

            // Selected Vantage -> Subject camera sightline
            if let v = store.selectedVantage {
                MapPolyline(coordinates: [v.coordinate, store.activeStop.coordinate])
                    .stroke(Color.cyan, style: StrokeStyle(lineWidth: 2.5, dash: [4, 4]))
            }

            // Subject peak pin
            Annotation(store.activeStop.name, coordinate: store.activeStop.coordinate) {
                VStack(spacing: 2) {
                    Image(systemName: "mountain.2.fill")
                        .font(.caption.bold())
                        .padding(8)
                        .background(Color.yellow, in: Circle())
                        .foregroundStyle(.black)
                        .shadow(radius: 4)
                    Text("SUBJECT")
                        .font(.system(size: 9, weight: .bold))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(.ultraThinMaterial, in: Capsule())
                }
            }

            // Ranked 3D Vantages
            ForEach(store.vantages) { v in
                let isSelected = store.selectedVantage?.id == v.id
                Annotation("#\(v.rank) \(v.label)", coordinate: v.coordinate) {
                    Button {
                        withAnimation(.spring(response: 0.28)) {
                            store.selectedVantageId = v.id
                        }
                    } label: {
                        VStack(spacing: 2) {
                            Text("#\(v.rank)")
                                .font(.caption2.bold())
                                .padding(.horizontal, 8)
                                .padding(.vertical, 5)
                                .background(
                                    Capsule().fill(isSelected ? Color.cyan : Color(red: 0.08, green: 0.12, blue: 0.2))
                                )
                                .foregroundStyle(isSelected ? .black : .white)
                                .overlay(
                                    Capsule().stroke(isSelected ? .white : .yellow.opacity(0.7), lineWidth: 1.5)
                                )
                            Text("\(v.score)")
                                .font(.system(size: 9, weight: .bold).monospacedDigit())
                                .foregroundStyle(.yellow)
                        }
                    }
                }
            }

            // Synced Mac Saved Shots
            ForEach(store.savedShots) { shot in
                Annotation(shot.name, coordinate: shot.originCoordinate) {
                    Image(systemName: "camera.fill")
                        .font(.caption2)
                        .padding(6)
                        .background(Color.purple, in: Circle())
                        .foregroundStyle(.white)
                }
            }

            UserAnnotation()
        }
        .mapStyle(activeMapStyle)
        .mapControls {
            MapCompass()
            MapScaleView()
        }
    }

    // MARK: - Top Controls

    private var topControlsOverlay: some View {
        HStack(spacing: 8) {
            Picker("Style", selection: $mapStyleIndex) {
                Text("Hybrid").tag(0)
                Text("Sat").tag(1)
                Text("Topo").tag(2)
            }
            .pickerStyle(.segmented)
            .frame(width: 176)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 8))

            Spacer()

            Button {
                withAnimation(.easeInOut(duration: 0.2)) {
                    showTrails.toggle()
                }
            } label: {
                Label("Trails", systemImage: "figure.hiking")
                    .font(.caption2.bold())
                    .padding(.horizontal, 10)
                    .padding(.vertical, 8)
                    .background(showTrails ? Color.green.opacity(0.9) : Color.black.opacity(0.45), in: Capsule())
                    .foregroundStyle(showTrails ? .black : .white)
            }

            Button {
                recenterCamera()
            } label: {
                Image(systemName: "scope")
                    .font(.subheadline.weight(.semibold))
                    .padding(9)
                    .background(.ultraThinMaterial, in: Circle())
                    .foregroundStyle(.yellow)
            }
        }
    }

    // MARK: - Time Scrubber HUD

    private var sunScrubberHUD: some View {
        VStack(spacing: 6) {
            HStack {
                Label(SolarMath.formatClockHour(scrubHour), systemImage: "sun.max.fill")
                    .font(.caption.bold().monospacedDigit())
                    .foregroundStyle(.yellow)
                Spacer()
                Text(
                    String(
                        format: "☀ %.0f° (%+.0f°) · ☾ %.0f° (%.0f%%)",
                        activeSun.azimuthDeg,
                        activeSun.elevationDeg,
                        activeMoon.azimuthDeg,
                        activeMoon.illuminationPct
                    )
                )
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.white.opacity(0.9))
            }

            Slider(value: $scrubHour, in: 0.0...23.9, step: 0.1)
                .tint(.yellow)

            HStack(spacing: 10) {
                legendDot(color: .orange, text: "Rise")
                legendDot(color: .yellow, text: "Sun")
                legendDot(color: Color(red: 0.7, green: 0.76, blue: 1.0), text: "Moon")
                legendDot(color: .green, text: "Trail")
                legendDot(color: .cyan, text: "Sight")
                Spacer()
                Button("Now") {
                    scrubHour = store.currentLocalHour()
                }
                .font(.caption2.bold())
                .foregroundStyle(.yellow)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
        .overlay(
            RoundedRectangle(cornerRadius: 14)
                .stroke(Color.white.opacity(0.14), lineWidth: 1)
        )
    }

    private func legendDot(color: Color, text: String) -> some View {
        HStack(spacing: 4) {
            Circle().fill(color).frame(width: 6, height: 6)
            Text(text).font(.caption2).foregroundStyle(.secondary)
        }
    }

    // MARK: - Selected Vantage Drawer Card

    private func selectedVantageCard(_ v: VantagesResponse.Vantage) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("#\(v.rank) \(v.label)")
                        .font(.headline)
                        .foregroundStyle(.white)
                    Text(String(format: "%dmm · %@ · %.1f mi", v.recommended_focal_mm, v.light_angle_label, v.dist_to_subject_mi))
                        .font(.caption)
                        .foregroundStyle(.cyan)
                }
                Spacer()
                Text("\(v.score)/100")
                    .font(.headline.bold().monospacedDigit())
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(Color.yellow.opacity(0.2), in: Capsule())
                    .foregroundStyle(.yellow)
            }

            Text(v.reason)
                .font(.caption)
                .foregroundStyle(.white.opacity(0.85))
                .lineLimit(2)

            HStack(spacing: 8) {
                if let raking = v.raking_light_pct {
                    chip("Rake \(raking)%", tint: .yellow)
                }
                if let fog = v.fog_clearance_ft {
                    chip(fog >= 0 ? "+\(fog) ft above fog" : "\(fog) ft in fog", tint: fog >= 0 ? .cyan : .orange)
                }
                Spacer()
                Button {
                    openInAppleMaps(vantage: v)
                } label: {
                    Label("Navigate", systemImage: "arrow.triangle.turn.up.right.diamond.fill")
                        .font(.caption.weight(.semibold))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(Color.yellow, in: Capsule())
                        .foregroundStyle(.black)
                }
            }
        }
        .padding(12)
        .background(Color(red: 0.06, green: 0.085, blue: 0.14).opacity(0.95), in: RoundedRectangle(cornerRadius: 16))
        .overlay(
            RoundedRectangle(cornerRadius: 16)
                .stroke(Color.cyan.opacity(0.35), lineWidth: 1)
        )
    }

    private func chip(_ text: String, tint: Color) -> some View {
        Text(text)
            .font(.caption2.weight(.semibold))
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(tint.opacity(0.16), in: Capsule())
            .foregroundStyle(tint)
    }

    private func recenterCamera() {
        let center = store.activeStop.coordinate
        let cam = MapCamera(centerCoordinate: center, distance: 12_500, heading: 0, pitch: 45)
        withAnimation(.easeInOut(duration: 0.35)) {
            cameraPosition = .camera(cam)
        }
    }

    private func openInAppleMaps(vantage: VantagesResponse.Vantage) {
        let placemark = MKPlacemark(coordinate: vantage.coordinate)
        let item = MKMapItem(placemark: placemark)
        item.name = "\(vantage.label) (\(store.activeStop.name))"
        item.openInMaps(launchOptions: [
            MKLaunchOptionsDirectionsModeKey: MKLaunchOptionsDirectionsModeDriving
        ])
    }
}
