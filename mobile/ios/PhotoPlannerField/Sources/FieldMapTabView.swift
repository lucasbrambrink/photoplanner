import MapKit
import SwiftUI

public struct FieldMapTabView: View {
    @EnvironmentObject private var store: FieldStore
    @State private var cameraPosition: MapCameraPosition = .automatic
    @State private var mapStyleIndex: Int = 0 // 0: Hybrid, 1: Imagery, 2: Standard
    @State private var scrubHour: Double = 16.5
    @State private var hasInitializedHour = false
    @State private var showTrails: Bool = true
    @State private var selectedTrail: TrailRouteRecord? = nil
    @State private var selectedTrailheadPoi: TrailheadPoi? = nil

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
                    if let trail = selectedTrail {
                        selectedTrailheadApproachCard(
                            title: trail.trailhead_name,
                            subtitle: trail.name,
                            verified: trail.trailhead_verified ?? false,
                            miles: trail.distance_miles,
                            gainFt: trail.elevation_gain_feet,
                            hikeMinutes: trail.hikeMinutes,
                            parkingCoord: trail.parkingCoordinate
                        )
                    } else if let poi = selectedTrailheadPoi {
                        selectedTrailheadApproachCard(
                            title: poi.name,
                            subtitle: poi.nearest_trail_name ?? "\(poi.source) Trailhead Parking",
                            verified: poi.parking_available,
                            miles: poi.nearest_trail_miles,
                            gainFt: poi.nearest_trail_gain_ft,
                            hikeMinutes: poi.estimated_hike_minutes ?? 45,
                            parkingCoord: poi.coordinate
                        )
                    } else if let vantage = store.selectedVantage {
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
                selectedTrail = nil
                selectedTrailheadPoi = nil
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
            // Real Hiking Trails from `/v1/trails` (oriented from verified trailhead parking)
            if showTrails {
                ForEach(Array(store.trails.prefix(8))) { trail in
                    let isSel = selectedTrail?.id == trail.id
                    let coords = trail.coordinates
                    if coords.count >= 2 {
                        MapPolyline(coordinates: coords)
                            .stroke(isSel ? Color.mint : Color.green.opacity(0.82), lineWidth: isSel ? 4.0 : 2.8)
                    }
                    Annotation(trail.trailhead_name, coordinate: trail.parkingCoordinate) {
                        Button {
                            withAnimation(.spring(response: 0.25)) {
                                selectedTrail = trail
                                selectedTrailheadPoi = nil
                            }
                        } label: {
                            HStack(spacing: 3) {
                                Image(systemName: (trail.trailhead_verified ?? false) ? "parkingsign.circle.fill" : "figure.hiking")
                                    .font(.system(size: 10, weight: .bold))
                                Text(String(format: "%.1f mi", trail.distance_miles))
                                    .font(.system(size: 9, weight: .bold))
                            }
                            .padding(.horizontal, 7)
                            .padding(.vertical, 4)
                            .background(isSel ? Color.white : Color.green.opacity(0.92), in: Capsule())
                            .foregroundStyle(.black)
                            .overlay(Capsule().stroke(isSel ? Color.green : Color.clear, lineWidth: 1.5))
                        }
                    }
                }

                // Dedicated verified Trailhead Parking POIs from `/v1/trailheads`
                ForEach(Array(store.trailheads.prefix(10))) { poi in
                    let isSel = selectedTrailheadPoi?.id == poi.id
                    Annotation(poi.name, coordinate: poi.coordinate) {
                        Button {
                            withAnimation(.spring(response: 0.25)) {
                                selectedTrailheadPoi = poi
                                selectedTrail = nil
                            }
                        } label: {
                            Image(systemName: poi.kind == "parking" ? "parkingsign.circle.fill" : "figure.hiking.circle.fill")
                                .font(.title3)
                                .foregroundStyle(isSel ? .yellow : .green)
                                .background(Color.black.opacity(0.7), in: Circle())
                        }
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

    // MARK: - Trailhead Approach Drawer Card

    private func selectedTrailheadApproachCard(
        title: String,
        subtitle: String,
        verified: Bool,
        miles: Double?,
        gainFt: Double?,
        hikeMinutes: Int,
        parkingCoord: CLLocationCoordinate2D
    ) -> some View {
        let events = store.currentSolarEvents
        let firstLight = store.vantagesResponse?.light_script?.first_light_h ?? events.trueFirstLightHour ?? 6.8
        let departBeforeDawn = (firstLight - Double(hikeMinutes + 20) / 60.0) < ((events.sunriseHour ?? 6.5) - 0.35)
        let hrs = hikeMinutes / 60
        let remMin = hikeMinutes % 60
        let hikeLabel = hrs > 0 ? "~\(hrs)h \(remMin)m hike" : "~\(remMin)m hike"

        return VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text(title)
                            .font(.headline)
                            .foregroundStyle(.white)
                            .lineLimit(1)
                        Text(verified ? "✓ Parking" : "Start")
                            .font(.system(size: 9, weight: .bold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background((verified ? Color.green : Color.orange).opacity(0.22), in: Capsule())
                            .foregroundStyle(verified ? .green : .orange)
                    }
                    Text(subtitle)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                Spacer()
                Button {
                    withAnimation(.easeInOut(duration: 0.2)) {
                        selectedTrail = nil
                        selectedTrailheadPoi = nil
                    }
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .foregroundStyle(.secondary)
                }
            }

            HStack(spacing: 8) {
                chip(hikeLabel, tint: .yellow)
                if let m = miles {
                    chip(String(format: "%.1f mi", m), tint: .green)
                }
                if let g = gainFt, g > 0 {
                    chip(String(format: "+%.0f ft", g), tint: .cyan)
                }
                if departBeforeDawn {
                    chip("🔦 Headlamp", tint: .orange)
                }
            }

            HStack(spacing: 8) {
                Button {
                    store.applyTrailheadApproach(name: title, hikeMinutes: hikeMinutes)
                } label: {
                    Label("Use Hike Time", systemImage: "clock.badge.checkmark")
                        .font(.caption.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 7)
                        .background(Color.white.opacity(0.1), in: Capsule())
                        .foregroundStyle(.cyan)
                }

                Button {
                    openCoordinateInAppleMaps(coord: parkingCoord, name: title)
                } label: {
                    Label("Drive to Parking", systemImage: "car.fill")
                        .font(.caption.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 7)
                        .background(Color.green, in: Capsule())
                        .foregroundStyle(.black)
                }
            }
        }
        .padding(12)
        .background(Color(red: 0.055, green: 0.095, blue: 0.12).opacity(0.96), in: RoundedRectangle(cornerRadius: 16))
        .overlay(
            RoundedRectangle(cornerRadius: 16)
                .stroke(Color.green.opacity(0.42), lineWidth: 1)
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
        openCoordinateInAppleMaps(coord: vantage.coordinate, name: "\(vantage.label) (\(store.activeStop.name))")
    }

    private func openCoordinateInAppleMaps(coord: CLLocationCoordinate2D, name: String) {
        let placemark = MKPlacemark(coordinate: coord)
        let item = MKMapItem(placemark: placemark)
        item.name = name
        item.openInMaps(launchOptions: [
            MKLaunchOptionsDirectionsModeKey: MKLaunchOptionsDirectionsModeDriving
        ])
    }
}
