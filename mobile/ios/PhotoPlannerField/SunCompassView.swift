import CoreLocation
import SwiftUI

/// Live CoreLocation true/magnetic heading provider for the Field Sun & Vantage Compass.
public final class HeadingManager: NSObject, ObservableObject, CLLocationManagerDelegate {
    @Published public var headingDeg: Double = 0.0
    @Published public var userCoordinate: CLLocationCoordinate2D?

    private let manager = CLLocationManager()

    public override init() {
        super.init()
        manager.delegate = self
        manager.desiredAccuracy = kCLLocationAccuracyBest
        manager.requestWhenInUseAuthorization()
        if CLLocationManager.headingAvailable() {
            manager.startUpdatingHeading()
        }
        manager.startUpdatingLocation()
    }

    public func locationManager(_ manager: CLLocationManager, didUpdateHeading newHeading: CLHeading) {
        let deg = newHeading.trueHeading >= 0 ? newHeading.trueHeading : newHeading.magneticHeading
        DispatchQueue.main.async {
            self.headingDeg = deg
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

/// Interactive SwiftUI Sun & Tripod Bearing Compass for field alignment.
public struct SunCompassView: View {
    @StateObject private var heading = HeadingManager()
    public let sunAzimuthDeg: Double
    public let sunElevationDeg: Double
    public let targetName: String

    public init(sunAzimuthDeg: Double, sunElevationDeg: Double, targetName: String) {
        self.sunAzimuthDeg = sunAzimuthDeg
        self.sunElevationDeg = sunElevationDeg
        self.targetName = targetName
    }

    public var body: some View {
        VStack(spacing: 16) {
            Text("LIVE FIELD SUN COMPASS")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
            Text(targetName)
                .font(.title2.bold())
            Text(
                String(
                    format: "Heading %.0f°  ·  Sun %.0f° / %+.1f°",
                    heading.headingDeg, sunAzimuthDeg, sunElevationDeg
                )
            )
            .font(.subheadline.monospacedDigit())
            .foregroundStyle(.yellow)

            ZStack {
                Circle()
                    .fill(Color(red: 0.05, green: 0.08, blue: 0.16))
                    .overlay(Circle().stroke(Color.gray.opacity(0.45), lineWidth: 2))

                // Rotating cardinal ring
                ZStack {
                    Text("N").foregroundStyle(.red).bold().offset(y: -96)
                    Text("E").foregroundStyle(.secondary).offset(x: 96)
                    Text("S").foregroundStyle(.secondary).offset(y: 96)
                    Text("W").foregroundStyle(.secondary).offset(x: -96)
                }
                .rotationEffect(.degrees(-heading.headingDeg))

                // Solar azimuth vector
                VStack(spacing: 0) {
                    Circle()
                        .fill(Color.yellow)
                        .frame(width: 14, height: 14)
                    Rectangle()
                        .fill(Color.orange)
                        .frame(width: 3, height: 84)
                    Spacer().frame(height: 98)
                }
                .rotationEffect(.degrees(sunAzimuthDeg - heading.headingDeg))

                // Fixed lubber triangle (phone aim direction)
                Image(systemName: "arrowtriangle.up.fill")
                    .foregroundStyle(.cyan)
                    .offset(y: -120)

                Circle()
                    .fill(Color.white)
                    .frame(width: 8, height: 8)
            }
            .frame(width: 240, height: 240)
            .padding(.top, 12)

            Spacer()
        }
        .padding()
    }
}
