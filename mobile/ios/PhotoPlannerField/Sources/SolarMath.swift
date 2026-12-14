import CoreLocation
import Foundation

/// Pure-Swift offline NOAA solar ephemeris and geodesic geometry utilities.
/// Runs with zero network access so backcountry AR Sky View, Map sun rays, and
/// Departure Countdowns remain exact even in Airplane Mode.
public enum SolarMath {
    public struct SolarPosition: Sendable, Hashable {
        public let azimuthDeg: Double
        public let elevationDeg: Double
        public let localHour: Double
    }

    public struct SolarEvents: Sendable {
        public let sunriseHour: Double?
        public let sunsetHour: Double?
        public let sunriseAzimuthDeg: Double
        public let sunsetAzimuthDeg: Double
        public let trueFirstLightHour: Double?
        public let trueCutoffHour: Double?
    }

    /// Computes apparent solar azimuth (0° = N, 90° = E, 180° = S, 270° = W)
    /// and atmospheric-refracted elevation (degrees) for a given UTC `Date`.
    public static func solarPosition(lat: Double, lon: Double, date: Date, utcOffsetSeconds: Int? = nil) -> SolarPosition {
        let jd = date.timeIntervalSince1970 / 86400.0 + 2440587.5
        let t = (jd - 2451545.0) / 36525.0

        var l0 = (280.46646 + t * (36000.76983 + t * 0.0003032)).truncatingRemainder(dividingBy: 360.0)
        if l0 < 0 { l0 += 360.0 }

        let m = 357.52911 + t * (35999.05029 - 0.0001537 * t)
        let mRad = m * .pi / 180.0
        let e = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)

        let c = sin(mRad) * (1.914602 - t * (0.004817 + 0.000014 * t))
            + sin(2.0 * mRad) * (0.019993 - 0.000101 * t)
            + sin(3.0 * mRad) * 0.000289

        let trueLong = l0 + c
        let omega = 125.04 - 1934.136 * t
        let lambda = trueLong - 0.00569 - 0.00478 * sin(omega * .pi / 180.0)

        let meanObliq = 23.0 + (26.0 + ((21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60.0)) / 60.0
        let obliqCorr = meanObliq + 0.00256 * cos(omega * .pi / 180.0)

        let obliqRad = obliqCorr * .pi / 180.0
        let lambdaRad = lambda * .pi / 180.0

        let sinDec = sin(obliqRad) * sin(lambdaRad)
        let declRad = asin(max(-1.0, min(1.0, sinDec)))

        let y = pow(tan(obliqRad / 2.0), 2.0)
        let l0Rad = l0 * .pi / 180.0
        let eqTimeMin = 4.0 * (180.0 / .pi) * (
            y * sin(2.0 * l0Rad)
            - 2.0 * e * sin(mRad)
            + 4.0 * e * y * sin(mRad) * cos(2.0 * l0Rad)
            - 0.5 * y * y * sin(4.0 * l0Rad)
            - 1.25 * e * e * sin(2.0 * mRad)
        )

        var cal = Calendar(identifier: .gregorian)
        cal.timeZone = TimeZone(secondsFromGMT: 0)!
        let comps = cal.dateComponents([.hour, .minute, .second], from: date)
        let utcMinutes = Double(comps.hour ?? 0) * 60.0 + Double(comps.minute ?? 0) + Double(comps.second ?? 0) / 60.0

        var trueSolarTime = (utcMinutes + eqTimeMin + 4.0 * lon).truncatingRemainder(dividingBy: 1440.0)
        if trueSolarTime < 0 { trueSolarTime += 1440.0 }

        let hourAngleDeg = (trueSolarTime / 4.0) - 180.0
        let haRad = hourAngleDeg * .pi / 180.0
        let latRad = lat * .pi / 180.0

        let cosZenith = max(-1.0, min(1.0, sin(latRad) * sin(declRad) + cos(latRad) * cos(declRad) * cos(haRad)))
        let zenithRad = acos(cosZenith)
        let zenithDeg = zenithRad * 180.0 / .pi
        let trueElev = 90.0 - zenithDeg

        // Atmospheric refraction correction (NOAA formula)
        let refractionDeg: Double
        if trueElev > 85.0 {
            refractionDeg = 0.0
        } else if trueElev > 5.0 {
            let te = tan(trueElev * .pi / 180.0)
            refractionDeg = (58.1 / te - 0.07 / pow(te, 3.0) + 0.000086 / pow(te, 5.0)) / 3600.0
        } else if trueElev > -0.575 {
            refractionDeg = (1735.0 + trueElev * (-518.2 + trueElev * (103.4 + trueElev * (-12.79 + trueElev * 0.711)))) / 3600.0
        } else {
            let te = tan(trueElev * .pi / 180.0)
            refractionDeg = (-20.774 / te) / 3600.0
        }
        let apparentElev = trueElev + refractionDeg

        var azDeg: Double
        let denom = cos(latRad) * sin(zenithRad)
        if abs(denom) < 1e-9 {
            azDeg = lat >= 0 ? 180.0 : 0.0
        } else {
            let cosAz = max(-1.0, min(1.0, (sin(latRad) * cos(zenithRad) - sin(declRad)) / denom))
            let baseAz = acos(cosAz) * 180.0 / .pi
            if hourAngleDeg > 0 {
                azDeg = (baseAz + 180.0).truncatingRemainder(dividingBy: 360.0)
            } else {
                azDeg = (540.0 - baseAz).truncatingRemainder(dividingBy: 360.0)
            }
        }

        let offset = utcOffsetSeconds ?? Int((lon / 15.0).rounded()) * 3600
        let localSec = (date.timeIntervalSince1970 + Double(offset)).truncatingRemainder(dividingBy: 86400.0)
        let localHour = (localSec < 0 ? localSec + 86400.0 : localSec) / 3600.0

        return SolarPosition(azimuthDeg: azDeg, elevationDeg: apparentElev, localHour: localHour)
    }

    /// Generates a full-day solar arc in local time for the specified ISO date (`yyyy-MM-dd`).
    public static func dailySunTrack(
        lat: Double,
        lon: Double,
        dateStr: String,
        utcOffsetSeconds: Int?,
        stepMinutes: Int = 15
    ) -> [SolarPosition] {
        let offset = utcOffsetSeconds ?? Int((lon / 15.0).rounded()) * 3600
        guard let midnightUTC = localMidnightUTC(dateStr: dateStr, utcOffsetSeconds: offset) else {
            return []
        }
        let step = max(5, stepMinutes)
        var out: [SolarPosition] = []
        var m = 0
        while m <= 24 * 60 {
            let d = midnightUTC.addingTimeInterval(Double(m) * 60.0)
            let p = solarPosition(lat: lat, lon: lon, date: d, utcOffsetSeconds: offset)
            out.append(SolarPosition(azimuthDeg: p.azimuthDeg, elevationDeg: p.elevationDeg, localHour: Double(m) / 60.0))
            m += step
        }
        return out
    }

    /// Evaluates solar position at a specific local fractional hour (`0.0 ..< 24.0`) on `dateStr`.
    public static func solarPositionAtLocalHour(
        lat: Double,
        lon: Double,
        dateStr: String,
        localHour: Double,
        utcOffsetSeconds: Int?
    ) -> SolarPosition {
        let offset = utcOffsetSeconds ?? Int((lon / 15.0).rounded()) * 3600
        let base = localMidnightUTC(dateStr: dateStr, utcOffsetSeconds: offset) ?? Date()
        let dt = base.addingTimeInterval(localHour * 3600.0)
        let p = solarPosition(lat: lat, lon: lon, date: dt, utcOffsetSeconds: offset)
        return SolarPosition(azimuthDeg: p.azimuthDeg, elevationDeg: p.elevationDeg, localHour: localHour)
    }

    /// Computes official flat-horizon sunrise/sunset AND 3D terrain ridge-crossing times
    /// using the 360-bin `horizonRingDeg` when available.
    public static func solarEvents(
        lat: Double,
        lon: Double,
        dateStr: String,
        utcOffsetSeconds: Int?,
        horizonRingDeg: [Double] = []
    ) -> SolarEvents {
        let track = dailySunTrack(lat: lat, lon: lon, dateStr: dateStr, utcOffsetSeconds: utcOffsetSeconds, stepMinutes: 5)
        var srHour: Double?
        var ssHour: Double?
        var srAz: Double = 90.0
        var ssAz: Double = 270.0
        var firstLight: Double?
        var cutoff: Double?

        for i in 1..<track.count {
            let prev = track[i - 1]
            let curr = track[i]

            if srHour == nil && prev.elevationDeg < -0.5 && curr.elevationDeg >= -0.5 {
                let frac = (-0.5 - prev.elevationDeg) / max(1e-5, curr.elevationDeg - prev.elevationDeg)
                srHour = prev.localHour + frac * (curr.localHour - prev.localHour)
                srAz = curr.azimuthDeg
            }
            if prev.elevationDeg >= -0.5 && curr.elevationDeg < -0.5 {
                let frac = (prev.elevationDeg + 0.5) / max(1e-5, prev.elevationDeg - curr.elevationDeg)
                ssHour = prev.localHour + frac * (curr.localHour - prev.localHour)
                ssAz = prev.azimuthDeg
            }

            let hPrev = sampleHorizon(ring: horizonRingDeg, azimuthDeg: prev.azimuthDeg)
            let hCurr = sampleHorizon(ring: horizonRingDeg, azimuthDeg: curr.azimuthDeg)
            if firstLight == nil && prev.elevationDeg < hPrev && curr.elevationDeg >= hCurr {
                firstLight = curr.localHour
            }
            if prev.elevationDeg >= hPrev && curr.elevationDeg < hCurr {
                cutoff = prev.localHour
            }
        }

        return SolarEvents(
            sunriseHour: srHour,
            sunsetHour: ssHour,
            sunriseAzimuthDeg: srAz,
            sunsetAzimuthDeg: ssAz,
            trueFirstLightHour: firstLight ?? srHour,
            trueCutoffHour: cutoff ?? ssHour
        )
    }

    /// Linearly interpolates a 360-degree terrain horizon elevation ring (`deg` at 1° azimuth bins).
    public static func sampleHorizon(ring: [Double], azimuthDeg: Double) -> Double {
        guard ring.count >= 360 else { return 0.0 }
        var az = azimuthDeg.truncatingRemainder(dividingBy: 360.0)
        if az < 0 { az += 360.0 }
        let i0 = Int(floor(az)) % 360
        let i1 = (i0 + 1) % 360
        let f = az - floor(az)
        return ring[i0] * (1.0 - f) + ring[i1] * f
    }

    /// Great-circle initial bearing (0° = North, clockwise) from `a` to `b`.
    public static func bearingDegrees(from a: CLLocationCoordinate2D, to b: CLLocationCoordinate2D) -> Double {
        let phi1 = a.latitude * .pi / 180.0
        let phi2 = b.latitude * .pi / 180.0
        let dLon = (b.longitude - a.longitude) * .pi / 180.0
        let y = sin(dLon) * cos(phi2)
        let x = cos(phi1) * sin(phi2) - sin(phi1) * cos(phi2) * cos(dLon)
        var deg = atan2(y, x) * 180.0 / .pi
        if deg < 0 { deg += 360.0 }
        return deg
    }

    /// Haversine distance in statute miles.
    public static func distanceMiles(from a: CLLocationCoordinate2D, to b: CLLocationCoordinate2D) -> Double {
        let r = 3958.7613
        let dLat = (b.latitude - a.latitude) * .pi / 180.0
        let dLon = (b.longitude - a.longitude) * .pi / 180.0
        let phi1 = a.latitude * .pi / 180.0
        let phi2 = b.latitude * .pi / 180.0
        let h = sin(dLat / 2.0) * sin(dLat / 2.0) + cos(phi1) * cos(phi2) * sin(dLon / 2.0) * sin(dLon / 2.0)
        return 2.0 * r * asin(min(1.0, sqrt(h)))
    }

    /// Projects a coordinate along `bearingDeg` for `distanceKm` (used to draw MapKit sun-azimuth rays).
    public static func destinationPoint(
        from origin: CLLocationCoordinate2D,
        bearingDeg: Double,
        distanceKm: Double
    ) -> CLLocationCoordinate2D {
        let r = 6371.0
        let delta = distanceKm / r
        let theta = bearingDeg * .pi / 180.0
        let phi1 = origin.latitude * .pi / 180.0
        let lam1 = origin.longitude * .pi / 180.0

        let sinPhi2 = sin(phi1) * cos(delta) + cos(phi1) * sin(delta) * cos(theta)
        let phi2 = asin(max(-1.0, min(1.0, sinPhi2)))
        let y = sin(theta) * sin(delta) * cos(phi1)
        let x = cos(delta) - sin(phi1) * sin(phi2)
        let lam2 = lam1 + atan2(y, x)
        let lonDeg = ((lam2 * 180.0 / .pi) + 540.0).truncatingRemainder(dividingBy: 360.0) - 180.0
        return CLLocationCoordinate2D(latitude: phi2 * 180.0 / .pi, longitude: lonDeg)
    }

    /// Formats fractional local hour (`6.75` -> `"6:45 AM"`).
    public static func formatClockHour(_ hour: Double) -> String {
        var hNorm = hour.truncatingRemainder(dividingBy: 24.0)
        if hNorm < 0 { hNorm += 24.0 }
        let totalMin = Int((hNorm * 60.0).rounded()) % 1440
        let h24 = totalMin / 60
        let m = totalMin % 60
        let suffix = h24 >= 12 ? "PM" : "AM"
        let h12 = h24 % 12 == 0 ? 12 : h24 % 12
        return String(format: "%d:%02d %@", h12, m, suffix)
    }

    public static func cardinalLabel(for azimuthDeg: Double) -> String {
        let dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
        var az = azimuthDeg.truncatingRemainder(dividingBy: 360.0)
        if az < 0 { az += 360.0 }
        let idx = Int((az / 22.5).rounded()) % 16
        return dirs[idx]
    }

    private static func localMidnightUTC(dateStr: String, utcOffsetSeconds: Int) -> Date? {
        let parts = dateStr.split(separator: "-")
        guard parts.count == 3,
              let year = Int(parts[0]),
              let month = Int(parts[1]),
              let day = Int(parts[2])
        else { return nil }
        var cal = Calendar(identifier: .gregorian)
        cal.timeZone = TimeZone(secondsFromGMT: utcOffsetSeconds) ?? TimeZone(secondsFromGMT: 0)!
        var dc = DateComponents()
        dc.year = year
        dc.month = month
        dc.day = day
        dc.hour = 0
        dc.minute = 0
        dc.second = 0
        return cal.date(from: dc)
    }
}
