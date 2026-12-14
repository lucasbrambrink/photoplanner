import Foundation

/// Compact Codable snapshot shared between `PhotoPlannerField` and `PhotoPlannerWidgets`
/// via App Group `UserDefaults` (with graceful fallback to `.standard` if App Groups aren't configured yet).
public struct FieldWidgetSnapshot: Codable, Sendable {
    public let spotName: String
    public let region: String
    public let score: Int
    public let archetypeCode: String
    public let archetypeLabel: String
    public let archetypeSymbol: String
    public let headline: String
    public let conditionsPill: String
    public let horizonGatePct: Int
    public let nextPeakTitle: String
    public let nextPeakClock: String
    public let updatedAt: Date

    public static let appGroupID = "group.app.photoplanner.field"
    private static let storageKey = "pp_widget_snapshot_v1"

    public static var placeholder: FieldWidgetSnapshot {
        FieldWidgetSnapshot(
            spotName: "Half Dome",
            region: "Yosemite, CA",
            score: 86,
            archetypeCode: "filtered_gold",
            archetypeLabel: "Filtered Gold",
            archetypeSymbol: "sun.horizon.fill",
            headline: "Sculpted Alpenglow Window",
            conditionsPill: "☁ 42% · 41°F · 9 mph W",
            horizonGatePct: 86,
            nextPeakTitle: "Raking Peak",
            nextPeakClock: "4:27 PM",
            updatedAt: Date()
        )
    }

    public func save() {
        guard let data = try? JSONEncoder().encode(self) else { return }
        if let shared = UserDefaults(suiteName: Self.appGroupID) {
            shared.set(data, forKey: Self.storageKey)
        }
        UserDefaults.standard.set(data, forKey: Self.storageKey)
    }

    public static func load() -> FieldWidgetSnapshot {
        if let shared = UserDefaults(suiteName: Self.appGroupID),
           let data = shared.data(forKey: Self.storageKey),
           let decoded = try? JSONDecoder().decode(FieldWidgetSnapshot.self, from: data)
        {
            return decoded
        }
        if let data = UserDefaults.standard.data(forKey: Self.storageKey),
           let decoded = try? JSONDecoder().decode(FieldWidgetSnapshot.self, from: data)
        {
            return decoded
        }
        return .placeholder
    }
}
