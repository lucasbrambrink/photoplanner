import SwiftUI
import WidgetKit

struct FieldWidgetEntry: TimelineEntry {
    let date: Date
    let snapshot: FieldWidgetSnapshot
}

struct FieldWidgetProvider: TimelineProvider {
    func placeholder(in context: Context) -> FieldWidgetEntry {
        FieldWidgetEntry(date: Date(), snapshot: .placeholder)
    }

    func getSnapshot(in context: Context, completion: @escaping (FieldWidgetEntry) -> Void) {
        completion(FieldWidgetEntry(date: Date(), snapshot: FieldWidgetSnapshot.load()))
    }

    func getTimeline(in context: Context, completion: @escaping (Timeline<FieldWidgetEntry>) -> Void) {
        let now = Date()
        let entry = FieldWidgetEntry(date: now, snapshot: FieldWidgetSnapshot.load())
        let nextRefresh = Calendar.current.date(byAdding: .minute, value: 30, to: now) ?? now.addingTimeInterval(1800)
        completion(Timeline(entries: [entry], policy: .after(nextRefresh)))
    }
}

struct FieldWidgetEntryView: View {
    @Environment(\.widgetFamily) private var family
    let entry: FieldWidgetEntry

    private var snap: FieldWidgetSnapshot { entry.snapshot }

    var body: some View {
        switch family {
        case .accessoryCircular:
            lockScreenCircular
        case .accessoryRectangular:
            lockScreenRectangular
        case .systemSmall:
            homeSmall
        default:
            homeMedium
        }
    }

    private var lockScreenCircular: some View {
        Gauge(value: Double(snap.score), in: 0...100) {
            Image(systemName: snap.archetypeSymbol)
        } currentValueLabel: {
            Text("\(snap.score)")
                .font(.system(.body, design: .rounded).bold())
        }
        .gaugeStyle(.accessoryCircular)
        .containerBackground(.fill.tertiary, for: .widget)
    }

    private var lockScreenRectangular: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 4) {
                Image(systemName: snap.archetypeSymbol)
                Text("\(snap.spotName) · \(snap.score)/100")
                    .font(.caption.bold())
                    .lineLimit(1)
            }
            Text(snap.archetypeLabel)
                .font(.caption2.weight(.semibold))
            Text("\(snap.nextPeakTitle) \(snap.nextPeakClock)")
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
        .containerBackground(.fill.tertiary, for: .widget)
    }

    private var homeSmall: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Image(systemName: snap.archetypeSymbol)
                    .foregroundStyle(.yellow)
                Spacer()
                Text("\(snap.score)")
                    .font(.title2.bold().monospacedDigit())
                    .foregroundStyle(.yellow)
            }
            Text(snap.spotName)
                .font(.headline)
                .foregroundStyle(.white)
                .lineLimit(1)
            Text(snap.archetypeLabel)
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.orange)
                .lineLimit(1)
            Spacer(minLength: 0)
            HStack(spacing: 4) {
                Image(systemName: "clock.fill")
                    .font(.caption2)
                    .foregroundStyle(.cyan)
                Text("\(snap.nextPeakClock)")
                    .font(.caption2.bold().monospacedDigit())
                    .foregroundStyle(.white)
            }
        }
        .padding(4)
        .containerBackground(Color(red: 0.05, green: 0.075, blue: 0.13), for: .widget)
    }

    private var homeMedium: some View {
        HStack(spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 5) {
                    Image(systemName: snap.archetypeSymbol)
                        .foregroundStyle(.yellow)
                    Text(snap.archetypeLabel.uppercased())
                        .font(.caption2.bold())
                        .foregroundStyle(.yellow)
                }
                Text(snap.spotName)
                    .font(.title3.bold())
                    .foregroundStyle(.white)
                    .lineLimit(1)
                Text(snap.headline)
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.85))
                    .lineLimit(2)
                Spacer(minLength: 0)
                Text("\(snap.nextPeakTitle): \(snap.nextPeakClock) · Gate \(snap.horizonGatePct)%")
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(.cyan)
            }

            Spacer(minLength: 0)

            ZStack {
                Circle()
                    .stroke(Color.white.opacity(0.14), lineWidth: 6)
                Circle()
                    .trim(from: 0, to: CGFloat(max(0, min(100, snap.score))) / 100.0)
                    .stroke(Color.yellow, style: StrokeStyle(lineWidth: 6, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                VStack(spacing: 0) {
                    Text("\(snap.score)")
                        .font(.title3.bold().monospacedDigit())
                        .foregroundStyle(.white)
                    Text("/100")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            }
            .frame(width: 64, height: 64)
        }
        .padding(4)
        .containerBackground(Color(red: 0.05, green: 0.075, blue: 0.13), for: .widget)
    }
}

@main
struct PhotoPlannerFieldWidget: Widget {
    let kind: String = "PhotoPlannerFieldWidget"

    var body: some WidgetConfiguration {
        StaticConfiguration(kind: kind, provider: FieldWidgetProvider()) { entry in
            FieldWidgetEntryView(entry: entry)
        }
        .configurationDisplayName("PhotoPlanner Light Brief")
        .description("Live light quality score, dominant archetype, and next golden-hour peak.")
        .supportedFamilies([.accessoryCircular, .accessoryRectangular, .systemSmall, .systemMedium])
    }
}
