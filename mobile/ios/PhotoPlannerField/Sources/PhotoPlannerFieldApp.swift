import SwiftUI

@main
struct PhotoPlannerFieldApp: App {
    @StateObject private var store = FieldStore()

    var body: some Scene {
        WindowGroup {
            FieldRootView()
                .environmentObject(store)
                .preferredColorScheme(.dark)
                .onOpenURL { url in
                    store.handleDeepLink(url)
                }
        }
    }
}

struct FieldRootView: View {
    @EnvironmentObject private var store: FieldStore

    var body: some View {
        ZStack(alignment: .top) {
            TabView(selection: $store.selectedTab) {
                BriefTabView()
                    .tabItem { Label("Brief", systemImage: "sun.horizon.fill") }
                    .tag(0)

                FieldMapTabView()
                    .tabItem { Label("Map", systemImage: "map.fill") }
                    .tag(1)

                TripMatrixTabView()
                    .tabItem { Label("Trip 7d", systemImage: "calendar") }
                    .tag(2)

                ARSkyCompassView()
                    .tabItem { Label("AR Sky", systemImage: "camera.metering.center.weighted") }
                    .tag(3)
            }
            .tint(.yellow)
            .task {
                await store.syncAndRefreshAll()
            }

            if let toast = store.toastMessage {
                Text(toast)
                    .font(.caption.weight(.semibold))
                    .padding(.horizontal, 14)
                    .padding(.vertical, 9)
                    .background(.ultraThinMaterial, in: Capsule())
                    .overlay(Capsule().stroke(Color.yellow.opacity(0.45), lineWidth: 1))
                    .foregroundStyle(.white)
                    .padding(.top, 56)
                    .transition(.move(edge: .top).combined(with: .opacity))
            }
        }
    }
}
