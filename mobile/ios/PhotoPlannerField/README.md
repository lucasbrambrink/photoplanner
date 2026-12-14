# PhotoPlanner Field Companion (iOS SwiftUI + Offline PWA)

Two zero-friction ways to take your Mac Desktop `TripStop`s, `SavedShot`s, 7-day light matrix, 3D vantages, and live sun compass into the field (even with zero cell signal):

## Option A: Instant Offline-First iPhone PWA (Zero Xcode Required)
1. Start the Rust Edge API on your Mac:
   ```bash
   cargo run --release --manifest-path raycaster/Cargo.toml --bin photoplanner-server -- --port 8787
   ```
2. On your iPhone (same Wi-Fi or Tailscale), open Safari to:
   `http://<your-mac-name>.local:8787/field`
3. Tap **Share → Add to Home Screen** (`PhotoPlanner Field`).
4. Tap **Sync** once before heading off-grid — the Service Worker caches your latest forecasts, 7-day matrix, and 3D vantages for offline backcountry use!

## Option B: Native iOS SwiftUI App (Xcode 15+ / iOS 17+)
1. In Xcode on your Mac: **File → New → Project → iOS App** (`PhotoPlannerField`, SwiftUI).
2. Drag `PhotoPlannerFieldApp.swift`, `PhotoPlannerAPI.swift`, and `SunCompassView.swift` from `mobile/ios/PhotoPlannerField/` into the project.
3. Add `NSLocationWhenInUseUsageDescription` in Info.plist (for live true-North Sun Compass).
4. Set the Mac Sync Server URL in the **Brief** tab (`http://<your-mac-name>.local:8787` or your deployed `pp-api` URL) and run on your iPhone!
