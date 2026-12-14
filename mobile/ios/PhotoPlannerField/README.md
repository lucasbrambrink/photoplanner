# PhotoPlanner Field — Native iOS App (iOS 17+ / SwiftUI)

A rich native iPhone field companion paired with PhotoPlanner Mac Desktop & `photoplanner-server` (`pp-api`), designed to work both synced over Wi-Fi / Tailscale and **100% offline in zero-signal backcountry**.

## What's Included

- **Field Brief (`BriefTabView.swift`)**:
  - Hero Light Verdict ring (`0–100`), 7-Archetype probability bars, `p10–p50–p90` ensemble range bar, bimodal regime split callouts, and 3-factor `Why This Score` + per-model NWP votes + 3D Wind × Terrain orographic physics.
  - **Live Departure Countdown**: Tracks next 3D terrain first-light / raking-peak / ridge-cutoff moment minus your configurable trailhead buffer, with 1-tap local iOS reminder (`UNUserNotificationCenter`) and `.ics` Calendar export.
  - **Interactive 3D Light Script (`Swift Charts`)**: Plots raking sidelight %, horizon-gate transmittance %, and chronological light beats (`First Direct Light`, `Raking Peak`, `Ridge Cutoff`, `Alpenglow`).
  - **Field Report Verification**: Log real-world `Epic / Partial / Bust` + crowd reports directly from the trailhead.
- **3D Interactive Vantage Map (`FieldMapTabView.swift`)**:
  - Native iOS 17 `MapKit` with Hybrid / Imagery / Standard 3D elevation styles.
  - Subject pin, ranked `#1–#8` 3D vantage pins, synced Mac `SavedShot` pins, sunrise/sunset/scrubbed sun-azimuth rays, and vantage-to-subject camera sightline.
  - Real-time offline `SolarMath` time scrubber + 1-tap Apple Maps turn-by-turn navigation.
- **7-Day Multi-Spot Trip Matrix (`TripMatrixTabView.swift`)**:
  - Filter across all 7 photographic light archetypes, browse proactive high-priority shoot alerts, export `.ics` calendar invites, and add/remove trip stops via `/v1/geocode` with bidirectional Mac Desktop sync.
- **Live AR Sky & 3D Ridge-Cutoff Viewfinder (`ARSkyCompassView.swift`)**:
  - Live `AVFoundation` rear camera + 60 Hz `CMMotionManager` (`xTrueNorthZVertical`) overlaying the **360° 3D DEM terrain ridge silhouette** (`horizon_ring_deg`), full daily sun path arc with hourly labels, and target peak beacon.
  - Graceful Simulator / no-camera twilight-sky mode with touch-drag sky panning.
  - **2D Tripod Compass Mode** with a 360° polar terrain-horizon sky-clearance radar.

## 1-Command Xcode Setup (macOS)

1. From the repository root on your Mac:
   ```bash
   ./scripts/open-ios-xcode.sh
   ```
   *(Installs `xcodegen` via Homebrew if needed, generates `mobile/ios/PhotoPlannerField/PhotoPlannerField.xcodeproj`, and opens it in Xcode.)*
2. In Xcode, pick your **Team** under **Signing & Capabilities** (for physical iPhone runs) or pick any **iPhone 15 / 16 Simulator** and press **⌘R**.
3. *(Optional — Live Mac Sync)* Start the Rust Edge API on your Mac:
   ```bash
   cargo run --release --manifest-path raycaster/Cargo.toml --bin photoplanner-server -- --bind 0.0.0.0:8787
   ```
   Then tap the **Settings slider** icon in the **Brief** tab and enter `http://<your-mac-name>.local:8787` (or your Tailscale IP).
   Without a running server, the app automatically boots into a rich offline Preview Mode with real NOAA `SolarMath` ephemeris so you can explore every screen immediately.

## Option B: Zero-Xcode Offline iPhone PWA

`photoplanner-server` also serves an installable offline PWA at `http://<your-mac-name>.local:8787/field` (**Safari → Share → Add to Home Screen**).
