# PhotoPlanner Field — Native iOS App (v0.5 · iOS 17+ / SwiftUI + WidgetKit)

A flagship native iPhone field companion paired with PhotoPlanner Mac Desktop & `photoplanner-server` (`pp-api`), designed to work both synced over Wi-Fi / Tailscale and **100% offline in zero-signal backcountry**.

## What's Included

- **Field Brief (`BriefTabView.swift`)**:
  - Hero Light Verdict ring (`0–100`), 7-Archetype probability bars, `p10–p50–p90` ensemble range bar, bimodal regime split callouts, and 3-factor `Why This Score` + per-model NWP votes + 3D Wind × Terrain orographic physics.
  - **Live Departure Countdown**: Tracks next 3D terrain first-light / raking-peak / ridge-cutoff moment minus your configurable trailhead buffer, with 1-tap local iOS reminder (`UNUserNotificationCenter`) and `.ics` Calendar export.
  - **Interactive 3D Light Script (`Swift Charts`)**: Plots raking sidelight %, horizon-gate transmittance %, and chronological light beats (`First Direct Light`, `Raking Peak`, `Ridge Cutoff`, `Alpenglow`).
  - **Live Nearby Sky Webcams (`/v1/webcams`)**: Ground-truth coastal fog and storm decks with full-screen tap-to-inspect lightbox.
  - **Tonight's Moon & Astro Strip (`/v1/astro`)** + **Field Report Verification** (`Epic / Partial / Bust`) + live `/v1/health` latency ping in Settings.
- **3D Interactive Vantage & Trail Map (`FieldMapTabView.swift`)**:
  - Native iOS 17 `MapKit` with Hybrid / Imagery / Standard 3D elevation styles.
  - Subject pin, ranked `#1–#8` 3D vantage pins, synced Mac `SavedShot` pins, **toggleable real Hiking Trails (`/v1/trails`)** with trailhead badges, sunrise/sunset/sun/**moon** azimuth rays, and vantage-to-subject camera sightline.
  - 24-hour offline `SolarMath` Sun & Moon time scrubber + 1-tap Apple Maps turn-by-turn navigation.
- **7-Day Trip Matrix & Regional Light Hunt (`TripMatrixTabView.swift`)**:
  - **My Trip (7d)**: Filter across all 7 photographic light archetypes, browse proactive shoot alerts, export `.ics` calendar invites, and add/remove stops via `/v1/geocode` with bidirectional Mac sync.
  - **Light Hunt (150 mi)**: Query `/v1/hunt` for the highest-scoring sunrise or sunset light within 150 miles (with signature hike distance/gain & horizon gate %) and **1-tap "+ Add to Trip"**.
- **Live AR Sky, Moon Path, Lens Viewfinder & 2D Ridge Compass (`ARSkyCompassView.swift`)**:
  - Live `AVFoundation` rear camera + 60 Hz `CMMotionManager` (`xTrueNorthZVertical`) overlaying the **360° 3D DEM terrain ridge silhouette**, **full daily Sun & Moon paths**, and target peak beacon across 24 hours.
  - **Optical Lens Viewfinder Frame** (`Wide`, `35mm`, `50mm`, `70mm`, `135mm`) with scaled 3:2 Full-Frame crop box + Rule-of-Thirds grid lines.
  - Graceful Simulator / no-camera twilight-sky mode with touch-drag sky panning, plus **2D Tripod Compass Mode** with a 360° polar terrain-horizon sky-clearance radar.
- **Pro Field Toolkit (`FieldToolsView.swift`)**:
  - **DoF & Hyperfocal Calculator** (FF / APS-C / M4/3 / Medium Format) with visual sharp-zone bar & 1-tap snap-to-hyperfocal.
  - **ND Filter Calculator (3/6/10/15-stop) + Live Haptic Bulb Countdown Timer**.
  - **Milky Way NPF Rule** + 3D terrain moonrise/moonset, shadowed dark-sky windows, Galactic Core azimuth, and annual 3D terrain-notch solar alignments.
  - **Backcountry 3-Day Offline Pack Downloader** pre-caching forecasts, vantages, ridge rings, trails, astro, and matrix on disk for Airplane Mode.
- **Lock Screen & Home Screen Widgets (`PhotoPlannerWidgets`)**:
  - `WidgetKit` extension (`accessoryCircular`, `accessoryRectangular`, `systemSmall`, `systemMedium`) synced automatically on every forecast refresh via `SharedWidgetSnapshot.swift`.

## 1-Command Xcode Setup (macOS)

1. From the repository root on your Mac:
   ```bash
   ./scripts/open-ios-xcode.sh
   ```
2. Pick your **Team** under **Signing & Capabilities** (for physical iPhone runs) or pick any **iPhone 15 / 16 Simulator** and press **⌘R**.
3. *(Optional — Live Mac Sync)* Start the Rust Edge API on your Mac:
   ```bash
   cargo run --release --manifest-path raycaster/Cargo.toml --bin photoplanner-server -- --bind 0.0.0.0:8787
   ```
   Then tap **Brief → Settings**, enter `http://<your-mac-name>.local:8787`, and tap **Test Connection (`/v1/health`)**.
