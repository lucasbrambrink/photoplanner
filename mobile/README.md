# LightFinder Mobile (iOS SwiftUI + Shared Rust `wgpu` Core, Android-Ready)

LightFinder Mobile brings the full **3D terrain + volumetric cloud + curved-Earth radiative corridor** engine from `origin/desktop` to mobile devices with zero duplicated graphics or atmospheric physics code.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Native Mobile UI Shells                                                │
│  • iOS (Now):     mobile/ios/LightFinder (SwiftUI + CAMetalLayer)       │
│  • Android (Next): mobile/android (Jetpack Compose + SurfaceView/Vulkan)│
└───────────────────────────────┬─────────────────────────────────────────┘
                                │  Panic-safe C-ABI (`lightfinder_mobile.h`)
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Shared Cross-Platform Rust Core (`raycaster/crates/pp-mobile-core`)    │
│  • `MobileEngine`: touch gesture physics (1-finger ground-locked pan,   │
│    2-finger pinch/orbit/twist/tilt, tap-to-inspect & drop tripod,       │
│    CoreMotion/SensorManager live compass), timeline scrubber, dirty-    │
│    checked battery-friendly rendering, async terrain/weather/cloud jobs │
│  • `SwapchainPresenter`: wgpu Metal (`CAMetalLayer`) & Vulkan           │
│    (`ANativeWindow`) fullscreen-triangle blit from `PhotoRenderer`      │
├─────────────────────────────────────────────────────────────────────────┤
│  Reused Desktop Crates (100% Shared)                                    │
│  `pp-render` · `pp-weather` · `pp-solar` · `pp-raycast` ·               │
│  `pp-atmosphere` · `pp-trails` · `pp-terrain`                           │
└─────────────────────────────────────────────────────────────────────────┘
```

## Milestone 1 Features (Implemented)

- **Full-Bleed Native 3D Terrain & Volumetric Cloud Viewer** powered directly by `pp-render` (`wgpu` Metal on iOS, Vulkan on Android)
- **Apple-Maps-Grade Touch Controls** (`1-finger` true 1:1 ground-locked pan, `2-finger` pinch zoom + compass rotation + vertical pitch tilt, `double-tap` zoom, `single-tap` terrain elevation/sunlit raycast + one-tap **Drop Tripod**)
- **Interactive 24-Hour Timeline Scrubber** with Sunrise / Sunset / Milky Way quick jumps, date stepper, live sun azimuth/elevation readout, and smooth Play/Pause time-lapse
- **Full-Frame Lens Viewfinder (`14–200 mm`)** with `3:2` / `16:9` / `4:5` crop frame mask, rule-of-thirds grid, exact FOV/azimuth/pitch HUD, and iOS `CoreLocation` + `CoreMotion` **Live Compass Aim**
- **Probabilistic Light Brief Sheet** with `P10 / P50 / P90` scenario toggle, Sunset Quality Grade, live GOES satellite callouts, Weather Simulation overrides (`Live / Clear / Rain / Snow / Fog`), Surface Style (`Photoreal / Topo / Relief`), layer toggles, and tappable 7-day sunrise/sunset windows
- **Location Explorer** with 7 flagship presets, live geocode search, and **Use My GPS Location**

## Building & Running on iOS (macOS + Xcode)

1. Install prerequisites on your Mac:
   ```bash
   brew install xcodegen
   rustup target add aarch64-apple-ios aarch64-apple-ios-sim x86_64-apple-ios
   ```
2. Build `LightFinderCore.xcframework` and generate `LightFinder.xcodeproj`:
   ```bash
   ./scripts/build-ios-core.sh
   ```
3. Open `mobile/ios/LightFinder.xcodeproj` in Xcode, pick an iOS Simulator or connected iPhone, and press **Run**.
4. *(Optional)* Point the app at a running `photoplanner-server` (`pp-api`) instance by setting `PHOTOPLANNER_API_URL` in the Xcode scheme environment for `<50 ms` edge-cached HRRR forecasts and tiles.

## Testing the Shared Rust Core on Linux / macOS

```bash
cargo test --manifest-path raycaster/Cargo.toml -p pp-mobile-core
```
