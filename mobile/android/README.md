# LightFinder Android Integration Guide (Vulkan + Jetpack Compose)

`pp-mobile-core` is already Android-ready by design (`crate-type = ["rlib", "staticlib", "cdylib"]`) and ships with the Vulkan `ANativeWindow` surface constructor (`lf_engine_create_android_window`) in `raycaster/crates/pp-mobile-core/include/lightfinder_mobile.h`.

## How Android Plugs Into the Exact Same Rust Engine

1. **Build `libpp_mobile_core.so` for Android ABIs** using `cargo-ndk`:
   ```bash
   cargo install cargo-ndk
   rustup target add aarch64-linux-android armv7-linux-androideabi x86_64-linux-android
   cargo ndk -t arm64-v8a -t x86_64 -o mobile/android/app/src/main/jniLibs \
     build --release --manifest-path raycaster/Cargo.toml -p pp-mobile-core
   ```
2. **Thin JNI Bridge (`lightfinder_jni.c`)**:
   - Converts Android's `android.view.Surface` to `ANativeWindow *` via `ANativeWindow_fromSurface(env, surface)` and passes it directly into:
     ```c
     lf_engine_create_android_window(window, width, height, slug, cache_dir, api_base_url);
     ```
   - Forwards `SurfaceHolder.Callback` resize/destroy, Compose `detectTransformGestures` (`pan`, `pinch_zoom`, `two_finger_orbit`, `tap`), and `Choreographer.FrameCallback` (`lf_engine_tick` + `lf_engine_render_if_needed`).
3. **Jetpack Compose UI**:
   - Mirrors the SwiftUI views 1:1 by decoding the exact same JSON `MobileStateSnapshot` from `lf_engine_snapshot_json` using `kotlinx.serialization`.
   - Uses `SensorManager` (`TYPE_ROTATION_VECTOR`) to call `lf_engine_set_device_attitude(headingDeg, pitchDeg)` for Live Compass mode in the Lens Viewfinder.
