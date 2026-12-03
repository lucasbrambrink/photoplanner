#!/usr/bin/env bash
set -euo pipefail

# Builds `pp-mobile-core` as a universal Apple XCFramework (`LightFinderCore.xcframework`)
# for iOS devices (`aarch64-apple-ios`) + iOS Simulators (`aarch64-apple-ios-sim`, `x86_64-apple-ios`),
# then generates the Xcode project via XcodeGen if installed.
#
# Run on macOS with Xcode Command Line Tools + rustup:
#   ./scripts/build-ios-core.sh            # release build (recommended for 60 fps Metal 3D)
#   ./scripts/build-ios-core.sh --debug    # fast debug build

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="${ROOT_DIR}/raycaster/Cargo.toml"
INCLUDE_DIR="${ROOT_DIR}/raycaster/crates/pp-mobile-core/include"
IOS_DIR="${ROOT_DIR}/mobile/ios"
FRAMEWORKS_DIR="${IOS_DIR}/Frameworks"
XCFRAMEWORK_OUT="${FRAMEWORKS_DIR}/LightFinderCore.xcframework"

PROFILE="release"
CARGO_FLAGS="--release"
if [[ "${1:-}" == "--debug" ]]; then
  PROFILE="debug"
  CARGO_FLAGS=""
fi

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "ERROR: iOS XCFramework packaging must be run on macOS with Xcode installed." >&2
  exit 1
fi

echo "==> Ensuring Rust iOS targets are installed..."
rustup target add aarch64-apple-ios aarch64-apple-ios-sim x86_64-apple-ios >/dev/null

echo "==> Building pp-mobile-core (${PROFILE}) for iOS Device (aarch64-apple-ios)..."
cargo build ${CARGO_FLAGS} --manifest-path "${MANIFEST}" -p pp-mobile-core --target aarch64-apple-ios

echo "==> Building pp-mobile-core (${PROFILE}) for iOS Simulator (arm64 + x86_64)..."
cargo build ${CARGO_FLAGS} --manifest-path "${MANIFEST}" -p pp-mobile-core --target aarch64-apple-ios-sim
cargo build ${CARGO_FLAGS} --manifest-path "${MANIFEST}" -p pp-mobile-core --target x86_64-apple-ios

SIM_TMP="$(mktemp -d)"
trap 'rm -rf "${SIM_TMP}"' EXIT

lipo -create \
  "${ROOT_DIR}/raycaster/target/aarch64-apple-ios-sim/${PROFILE}/libpp_mobile_core.a" \
  "${ROOT_DIR}/raycaster/target/x86_64-apple-ios/${PROFILE}/libpp_mobile_core.a" \
  -output "${SIM_TMP}/libpp_mobile_core.a"

echo "==> Packaging ${XCFRAMEWORK_OUT}..."
mkdir -p "${FRAMEWORKS_DIR}"
rm -rf "${XCFRAMEWORK_OUT}"

xcodebuild -create-xcframework \
  -library "${ROOT_DIR}/raycaster/target/aarch64-apple-ios/${PROFILE}/libpp_mobile_core.a" \
  -headers "${INCLUDE_DIR}" \
  -library "${SIM_TMP}/libpp_mobile_core.a" \
  -headers "${INCLUDE_DIR}" \
  -output "${XCFRAMEWORK_OUT}"

echo "==> Built ${XCFRAMEWORK_OUT} successfully!"

if command -v xcodegen >/dev/null 2>&1; then
  echo "==> Generating LightFinder.xcodeproj via XcodeGen..."
  (cd "${IOS_DIR}" && xcodegen generate)
  echo "==> Open ${IOS_DIR}/LightFinder.xcodeproj in Xcode and press Run!"
else
  echo "==> Tip: Install XcodeGen ('brew install xcodegen') and run:"
  echo "    cd mobile/ios && xcodegen generate && open LightFinder.xcodeproj"
fi
