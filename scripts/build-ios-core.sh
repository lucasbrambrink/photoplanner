#!/usr/bin/env bash
set -euo pipefail

# Builds `pp-mobile-core` as an Apple XCFramework (`LightFinderCore.xcframework`)
# for iOS devices (`aarch64-apple-ios`) + iOS Simulators (`aarch64-apple-ios-sim`, `x86_64-apple-ios`),
# then generates `mobile/ios/LightFinder.xcodeproj` via XcodeGen if installed.
#
# Usage (on macOS with full Xcode installed):
#   ./scripts/build-ios-core.sh                   # universal release build (device + simulator)
#   ./scripts/build-ios-core.sh --sim-only        # fast Apple Silicon / host Simulator-only release build
#   ./scripts/build-ios-core.sh --debug           # universal debug build
#   ./scripts/build-ios-core.sh --sim-only --debug

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="${ROOT_DIR}/raycaster/Cargo.toml"
INCLUDE_DIR="${ROOT_DIR}/raycaster/crates/pp-mobile-core/include"
IOS_DIR="${ROOT_DIR}/mobile/ios"
FRAMEWORKS_DIR="${IOS_DIR}/Frameworks"
XCFRAMEWORK_OUT="${FRAMEWORKS_DIR}/LightFinderCore.xcframework"

PROFILE="release"
CARGO_FLAGS="--release"
SIM_ONLY=0

for arg in "$@"; do
  case "${arg}" in
    --debug)
      PROFILE="debug"
      CARGO_FLAGS=""
      ;;
    --sim-only)
      SIM_ONLY=1
      ;;
    -h|--help)
      sed -n '4,14p' "${BASH_SOURCE[0]}"
      exit 0
      ;;
    *)
      echo "Unknown flag: ${arg}" >&2
      exit 1
      ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "ERROR: iOS XCFramework packaging must be run on macOS with Xcode installed." >&2
  exit 1
fi

# Auto-detect full Xcode.app if `xcode-select` is still pointing to CommandLineTools
REQUIRED_SDK="iphoneos"
if [[ "${SIM_ONLY}" -eq 1 ]]; then
  REQUIRED_SDK="iphonesimulator"
fi

if ! xcrun --sdk "${REQUIRED_SDK}" --show-sdk-path >/dev/null 2>&1; then
  FOUND_XCODE=""
  for candidate in /Applications/Xcode.app /Applications/Xcode-*.app; do
    if [[ -d "${candidate}/Contents/Developer" ]]; then
      if DEVELOPER_DIR="${candidate}/Contents/Developer" xcrun --sdk "${REQUIRED_SDK}" --show-sdk-path >/dev/null 2>&1; then
        FOUND_XCODE="${candidate}/Contents/Developer"
        break
      fi
    fi
  done

  if [[ -n "${FOUND_XCODE}" ]]; then
    export DEVELOPER_DIR="${FOUND_XCODE}"
    echo "==> Active xcode-select lacked '${REQUIRED_SDK}' SDK; using ${DEVELOPER_DIR}"
    echo "    (Tip: make this permanent with: sudo xcode-select -s ${DEVELOPER_DIR})"
  else
    CURRENT_DEV_DIR="$(xcode-select -p 2>/dev/null || echo 'none')"
    cat >&2 <<EOF
ERROR: Apple iOS SDK ('${REQUIRED_SDK}') could not be located.
Current xcode-select path: ${CURRENT_DEV_DIR}

Apple Command Line Tools only include the macOS SDK — full Xcode is required for iOS builds.

How to fix:
  1. If Xcode is already installed at /Applications/Xcode.app, switch xcode-select to it:
       sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
       sudo xcodebuild -license accept
  2. If Xcode is installed but missing the iOS platform runtime:
       xcodebuild -downloadPlatform iOS
  3. If Xcode is not installed yet:
       Install Xcode from the Mac App Store (or https://developer.apple.com/xcode/), launch it once,
       and then re-run ./scripts/build-ios-core.sh
EOF
    exit 1
  fi
fi

export IPHONEOS_DEPLOYMENT_TARGET="${IPHONEOS_DEPLOYMENT_TARGET:-16.0}"
echo "==> Using Xcode Developer Dir: ${DEVELOPER_DIR:-$(xcode-select -p)}"
echo "==> iOS Deployment Target: ${IPHONEOS_DEPLOYMENT_TARGET}"

mkdir -p "${FRAMEWORKS_DIR}"
rm -rf "${XCFRAMEWORK_OUT}"

if [[ "${SIM_ONLY}" -eq 1 ]]; then
  HOST_ARCH="$(uname -m)"
  if [[ "${HOST_ARCH}" == "arm64" ]]; then
    SIM_TARGET="aarch64-apple-ios-sim"
  else
    SIM_TARGET="x86_64-apple-ios"
  fi
  echo "==> Ensuring Rust target (${SIM_TARGET}) is installed..."
  rustup target add "${SIM_TARGET}" >/dev/null

  echo "==> Building pp-mobile-core (${PROFILE}) for iOS Simulator (${SIM_TARGET})..."
  cargo build ${CARGO_FLAGS} --manifest-path "${MANIFEST}" -p pp-mobile-core --target "${SIM_TARGET}"

  echo "==> Packaging simulator-only ${XCFRAMEWORK_OUT}..."
  xcodebuild -create-xcframework \
    -library "${ROOT_DIR}/raycaster/target/${SIM_TARGET}/${PROFILE}/libpp_mobile_core.a" \
    -headers "${INCLUDE_DIR}" \
    -output "${XCFRAMEWORK_OUT}"
else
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

  echo "==> Packaging universal ${XCFRAMEWORK_OUT}..."
  xcodebuild -create-xcframework \
    -library "${ROOT_DIR}/raycaster/target/aarch64-apple-ios/${PROFILE}/libpp_mobile_core.a" \
    -headers "${INCLUDE_DIR}" \
    -library "${SIM_TMP}/libpp_mobile_core.a" \
    -headers "${INCLUDE_DIR}" \
    -output "${XCFRAMEWORK_OUT}"
fi

echo "==> Built ${XCFRAMEWORK_OUT} successfully!"

if command -v xcodegen >/dev/null 2>&1; then
  echo "==> Generating LightFinder.xcodeproj via XcodeGen..."
  (cd "${IOS_DIR}" && xcodegen generate)
  echo "==> Open ${IOS_DIR}/LightFinder.xcodeproj in Xcode and press Run!"
else
  echo "==> Tip: Install XcodeGen ('brew install xcodegen') and run:"
  echo "    cd mobile/ios && xcodegen generate && open LightFinder.xcodeproj"
fi
