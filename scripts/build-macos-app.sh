#!/usr/bin/env bash
set -euo pipefail

# Builds a double-clickable macOS Retina bundle: dist/PhotoPlanner.app
# Usage:
#   ./scripts/build-macos-app.sh            # builds dist/PhotoPlanner.app
#   ./scripts/build-macos-app.sh --install  # also copies into /Applications/PhotoPlanner.app

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_NAME="PhotoPlanner"
BUNDLE_ID="com.photoplanner.desktop"
APP_VERSION="0.3.0"
DIST_DIR="${ROOT_DIR}/dist"
APP_DIR="${DIST_DIR}/${APP_NAME}.app"
CONTENTS_DIR="${APP_DIR}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"
RES_DIR="${CONTENTS_DIR}/Resources"

echo "==> Building ${APP_NAME} (release)..."
cargo build --release --manifest-path "${ROOT_DIR}/raycaster/Cargo.toml" -p pp-desktop

BIN_PATH="${ROOT_DIR}/raycaster/target/release/photoplanner-desktop"
if [[ ! -x "${BIN_PATH}" ]]; then
  echo "ERROR: Release binary not found at ${BIN_PATH}" >&2
  exit 1
fi

echo "==> Assembling ${APP_DIR}..."
rm -rf "${APP_DIR}"
mkdir -p "${MACOS_DIR}" "${RES_DIR}"
cp "${BIN_PATH}" "${MACOS_DIR}/${APP_NAME}"
chmod +x "${MACOS_DIR}/${APP_NAME}"

# Generate a crisp Retina alpine-alpenglow AppIcon PNG (1024x1024) using pure Python (stdlib zlib/struct)
TMP_ICON_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_ICON_DIR}"' EXIT
BASE_PNG="${TMP_ICON_DIR}/icon_1024.png"

python3 - "${BASE_PNG}" <<'PYEOF'
import math, struct, sys, zlib

out_path = sys.argv[1]
N = 512

def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else (hi if x > hi else x)

def mix(a, b, t):
    return a + (b - a) * t

rows = []
for y in range(N):
    ny = y / (N - 1)
    row = bytearray([0])  # filter byte 0
    for x in range(N):
        nx = x / (N - 1)
        # Rounded macOS squircle mask
        cx, cy = abs(nx - 0.5) * 2.0, abs(ny - 0.5) * 2.0
        r_sq = (cx ** 4.2 + cy ** 4.2) ** (1.0 / 4.2)
        if r_sq > 0.96:
            row.extend((0, 0, 0, 0))
            continue
        alpha = clamp((0.96 - r_sq) / 0.025)

        # Sky gradient: deep twilight indigo -> glowing crimson/gold alpenglow horizon
        r = mix(14, 245, ny ** 1.45)
        g = mix(28, 128, ny ** 1.65)
        b = mix(72, 46, ny ** 1.15)

        # Radiant sun disc + halo near upper-right golden horizon
        dx, dy = nx - 0.68, ny - 0.34
        d_sun = math.hypot(dx, dy)
        halo = math.exp(-d_sun * 5.2) * 0.72
        disc = clamp((0.085 - d_sun) / 0.012)
        r = clamp(r + 255 * (halo * 0.65 + disc * 0.9), 0, 255)
        g = clamp(g + 210 * (halo * 0.52 + disc * 0.85), 0, 255)
        b = clamp(b + 120 * (halo * 0.30 + disc * 0.60), 0, 255)

        # Layered Yosemite-inspired Half Dome + Foreground Ridge silhouette
        ridge_far = 0.58 - 0.19 * math.exp(-((nx - 0.38) / 0.20) ** 2) - 0.14 * math.exp(-((nx - 0.76) / 0.24) ** 2)
        ridge_near = 0.74 - 0.11 * math.sin(nx * 5.2 + 0.6) - 0.06 * math.cos(nx * 11.0)

        if ny > ridge_near:
            r, g, b = 15, 23, 42
        elif ny > ridge_far:
            # Alpenglow-lit east-facing granite peak vs cool indigo shadow face
            lit_face = clamp((nx - 0.36) * 5.5)
            r = mix(30, 238, lit_face * 0.62)
            g = mix(41, 134, lit_face * 0.58)
            b = mix(68, 92, lit_face * 0.45)

        row.extend((int(r), int(g), int(b), int(alpha * 255)))
    rows.append(bytes(row))

def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

raw = b"".join(rows)
ihdr = struct.pack(">IIBBBBB", N, N, 8, 6, 0, 0, 0)
png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
with open(out_path, "wb") as f:
    f.write(png)
PYEOF

if command -v iconutil >/dev/null 2>&1 && command -v sips >/dev/null 2>&1; then
  ICONSET="${TMP_ICON_DIR}/AppIcon.iconset"
  mkdir -p "${ICONSET}"
  for sz in 16 32 64 128 256 512; do
    sips -z "${sz}" "${sz}" "${BASE_PNG}" --out "${ICONSET}/icon_${sz}x${sz}.png" >/dev/null
    sz2=$((sz * 2))
    if [[ "${sz2}" -le 512 ]]; then
      sips -z "${sz2}" "${sz2}" "${BASE_PNG}" --out "${ICONSET}/icon_${sz}x${sz}@2x.png" >/dev/null
    fi
  done
  cp "${BASE_PNG}" "${ICONSET}/icon_512x512@2x.png"
  iconutil -c icns "${ICONSET}" -o "${RES_DIR}/AppIcon.icns"
  ICON_KEY="<key>CFBundleIconFile</key><string>AppIcon</string>"
else
  cp "${BASE_PNG}" "${RES_DIR}/AppIcon.png"
  ICON_KEY=""
fi

cat > "${CONTENTS_DIR}/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>${APP_NAME}</string>
    <key>CFBundleIdentifier</key>
    <string>${BUNDLE_ID}</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>${APP_NAME}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>${APP_VERSION}</string>
    <key>CFBundleVersion</key>
    <string>${APP_VERSION}</string>
    ${ICON_KEY}
    <key>LSMinimumSystemVersion</key>
    <string>13.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSSupportsAutomaticGraphicsSwitching</key>
    <true/>
    <key>CFBundleURLTypes</key>
    <array>
        <dict>
            <key>CFBundleURLName</key>
            <string>com.photoplanner.desktop.deeplink</string>
            <key>CFBundleURLSchemes</key>
            <array>
                <string>photoplanner</string>
            </array>
        </dict>
    </array>
    <key>CFBundleDocumentTypes</key>
    <array>
        <dict>
            <key>CFBundleTypeName</key>
            <string>GPS Exchange Track</string>
            <key>CFBundleTypeRole</key>
            <string>Viewer</string>
            <key>CFBundleTypeExtensions</key>
            <array>
                <string>gpx</string>
                <string>kml</string>
            </array>
        </dict>
    </array>
</dict>
</plist>
PLIST

if command -v codesign >/dev/null 2>&1; then
  echo "==> Ad-hoc signing ${APP_DIR}..."
  codesign --force --deep --sign - "${APP_DIR}" >/dev/null 2>&1 || true
fi

echo "==> Built ${APP_DIR} successfully!"

if [[ "${1:-}" == "--install" ]]; then
  echo "==> Installing to /Applications/${APP_NAME}.app..."
  rm -rf "/Applications/${APP_NAME}.app"
  cp -R "${APP_DIR}" "/Applications/${APP_NAME}.app"
  echo "==> Installed! Launch PhotoPlanner from Spotlight or /Applications."
fi
