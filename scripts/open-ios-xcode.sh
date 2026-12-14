#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IOS_DIR="$ROOT_DIR/mobile/ios/PhotoPlannerField"

if ! command -v xcodegen >/dev/null 2>&1; then
  echo "xcodegen is not installed. Installing via Homebrew..."
  if command -v brew >/dev/null 2>&1; then
    brew install xcodegen
  else
    echo "Please install Homebrew (https://brew.sh) and run: brew install xcodegen" >&2
    exit 1
  fi
fi

cd "$IOS_DIR"
echo "Generating PhotoPlannerField.xcodeproj..."
xcodegen generate

echo "Opening PhotoPlannerField.xcodeproj in Xcode..."
open "$IOS_DIR/PhotoPlannerField.xcodeproj"
