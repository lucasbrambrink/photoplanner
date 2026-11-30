#!/usr/bin/env bash
set -euo pipefail

# Build and launch the native Rust PhotoPlanner Desktop app (Metal on macOS, Vulkan on Linux)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "Building LightFinder Desktop (release, native GPU)..."
cargo run --release --manifest-path "$ROOT_DIR/raycaster/Cargo.toml" --bin photoplanner-desktop -- "$@"
