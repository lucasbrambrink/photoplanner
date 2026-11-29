#!/usr/bin/env python3
"""
Offline Park Trail Pack Builder (`scripts/build_park_packs.py`).

Generates compact trail pack JSON files under `data/park_packs/<park_id>_trails.json`
for LightFinder's 5 flagship parks (Yosemite, SF Coast, Zion, Grand Teton, Olympic).

Usage:
    python3 scripts/build_park_packs.py --park yosemite --park sf_coast
    python3 scripts/build_park_packs.py --all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from planner.trail_packs import (  # noqa: E402
    FALLBACK_SF_COAST_TRAILS,
    FLAGSHIP_PARKS,
    PARK_PACKS_DIR,
    _attach_bbox,
    export_yosemite_pack_from_recreation_db,
    fetch_osm_trails_overpass,
)


def build_pack(park_id: str, *, skip_network: bool = False) -> int:
    if park_id not in FLAGSHIP_PARKS:
        raise SystemExit(f"Unknown park: {park_id}. Choose from {list(FLAGSHIP_PARKS)}")
    meta = FLAGSHIP_PARKS[park_id]
    PARK_PACKS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PARK_PACKS_DIR / f"{park_id}_trails.json"

    if park_id == "yosemite":
        trails = export_yosemite_pack_from_recreation_db(output_path=out_path)
        print(f"[park-pack] {park_id}: exported {len(trails)} trails from recreation.db -> {out_path}")
        return len(trails)

    trails = []
    if not skip_network:
        min_lat, min_lon, max_lat, max_lon = meta["bbox"]
        # Fetch rich hiking trail coverage around the primary scenic corridors
        if park_id == "sf_coast":
            bboxes = [
                (37.48, -122.55, 37.67, -122.40),  # Montara, Pacifica, Pedro Point, Sweeney Ridge, Half Moon Bay
                (37.81, -122.66, 37.96, -122.46),  # Marin Headlands & Mt. Tamalpais
            ]
        else:
            bboxes = [(min_lat, min_lon, max_lat, max_lon)]
        seen_ids: set[str] = set()
        for b in bboxes:
            try:
                chunk = fetch_osm_trails_overpass(
                    b[0], b[1], b[2], b[3], timeout_s=22.0, max_trails=320
                )
                for t in chunk:
                    if t["id"] not in seen_ids:
                        seen_ids.add(t["id"])
                        trails.append(t)
                print(f"[park-pack] {park_id}: fetched {len(chunk)} live OSM trails for bbox {b}")
            except Exception as exc:
                print(f"[park-pack] {park_id}: Overpass fetch failed for {b} ({exc})")

    if park_id == "sf_coast":
        # Merge verified named SF Coast trails so Montara / Pedro Point / Sweeney Ridge are always present
        existing_names = {t["name"].lower() for t in trails}
        for fb in FALLBACK_SF_COAST_TRAILS:
            if fb["name"].lower() not in existing_names:
                trails.insert(0, _attach_bbox(dict(fb)))

    if trails:
        out_path.write_text(json.dumps({"park_id": park_id, "trails": trails}), encoding="utf-8")
        print(f"[park-pack] {park_id}: wrote {len(trails)} trails -> {out_path}")
    return len(trails)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline trail packs for flagship parks.")
    parser.add_argument("--park", action="append", help="Park ID to build (repeatable)")
    parser.add_argument("--all", action="store_true", help="Build all 5 flagship parks")
    parser.add_argument("--skip-network", action="store_true", help="Offline mode (no Overpass API)")
    args = parser.parse_args()

    targets = list(FLAGSHIP_PARKS.keys()) if args.all else (args.park or ["yosemite", "sf_coast"])
    for p in targets:
        build_pack(p, skip_network=args.skip_network)


if __name__ == "__main__":
    main()
