"""Unit and integration tests for PhotoPlanner's 3-tier Canopy Height & Foliage-Occlusion Engine."""

from __future__ import annotations

import math

import numpy as np

from planner.canopy import (
    M_PER_DEG_LAT,
    classify_canopy_sightline,
    compute_canopy_horizon_ring,
    decode_ring_b64,
    encode_ring_b64,
    latlon_to_mercator,
    latlon_to_quadkey,
    load_park_canopy_pack,
    meters_per_deg_lon,
)


def _make_synthetic_patch(
    lat: float,
    lon: float,
    chm_grid: np.ndarray,
    *,
    half_m: float = 220.0,
    density_grid: np.ndarray | None = None,
) -> dict:
    cos_lat = max(0.2, math.cos(math.radians(lat)))
    mx0, my0 = latlon_to_mercator(lat, lon)
    mh = half_m / cos_lat
    return {
        "chm": chm_grid.astype(np.uint8),
        "density": density_grid.astype(np.uint8) if density_grid is not None else None,
        "min_mx": mx0 - mh,
        "max_mx": mx0 + mh,
        "min_my": my0 - mh,
        "max_my": my0 + mh,
        "step_m_merc": (2.0 * mh) / max(1, chm_grid.shape[1] - 1),
        "source": "synthetic_test",
        "resolution_m": 2.0,
    }


def _make_sloped_dem(lat: float, lon: float, slope_north_m_per_m: float = 0.0, base_z: float = 2000.0):
    """Creates a synthetic `(w, h, lon_nw, lat_nw, dx_deg, dy_deg, grid)` DEM sloping north."""
    w, h = 101, 101
    half_m = 300.0
    m_lon = meters_per_deg_lon(lat)
    dlat = half_m / M_PER_DEG_LAT
    dlon = half_m / m_lon
    lat_nw = lat + dlat
    lon_nw = lon - dlon
    dx_deg = (2.0 * dlon) / (w - 1)
    dy_deg = (2.0 * dlat) / (h - 1)

    rows = np.arange(h, dtype=np.float32)
    lats = lat_nw - rows * dy_deg
    dn_m = (lats - lat) * M_PER_DEG_LAT
    z_col = base_z + dn_m * slope_north_m_per_m
    grid = np.broadcast_to(z_col[:, None], (h, w)).astype(np.float32).copy()
    return (w, h, lon_nw, lat_nw, dx_deg, dy_deg, grid)


def test_quadkey_and_ring_encoding_roundtrip():
    # Known Yosemite quadkey at zoom 9
    assert latlon_to_quadkey(37.7456, -119.5332, zoom=9) == "023010303"
    assert latlon_to_quadkey(37.5600, -122.5100, zoom=9) == "023010221"

    angles = [-25.0, -12.5, 0.0, 4.5, 18.0, 42.5, 79.5]
    b64 = encode_ring_b64(angles)
    decoded = decode_ring_b64(b64)
    assert np.allclose(decoded, angles, atol=0.26)


def test_bare_rock_is_open():
    lat, lon = 37.7305, -119.5736
    chm = np.zeros((221, 221), dtype=np.uint8)
    patch = _make_synthetic_patch(lat, lon, chm)
    dem = _make_sloped_dem(lat, lon, slope_north_m_per_m=0.0)

    ring = compute_canopy_horizon_ring(lat, lon, patch, dem, num_bins=36)
    cls = classify_canopy_sightline(
        ring["ring_center_deg"],
        ring["ring_best_12m_deg"],
        ring["overhead_canopy_m"],
        target_az_deg=0.0,
        target_el_deg=2.0,
        density_pct=ring["density_pct"],
    )
    assert cls["status"] == "open"
    assert cls["overhead_canopy_m"] == 0.0


def test_dense_flat_timber_is_occluded():
    lat, lon = 37.4365, -122.3450
    chm = np.full((221, 221), 28, dtype=np.uint8)
    patch = _make_synthetic_patch(lat, lon, chm)
    dem = _make_sloped_dem(lat, lon, slope_north_m_per_m=0.0)

    ring = compute_canopy_horizon_ring(lat, lon, patch, dem, num_bins=36)
    cls = classify_canopy_sightline(
        ring["ring_center_deg"],
        ring["ring_best_12m_deg"],
        ring["overhead_canopy_m"],
        target_az_deg=0.0,
        target_el_deg=4.0,
        density_pct=ring["density_pct"],
    )
    assert cls["status"] == "occluded"
    assert cls["canopy_clearance_deg"] < -15.0


def test_steep_downhill_dropoff_keeps_trees_open():
    """25 m trees 60 m down a steep 45° canyon wall stay below eye level -> OPEN."""
    lat, lon = 37.7305, -119.5736
    chm = np.zeros((221, 221), dtype=np.uint8)
    # Place 25 m forest starting ~45 m north (rows 0..85 in a north-up grid where center is row 110)
    chm[:88, :] = 25
    patch = _make_synthetic_patch(lat, lon, chm, half_m=220.0)
    # Steep -0.75 m/m drop going north (at 60m north, ground is 45m below tripod, so 25m trees sit 20m BELOW!)
    dem = _make_sloped_dem(lat, lon, slope_north_m_per_m=-0.75)

    ring = compute_canopy_horizon_ring(lat, lon, patch, dem, num_bins=36)
    cls = classify_canopy_sightline(
        ring["ring_center_deg"],
        ring["ring_best_12m_deg"],
        ring["overhead_canopy_m"],
        target_az_deg=0.0,
        target_el_deg=1.0,
        density_pct=ring["density_pct"],
    )
    assert cls["status"] == "open", f"Expected steep downhill trees to stay open, got {cls}"


def test_12m_trailside_clearing_classified_as_partial_window():
    """
    Centerline is blocked by a local 20 m tree stand directly north,
    but stepping 10 m east opens a clean rock-outcrop corridor -> PARTIAL ('Tree Window').
    """
    lat, lon = 37.7400, -119.5500
    chm = np.zeros((221, 221), dtype=np.uint8)
    # Center pixel is (110, 110) at 2 m/px. Place a 20 m forest wall on the WEST side & centerline (cols <= 112),
    # leaving an open granite clearing starting 6 m EAST (cols >= 113)!
    chm[:, :113] = 20
    patch = _make_synthetic_patch(lat, lon, chm, half_m=220.0)
    dem = _make_sloped_dem(lat, lon, slope_north_m_per_m=0.0)

    ring = compute_canopy_horizon_ring(lat, lon, patch, dem, num_bins=36, scout_buffer_m=12.0)
    cls = classify_canopy_sightline(
        ring["ring_center_deg"],
        ring["ring_best_12m_deg"],
        ring["overhead_canopy_m"],
        target_az_deg=0.0,
        target_el_deg=3.0,
        density_pct=ring["density_pct"],
    )
    assert cls["status"] == "partial", f"Expected 12m lateral gap to yield 'partial', got {cls}"
    assert cls["best_12m_clearance_deg"] > cls["canopy_clearance_deg"]


def test_prebaked_park_canopy_packs_load():
    for pid in ("yosemite", "sf_coast", "zion", "grand_teton", "olympic"):
        pack = load_park_canopy_pack(pid)
        assert pack is not None, f"Missing baked canopy pack for {pid}"
        assert pack["park_id"] == pid
        assert pack["total_samples"] > 1000
        assert len(pack["trails"]) > 50
        first_s = pack["trails"][0]["samples"][0]
        rc = decode_ring_b64(first_s["rc"])
        rb = decode_ring_b64(first_s["rb"])
        assert rc.shape == (36,)
        assert rb.shape == (36,)
        # Best 12 m buffer angle must always be <= centerline angle (within quantization tolerance)
        assert np.all(rb <= rc + 0.6)


def test_api_canopy_horizon_endpoint():
    import asyncio, json
    from api_server import app

    async def _call(path: str, qs: str):
        status_code = 500
        chunks: list[bytes] = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg):
            nonlocal status_code
            if msg["type"] == "http.response.start":
                status_code = msg["status"]
            elif msg["type"] == "http.response.body":
                chunks.append(msg.get("body", b""))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": qs.encode("ascii"),
            "headers": [],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8420),
        }
        await app(scope, receive, send)
        return status_code, json.loads(b"".join(chunks).decode("utf-8"))

    # Glacier Point -> Half Dome should return 72-bin OPEN canopy horizon
    st, data = asyncio.run(
        _call(
            "/api/canopy-horizon",
            "lat=37.7305&lon=-119.5736&target_lat=37.7459&target_lon=-119.5332&target_elev_m=2693&target_name=Half%20Dome&park=yosemite",
        )
    )
    assert st == 200
    assert data["status"] == "open"
    assert len(data["ring_center_deg"]) == 72
    assert len(data["ring_best_12m_deg"]) == 72
    assert data["source"] in ("meta_wri_chm_1m", "usgs_3dep_lidar_2m", "usfs_nlcd_tcc_30m")

