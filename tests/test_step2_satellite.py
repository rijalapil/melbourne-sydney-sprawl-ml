"""Step 2 tests: Corridor geometry, UTM projection, and Sentinel-2 snapshot alignment."""

from __future__ import annotations

import numpy as np

from src.corridors import get_corridor, load_corridors, resolve_location
from src.satellite import (
    BAND_KEYS,
    build_metric_grid,
    generate_synthetic_pair,
    utm_epsg_from_lonlat,
)


def test_corridors_and_bbox_math() -> None:
    corridors = load_corridors()
    assert len(corridors) == 8
    assert "mel-west" in corridors
    assert "syd-northwest" in corridors

    mel = get_corridor("mel-west")
    west, south, east, north = mel.bbox
    assert west < mel.lon < east
    assert south < mel.lat < north
    # Because cos(-37.8°) < 1, longitude degree span must be wider than latitude degree span
    assert (east - west) > (north - south)

    syd = resolve_location("2765")
    assert syd.key == "syd-northwest"
    assert syd.state == "NSW"


def test_utm_zone_selection_australia() -> None:
    mel = get_corridor("mel-west")
    syd = get_corridor("syd-northwest")
    # Melbourne is in UTM Zone 55 South; Sydney is in UTM Zone 56 South
    assert utm_epsg_from_lonlat(mel.lon, mel.lat) == "EPSG:32755"
    assert utm_epsg_from_lonlat(syd.lon, syd.lat) == "EPSG:32756"


def test_metric_grid_and_synthetic_snapshot() -> None:
    mel = get_corridor("mel-west", radius_km=4.0)
    crs, transform, height, width = build_metric_grid(mel.bbox, pixel_size_m=20.0)
    assert crs == "EPSG:32755"
    assert 350 <= height <= 450
    assert 350 <= width <= 450
    assert abs(transform.a) > 15.0

    snap_t1, snap_t2 = generate_synthetic_pair(mel, 2018, 2025, size=120)
    assert snap_t1.shape == snap_t2.shape == (120, 120)
    assert set(snap_t1.bands.keys()) == set(BAND_KEYS)
    assert snap_t1.pixel_area_ha > 0

    rgb = snap_t2.true_color_rgb()
    assert rgb.shape == (120, 120, 3)
    assert rgb.dtype == np.uint8
    assert int(rgb.max()) > 50
