"""Melbourne & Sydney growth corridor definitions and bounding-box utilities."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

CORRIDORS_FILE = Path(__file__).resolve().parent.parent / "data" / "corridors.json"


@dataclass(frozen=True)
class AreaOfInterest:
    """Geographic bounding window around a Melbourne/Sydney corridor or Australian postcode."""

    key: str
    postcode: str
    city: str
    name: str
    state: str
    region: str
    lat: float
    lon: float
    radius_km: float
    planning_notes: str = ""
    census_ref: dict[str, Any] | None = None
    source: str = "preset"

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """Compute (west, south, east, north) WGS84 bounding box from center + radius_km.

        1 degree of latitude is ~111.32 km everywhere on Earth, while 1 degree of longitude
        shrinks by cos(latitude) as you move away from the Equator (for Melbourne at -37.8°,
        1° longitude is ~88 km). Accounting for cos(lat) keeps our study window square in km.
        """
        lat_delta = self.radius_km / 111.32
        lon_delta = self.radius_km / (111.32 * max(math.cos(math.radians(self.lat)), 0.1))
        return (
            round(self.lon - lon_delta, 5),
            round(self.lat - lat_delta, 5),
            round(self.lon + lon_delta, 5),
            round(self.lat + lat_delta, 5),
        )

    @property
    def approx_area_ha(self) -> float:
        """Approximate bounding-box area in hectares (1 km² = 100 ha)."""
        side_km = self.radius_km * 2.0
        return round(side_km * side_km * 100.0, 1)


def load_corridors() -> dict[str, dict[str, Any]]:
    """Load curated Melbourne & Sydney growth corridors."""
    with CORRIDORS_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_corridor(key: str, radius_km: float | None = None) -> AreaOfInterest:
    """Retrieve a curated corridor by key (e.g., 'mel-west', 'syd-northwest')."""
    corridors = load_corridors()
    if key not in corridors:
        raise KeyError(f"Unknown corridor key '{key}'. Available: {list(corridors.keys())}")
    item = corridors[key]
    return AreaOfInterest(
        key=item["key"],
        postcode=item["postcode"],
        city=item["city"],
        name=item["name"],
        state=item["state"],
        region=item["region"],
        lat=float(item["lat"]),
        lon=float(item["lon"]),
        radius_km=float(radius_km if radius_km is not None else item["default_radius_km"]),
        planning_notes=item.get("planning_notes", ""),
        census_ref=item.get("census_ref"),
        source="preset",
    )


def resolve_location(query: str, radius_km: float = 4.0, timeout: int = 10) -> AreaOfInterest:
    """Resolve a corridor key, postcode (e.g., '3029', '2765'), or Australian suburb name."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Please provide a corridor key, postcode, or suburb name.")

    corridors = load_corridors()
    if cleaned in corridors:
        return get_corridor(cleaned, radius_km=radius_km)

    for key, item in corridors.items():
        if item["postcode"] == cleaned:
            return get_corridor(key, radius_km=radius_km)

    # Fallback: live OpenStreetMap Nominatim geocoding restricted to Australia
    resp = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={
            "q": f"{cleaned}, Australia",
            "format": "jsonv2",
            "addressdetails": 1,
            "countrycodes": "au",
            "limit": 1,
        },
        headers={"User-Agent": "MelbourneSydneySprawlML/0.1"},
        timeout=timeout,
    )
    resp.raise_for_status()
    results = resp.json()
    if not results:
        raise ValueError(f"Could not find '{cleaned}' in Australia.")

    top = results[0]
    addr = top.get("address", {})
    return AreaOfInterest(
        key=f"custom-{cleaned.lower().replace(' ', '-')}",
        postcode=str(addr.get("postcode", cleaned if cleaned.isdigit() else "N/A")),
        city=addr.get("city") or addr.get("state", "AU"),
        name=top.get("display_name", cleaned).split(",")[0],
        state=addr.get("state", "AU"),
        region=addr.get("county") or addr.get("suburb") or addr.get("state", "AU"),
        lat=float(top["lat"]),
        lon=float(top["lon"]),
        radius_km=float(radius_km),
        planning_notes="Geocoded dynamically via OpenStreetMap Nominatim.",
        census_ref=None,
        source="nominatim",
    )
