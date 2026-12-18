"""OpenStreetMap Overpass API client for postcode community amenities & infrastructure."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from src.corridors import AreaOfInterest

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
OVERPASS_ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
)


@dataclass
class AmenityPoint:
    category: str
    name: str
    lat: float
    lon: float
    tag: str


@dataclass
class OsmContext:
    counts: dict[str, int]
    road_segments: int
    points: list[AmenityPoint] = field(default_factory=list)
    source: str = "OpenStreetMap Overpass API"
    error: str | None = None

    @property
    def total_amenities(self) -> int:
        return sum(self.counts.values())


def _cache_path(bbox: tuple[float, float, float, float]) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.md5(str(bbox).encode()).hexdigest()[:12]
    return CACHE_DIR / f"osm_{digest}.json"


def _categorize_element(tags: dict[str, Any]) -> tuple[str, str] | None:
    amenity = tags.get("amenity", "")
    leisure = tags.get("leisure", "")
    shop = tags.get("shop", "")
    highway = tags.get("highway", "")
    pt = tags.get("public_transport", "")
    railway = tags.get("railway", "")

    if amenity in ("school", "kindergarten", "college", "university"):
        return "schools", amenity
    if amenity in ("hospital", "clinic", "doctors", "pharmacy"):
        return "healthcare", amenity
    if leisure in ("park", "playground", "nature_reserve", "recreation_ground"):
        return "parks", leisure
    if shop in ("supermarket", "convenience", "mall"):
        return "retail", shop
    if highway == "bus_stop" or pt in ("platform", "station") or railway == "station":
        return "transit", highway or pt or railway
    return None


def fetch_osm_context(aoi: AreaOfInterest, use_cache: bool = True, timeout: int = 20) -> OsmContext:
    west, south, east, north = aoi.bbox
    cache_file = _cache_path(aoi.bbox)

    raw_data: dict[str, Any] | None = None
    source = "OpenStreetMap Overpass API"

    if use_cache and cache_file.exists():
        with cache_file.open("r", encoding="utf-8") as f:
            raw_data = json.load(f)
        source = "OpenStreetMap Overpass API (cached)"
    else:
        bbox_str = f"{south},{west},{north},{east}"
        query = f"""
        [out:json][timeout:{timeout}];
        (
          nwr["amenity"="school"]({bbox_str});
          nwr["amenity"="hospital"]({bbox_str});
          nwr["amenity"="clinic"]({bbox_str});
          nwr["amenity"="pharmacy"]({bbox_str});
          nwr["leisure"="park"]({bbox_str});
          nwr["leisure"="playground"]({bbox_str});
          nwr["shop"="supermarket"]({bbox_str});
          node["highway"="bus_stop"]({bbox_str});
        );
        out center 400;
        """
        last_err: str | None = None
        for endpoint in OVERPASS_ENDPOINTS:
            try:
                resp = requests.post(
                    endpoint,
                    data={"data": query},
                    headers={"User-Agent": "MelbourneSydneySprawlML/0.1"},
                    timeout=timeout,
                )
                resp.raise_for_status()
                raw_data = resp.json()
                if use_cache:
                    with cache_file.open("w", encoding="utf-8") as f:
                        json.dump(raw_data, f)
                break
            except Exception as exc:
                last_err = str(exc)

        if raw_data is None:
            return OsmContext(
                counts={"schools": 0, "healthcare": 0, "parks": 0, "retail": 0, "transit": 0},
                road_segments=0,
                points=[],
                source="Unavailable (offline/rate-limited)",
                error=last_err,
            )

    counts = {"schools": 0, "healthcare": 0, "parks": 0, "retail": 0, "transit": 0}
    points: list[AmenityPoint] = []
    for el in raw_data.get("elements", []):
        tags = el.get("tags", {})
        cat_info = _categorize_element(tags)
        if not cat_info:
            continue
        category, tag_val = cat_info
        counts[category] += 1
        lat = el.get("lat") or el.get("center", {}).get("lat")
        lon = el.get("lon") or el.get("center", {}).get("lon")
        if lat is not None and lon is not None:
            name = tags.get("name") or f"Unnamed {tag_val.replace('_', ' ').title()}"
            points.append(AmenityPoint(category, name, float(lat), float(lon), tag_val))

    return OsmContext(counts=counts, road_segments=0, points=points, source=source)


def generate_demo_osm_context(aoi: AreaOfInterest) -> OsmContext:
    west, south, east, north = aoi.bbox
    lat_span, lon_span = north - south, east - west
    prefix = aoi.city or aoi.name.split(" ")[0]
    specs = [
        ("schools", f"{prefix} Central Secondary College (sample)", 0.56, 0.58, "school"),
        ("schools", f"{prefix} North Growth Primary (sample)", 0.47, 0.78, "school"),
        ("schools", f"{prefix} South Estate Primary (sample)", 0.38, 0.25, "school"),
        ("healthcare", f"{prefix} District Medical Centre (sample)", 0.44, 0.46, "clinic"),
        ("healthcare", f"{prefix} Family Health Hub (sample)", 0.45, 0.74, "clinic"),
        ("parks", f"{prefix} Creekside Reserve (sample)", 0.62, 0.47, "park"),
        ("parks", f"{prefix} District Sports Park (sample)", 0.34, 0.38, "park"),
        ("parks", f"{prefix} North Parkland (sample)", 0.52, 0.80, "park"),
        ("retail", f"{prefix} Town Centre Plaza (sample)", 0.50, 0.61, "supermarket"),
        ("retail", f"{prefix} Growth Retail Hub (sample)", 0.46, 0.77, "supermarket"),
        ("transit", f"{prefix} Station / Interchange (sample)", 0.58, 0.49, "station"),
        ("transit", f"{prefix} Corridor Bus Stop (sample)", 0.48, 0.76, "bus_stop"),
    ]
    points = [
        AmenityPoint(cat, name, round(south + yf * lat_span, 5), round(west + xf * lon_span, 5), tag)
        for cat, name, xf, yf, tag in specs
    ]
    return OsmContext(
        counts={"schools": 3, "healthcare": 2, "parks": 3, "retail": 2, "transit": 2},
        road_segments=420,
        points=points,
        source="Offline Demo Amenities",
    )
