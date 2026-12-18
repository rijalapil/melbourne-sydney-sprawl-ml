"""Step 2: Swath-verified Sentinel-2 L2A STAC fetcher, cloud masking & UTM alignment.

Key concepts implemented here:
1. STAC catalog search (Element84 AWS Earth Search) — zero API keys required.
2. Swath-coverage filtering (>=90% AOI overlap) to reject deceptive 0%-cloud edge tiles.
3. Cloud & shadow masking via Sentinel-2 Scene Classification Layer (SCL).
4. Windowed HTTP Cloud-Optimized GeoTIFF (COG) reading via rasterio (downloads KB, not GB).
5. Metric UTM reprojection so Historic (T1) and Current (T2) align pixel-for-pixel.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pystac_client import Client
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from rasterio.windows import from_bounds as window_from_bounds
from shapely.geometry import box as shapely_box
from shapely.geometry import shape as shapely_shape

from src.corridors import AreaOfInterest

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
EARTH_SEARCH_URL = "https://earth-search.aws.element84.com/v1"
SENTINEL_COLLECTION = "sentinel-2-l2a"

# 5 optical bands needed for true-color RGB + urban/vegetation/bare-earth/water indices
BAND_KEYS: tuple[str, ...] = ("blue", "green", "red", "nir", "swir16")

# Sentinel-2 SCL classes to mask: 0=no_data, 1=saturated, 3=cloud_shadow, 8=cloud_med, 9=cloud_high, 10=cirrus
CLOUD_MASK_SCL: tuple[int, ...] = (0, 1, 3, 8, 9, 10)


@dataclass
class SatelliteSnapshot:
    """Multi-band Sentinel-2 surface reflectance composite aligned on a metric UTM grid."""

    year: int
    bands: dict[str, np.ndarray]  # float32 reflectance in [0, 1], shape (H, W)
    bbox: tuple[float, float, float, float]  # WGS84 (west, south, east, north)
    pixel_size_m: float
    scene_dates: list[str]
    cloud_cover_avg: float
    source: str

    @property
    def shape(self) -> tuple[int, int]:
        return self.bands["red"].shape

    @property
    def pixel_area_ha(self) -> float:
        """Exact area of one pixel in hectares (e.g., 20m x 20m = 400 m² = 0.04 ha)."""
        return (self.pixel_size_m * self.pixel_size_m) / 10000.0

    def true_color_rgb(self, clip_percentile: float = 98.5) -> np.ndarray:
        """Contrast-stretched uint8 RGB image for visualization and map overlays."""
        rgb = np.stack(
            [
                np.nan_to_num(self.bands["red"], nan=0.0),
                np.nan_to_num(self.bands["green"], nan=0.0),
                np.nan_to_num(self.bands["blue"], nan=0.0),
            ],
            axis=-1,
        )
        valid = rgb[rgb > 0]
        hi = max(float(np.percentile(valid, clip_percentile)) if valid.size else 0.3, 0.15)
        scaled = np.clip(rgb / hi, 0.0, 1.0)
        return (np.power(scaled, 1.0 / 1.25) * 255).astype(np.uint8)


def utm_epsg_from_lonlat(lon: float, lat: float) -> str:
    """Compute the local metric UTM EPSG code (Melbourne -> EPSG:32755, Sydney -> EPSG:32756)."""
    zone = int((lon + 180.0) // 6) + 1
    return f"EPSG:{32700 + zone}" if lat < 0 else f"EPSG:{32600 + zone}"


def build_metric_grid(
    bbox: tuple[float, float, float, float],
    pixel_size_m: float = 20.0,
) -> tuple[str, Any, int, int]:
    """Create a common UTM pixel grid covering a WGS84 bounding box."""
    west, south, east, north = bbox
    dst_crs = utm_epsg_from_lonlat((west + east) / 2.0, (south + north) / 2.0)

    transformer = Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)
    xs, ys = transformer.transform([west, east, west, east], [south, south, north, north])
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    width = max(64, int(round((max_x - min_x) / pixel_size_m)))
    height = max(64, int(round((max_y - min_y) / pixel_size_m)))
    max_dim = 512
    if max(width, height) > max_dim:
        scale = max_dim / max(width, height)
        width = max(64, int(round(width * scale)))
        height = max(64, int(round(height * scale)))

    dst_transform = from_bounds(min_x, min_y, max_x, max_y, width, height)
    return dst_crs, dst_transform, height, width


def _read_cog_window(
    href: str,
    dst_crs: str,
    dst_transform: Any,
    height: int,
    width: int,
    resampling: Resampling = Resampling.bilinear,
) -> np.ndarray:
    """Stream only the AOI bounding window from a remote COG over HTTP and reproject."""
    dst = np.full((height, width), np.nan, dtype=np.float32)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        with rasterio.open(href) as src:
            dst_bounds = rasterio.transform.array_bounds(height, width, dst_transform)
            transformer = Transformer.from_crs(dst_crs, src.crs, always_xy=True)
            sx, sy = transformer.transform(
                [dst_bounds[0], dst_bounds[2], dst_bounds[0], dst_bounds[2]],
                [dst_bounds[1], dst_bounds[1], dst_bounds[3], dst_bounds[3]],
            )
            pad = 200.0
            win = window_from_bounds(
                min(sx) - pad, min(sy) - pad, max(sx) + pad, max(sy) + pad, transform=src.transform
            ).intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            if win.width < 2 or win.height < 2:
                return dst
            src_data = src.read(1, window=win).astype(np.float32)
            reproject(
                source=src_data,
                destination=dst,
                src_transform=src.window_transform(win),
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                resampling=resampling,
                src_nodata=0,
                dst_nodata=np.nan,
            )
    return dst


def _cache_path(aoi: AreaOfInterest, year: int, pixel_size_m: float) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.md5(f"{aoi.bbox}_{year}_{pixel_size_m}".encode()).hexdigest()[:12]
    return CACHE_DIR / f"s2_{aoi.postcode}_{year}_{digest}.npz"


def fetch_sentinel2_composite(
    aoi: AreaOfInterest,
    year: int,
    pixel_size_m: float = 20.0,
    max_scenes: int = 3,
    use_cache: bool = True,
) -> SatelliteSnapshot:
    """Fetch a cloud-masked May–Oct median Sentinel-2 L2A composite for an AOI."""
    cache_file = _cache_path(aoi, year, pixel_size_m)
    if use_cache and cache_file.exists():
        loaded = np.load(cache_file, allow_pickle=True)
        return SatelliteSnapshot(
            year=int(loaded["year"]),
            bands={k: loaded[k].astype(np.float32) for k in BAND_KEYS},
            bbox=tuple(float(v) for v in loaded["bbox"]),
            pixel_size_m=float(loaded["pixel_size_m"]),
            scene_dates=list(loaded["scene_dates"]),
            cloud_cover_avg=float(loaded["cloud_cover_avg"]),
            source="Sentinel-2 L2A (cached)",
        )

    client = Client.open(EARTH_SEARCH_URL)
    aoi_poly = shapely_box(*aoi.bbox)

    # Prefer cool/dry Australian season (May–Oct) to keep vegetation & sun angles comparable
    items = []
    for window in (f"{year}-05-01/{year}-10-31", f"{year}-01-01/{year}-12-31"):
        search = client.search(
            collections=[SENTINEL_COLLECTION],
            bbox=list(aoi.bbox),
            datetime=window,
            query={"eo:cloud_cover": {"lt": 25}},
            max_items=40,
        )
        candidates = list(search.items())
        # Reject partial-swath corner tiles that don't actually cover >=90% of our AOI
        full_cov = []
        for it in candidates:
            if not it.geometry:
                continue
            try:
                cov = shapely_shape(it.geometry).intersection(aoi_poly).area / max(aoi_poly.area, 1e-9)
            except Exception:
                cov = 0.0
            nodata_pct = float(it.properties.get("s2:nodata_pixel_percentage", 0.0))
            if cov >= 0.90 and nodata_pct < 35.0:
                full_cov.append(it)
        items = full_cov if full_cov else candidates
        if items:
            break

    if not items:
        raise RuntimeError(f"No low-cloud Sentinel-2 scenes found for {aoi.name} in {year}.")

    items.sort(key=lambda it: float(it.properties.get("eo:cloud_cover", 100.0)))
    chosen = []
    seen_dates: set[str] = set()
    for it in items:
        d = (it.datetime.strftime("%Y-%m-%d") if it.datetime else str(it.id))[:10]
        if d not in seen_dates and all(b in it.assets for b in BAND_KEYS):
            chosen.append(it)
            seen_dates.add(d)
        if len(chosen) >= max_scenes + 2:
            break

    dst_crs, dst_transform, height, width = build_metric_grid(aoi.bbox, pixel_size_m=pixel_size_m)
    stacks: dict[str, list[np.ndarray]] = {k: [] for k in BAND_KEYS}
    dates: list[str] = []
    clouds: list[float] = []

    for item in chosen:
        if len(dates) >= max_scenes:
            break

        scl_mask = None
        if "scl" in item.assets:
            scl = _read_cog_window(
                item.assets["scl"].href, dst_crs, dst_transform, height, width, resampling=Resampling.nearest
            )
            scl_mask = np.isin(np.nan_to_num(scl, nan=0).astype(np.int32), CLOUD_MASK_SCL)
            if (1.0 - float(np.mean(scl_mask))) < 0.55:
                continue

        scene_bands: dict[str, np.ndarray] = {}
        valid_scene = True
        for band in BAND_KEYS:
            arr = _read_cog_window(item.assets[band].href, dst_crs, dst_transform, height, width)
            arr = np.clip(arr / 10000.0, 0.0, 1.0)
            if scl_mask is not None:
                arr = np.where(scl_mask, np.nan, arr)
            if float(np.mean(np.isfinite(arr))) < 0.55:
                valid_scene = False
                break
            scene_bands[band] = arr

        if not valid_scene:
            continue

        for band in BAND_KEYS:
            stacks[band].append(scene_bands[band])
        dates.append(item.datetime.strftime("%Y-%m-%d") if item.datetime else item.id)
        clouds.append(float(item.properties.get("eo:cloud_cover", 0.0)))

    if not dates:
        raise RuntimeError(f"All candidate Sentinel-2 scenes for {aoi.name} ({year}) were cloudy or partial.")

    composite: dict[str, np.ndarray] = {}
    for band in BAND_KEYS:
        with np.errstate(all="ignore"):
            med = np.nanmedian(np.stack(stacks[band], axis=0), axis=0)
        fill = float(np.nanmedian(med)) if np.isfinite(med).any() else 0.1
        composite[band] = np.nan_to_num(med, nan=fill).astype(np.float32)

    actual_pixel_m = abs(float(dst_transform.a))
    if use_cache:
        np.savez_compressed(
            cache_file,
            year=year,
            bbox=np.array(aoi.bbox, dtype=np.float64),
            pixel_size_m=actual_pixel_m,
            scene_dates=np.array(dates, dtype=object),
            cloud_cover_avg=float(np.mean(clouds)),
            **composite,
        )

    return SatelliteSnapshot(
        year=year,
        bands=composite,
        bbox=aoi.bbox,
        pixel_size_m=actual_pixel_m,
        scene_dates=dates,
        cloud_cover_avg=round(float(np.mean(clouds)), 2),
        source="Sentinel-2 L2A (Element84 AWS STAC)",
    )


def generate_synthetic_pair(
    aoi: AreaOfInterest,
    historic_year: int = 2018,
    current_year: int = 2025,
    size: int = 200,
) -> tuple[SatelliteSnapshot, SatelliteSnapshot]:
    """Generate a deterministic synthetic Sentinel-2 pair for fast offline unit tests."""
    seed = int(hashlib.md5(f"{aoi.key}_{historic_year}_{current_year}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size

    signatures = {
        0: np.array([0.055, 0.065, 0.045, 0.025, 0.018], dtype=np.float32),  # Water
        1: np.array([0.028, 0.058, 0.032, 0.365, 0.115], dtype=np.float32),  # Tree Canopy
        2: np.array([0.062, 0.098, 0.095, 0.235, 0.190], dtype=np.float32),  # Rural / Paddock
        3: np.array([0.145, 0.175, 0.215, 0.235, 0.335], dtype=np.float32),  # Cleared / Construction
        4: np.array([0.115, 0.125, 0.132, 0.155, 0.245], dtype=np.float32),  # Urban / Built-Up
    }

    def paint(lc: np.ndarray) -> dict[str, np.ndarray]:
        out = {b: np.zeros((size, size), dtype=np.float32) for b in BAND_KEYS}
        for cls_id, sig in signatures.items():
            mask = lc == cls_id
            if not np.any(mask):
                continue
            for idx, bname in enumerate(BAND_KEYS):
                noise = rng.normal(0.0, 0.008, size=(size, size)).astype(np.float32)
                out[bname][mask] = np.clip(sig[idx] + noise[mask], 0.005, 0.95)
        return out

    lc_t1 = np.full((size, size), 2, dtype=np.int32)
    creek = np.abs((yy - 0.55) + 0.10 * np.sin(xx * 5.0)) < 0.025
    lc_t1[creek] = 0
    lc_t1[((xx - 0.22) ** 2 + (yy - 0.24) ** 2) < 0.020] = 1
    lc_t1[(((xx - 0.54) ** 2 / 0.045 + (yy - 0.52) ** 2 / 0.038) < 1.0) & (~creek)] = 4

    lc_t2 = lc_t1.copy()
    lc_t2[(((xx - 0.44) ** 2 / 0.020 + (yy - 0.20) ** 2 / 0.010) < 1.0) & (lc_t1 != 0)] = 4
    lc_t2[(((xx - 0.30) ** 2 + (yy - 0.74) ** 2) < 0.006) & (lc_t1 != 0)] = 3

    pixel_m = round((aoi.radius_km * 2000.0) / size, 2)
    return (
        SatelliteSnapshot(historic_year, paint(lc_t1), aoi.bbox, pixel_m, [f"{historic_year}-07-15 (synthetic)"], 0.0, "Synthetic Test Pair"),
        SatelliteSnapshot(current_year, paint(lc_t2), aoi.bbox, pixel_m, [f"{current_year}-07-18 (synthetic)"], 0.0, "Synthetic Test Pair"),
    )
