"""Step 5: End-to-end ML land-cover change detection, infill/greenfield & DBSCAN hotspots."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, binary_opening
from shapely.geometry import MultiPoint, mapping
from sklearn.cluster import DBSCAN

from src.features import compute_spectral_indices, extract_feature_cube
from src.ml_benchmark import (
    MLBenchmarkReport,
    predict_with_uncertainty,
    run_landcover_benchmark,
)
from src.satellite import BAND_KEYS, SatelliteSnapshot
from src.sprawl_forecast import SprawlForecastResult, train_and_forecast_sprawl

LANDCOVER_CLASSES: dict[int, str] = {
    0: "Water",
    1: "Tree Canopy / Bushland",
    2: "Grassland / Paddock / Rural",
    3: "Active Construction / Cleared",
    4: "Urban / Built-Up",
}

LANDCOVER_COLORS: dict[int, tuple[int, int, int, int]] = {
    0: (33, 113, 181, 200),
    1: (35, 139, 69, 200),
    2: (186, 228, 179, 175),
    3: (241, 163, 64, 225),
    4: (178, 24, 43, 210),
}

CHANGE_CLASSES: dict[int, str] = {
    0: "No Major Change",
    1: "New Urban Sprawl / Built-Up",
    2: "Active Construction / Land Clearing",
    3: "Vegetation / Canopy Loss",
    4: "New Green Space / Regrowth",
}

CHANGE_COLORS: dict[int, tuple[int, int, int, int]] = {
    0: (0, 0, 0, 0),
    1: (227, 26, 28, 225),
    2: (255, 140, 0, 225),
    3: (152, 78, 163, 200),
    4: (44, 162, 95, 210),
}


@dataclass
class ChangeHotspot:
    hotspot_id: int
    change_type: str
    area_ha: float
    center_lat: float
    center_lon: float
    sector: str
    dominant_from: str
    dominant_to: str
    geojson_geometry: dict[str, Any]


@dataclass
class ChangeAnalysisResult:
    historic_year: int
    current_year: int
    bbox: tuple[float, float, float, float]
    pixel_size_m: float
    pixel_area_ha: float
    total_area_ha: float
    lc_t1: np.ndarray
    lc_t2: np.ndarray
    change_map: np.ndarray
    ndvi_t1: np.ndarray
    ndvi_t2: np.ndarray
    ndbi_t1: np.ndarray
    ndbi_t2: np.ndarray
    cva_magnitude: np.ndarray
    uncertainty_t2: np.ndarray
    landcover_area_ha_t1: dict[str, float]
    landcover_area_ha_t2: dict[str, float]
    change_area_ha: dict[str, float]
    transition_matrix_ha: pd.DataFrame
    new_urban_ha: float
    active_construction_ha: float
    canopy_loss_ha: float
    canopy_gain_ha: float
    net_canopy_change_ha: float
    infill_urban_ha: float
    greenfield_sprawl_ha: float
    greenfield_share_pct: float
    mean_ndvi_delta: float
    best_model_name: str
    spatial_cv_accuracy: float
    spatial_cv_macro_f1: float
    mean_uncertainty: float
    feature_importances: dict[str, float]
    benchmark: MLBenchmarkReport
    forecast: SprawlForecastResult | None = None
    hotspots: list[ChangeHotspot] = field(default_factory=list)

    def hotspots_geojson(self) -> dict[str, Any]:
        return {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": h.geojson_geometry,
                    "properties": {
                        "hotspot_id": h.hotspot_id,
                        "change_type": h.change_type,
                        "area_ha": h.area_ha,
                        "sector": h.sector,
                        "transition": f"{h.dominant_from} -> {h.dominant_to}",
                        "center_lat": h.center_lat,
                        "center_lon": h.center_lon,
                    },
                }
                for h in self.hotspots
            ],
        }


def _generate_spectral_anchors(bands: dict[str, np.ndarray], indices: dict[str, np.ndarray]) -> np.ndarray:
    ndvi, ndbi, bsi, mndwi = indices["ndvi"], indices["ndbi"], indices["bsi"], indices["mndwi"]
    red, swir, nir = bands["red"], bands["swir16"], bands["nir"]

    labels = np.full(ndvi.shape, -1, dtype=np.int32)
    water = (mndwi > 0.12) & (nir < 0.12)
    labels[water] = 0

    canopy = (~water) & (ndvi > 0.64) & (ndbi < -0.18) & (bands["green"] < 0.085)
    labels[canopy] = 1

    rural = (~water) & (~canopy) & (ndvi > 0.25) & (ndbi < 0.02) & (bsi < 0.12)
    labels[rural] = 2

    construction = (
        (~water)
        & (bsi > 0.15)
        & (red > 0.145)
        & (swir > 0.25)
        & ((red - bands["blue"]) > 0.045)
        & (ndvi < 0.24)
    )
    labels[construction] = 3

    urban = (
        (~water)
        & (~construction)
        & (ndbi > 0.005)
        & (ndvi < 0.23)
        & (np.abs(red - bands["blue"]) <= 0.055)
    )
    labels[urban] = 4
    return labels


def _sector_label(lat: float, lon: float, center_lat: float, center_lon: float, span_lat: float, span_lon: float) -> str:
    dy = (lat - center_lat) / max(span_lat, 1e-6)
    dx = (lon - center_lon) / max(span_lon, 1e-6)
    ns = "North" if dy > 0.12 else ("South" if dy < -0.12 else "")
    ew = "East" if dx > 0.12 else ("West" if dx < -0.12 else "")
    return f"{ns}-{ew}" if (ns and ew) else (ns or ew or "Central")


def _detect_hotspots(
    change_map: np.ndarray,
    lc_t1: np.ndarray,
    lc_t2: np.ndarray,
    bbox: tuple[float, float, float, float],
    pixel_size_m: float,
    pixel_area_ha: float,
    min_hotspot_ha: float = 0.5,
) -> list[ChangeHotspot]:
    h, w = change_map.shape
    west, south, east, north = bbox
    center_lat, center_lon = (south + north) / 2.0, (west + east) / 2.0
    span_lat, span_lon = north - south, east - west

    ys, xs = np.where(np.isin(change_map, [1, 2]))
    if ys.size < 10:
        return []

    coords_m = np.column_stack([xs * pixel_size_m, ys * pixel_size_m])
    eps_m = max(pixel_size_m * 3.5, 80.0)
    min_samples = max(6, int(round(min_hotspot_ha / max(pixel_area_ha, 1e-4) * 0.35)))
    labels = DBSCAN(eps=eps_m, min_samples=min_samples).fit_predict(coords_m)

    hotspots: list[ChangeHotspot] = []
    for cid in sorted(set(labels)):
        if cid == -1:
            continue
        idx = labels == cid
        c_ys, c_xs = ys[idx], xs[idx]
        area_ha = round(float(c_ys.size * pixel_area_ha), 2)
        if area_ha < min_hotspot_ha:
            continue

        lons = west + ((c_xs + 0.5) / w) * span_lon
        lats = north - ((c_ys + 0.5) / h) * span_lat
        c_lon, c_lat = round(float(np.mean(lons)), 5), round(float(np.mean(lats)), 5)
        geom = MultiPoint(list(zip(lons.tolist(), lats.tolist()))).convex_hull.buffer(0.00018)

        dom_change = int(np.bincount(change_map[c_ys, c_xs]).argmax())
        dom_from = int(np.bincount(lc_t1[c_ys, c_xs]).argmax())
        dom_to = int(np.bincount(lc_t2[c_ys, c_xs]).argmax())

        hotspots.append(
            ChangeHotspot(
                hotspot_id=0,
                change_type=CHANGE_CLASSES[dom_change],
                area_ha=area_ha,
                center_lat=c_lat,
                center_lon=c_lon,
                sector=_sector_label(c_lat, c_lon, center_lat, center_lon, span_lat, span_lon),
                dominant_from=LANDCOVER_CLASSES[dom_from],
                dominant_to=LANDCOVER_CLASSES[dom_to],
                geojson_geometry=mapping(geom),
            )
        )

    hotspots.sort(key=lambda item: item.area_ha, reverse=True)
    for i, hs in enumerate(hotspots, start=1):
        hs.hotspot_id = i
    return hotspots[:15]


def analyze_urban_change(
    snap_t1: SatelliteSnapshot,
    snap_t2: SatelliteSnapshot,
    sensitivity: float = 1.0,
    run_full_benchmark: bool = True,
    run_forecast: bool = True,
) -> ChangeAnalysisResult:
    if snap_t1.shape != snap_t2.shape:
        raise ValueError(f"Snapshot shapes do not match: {snap_t1.shape} vs {snap_t2.shape}")

    h, w = snap_t1.shape
    pixel_size_m = snap_t2.pixel_size_m
    pixel_area_ha = (pixel_size_m * pixel_size_m) / 10000.0
    total_area_ha = round(float(h * w * pixel_area_ha), 2)

    idx_t1 = compute_spectral_indices(snap_t1.bands)
    idx_t2 = compute_spectral_indices(snap_t2.bands)
    feats_t1 = extract_feature_cube(snap_t1.bands, idx_t1)
    feats_t2 = extract_feature_cube(snap_t2.bands, idx_t2)

    anchors_t1 = _generate_spectral_anchors(snap_t1.bands, idx_t1)
    anchors_t2 = _generate_spectral_anchors(snap_t2.bands, idx_t2)

    benchmark = run_landcover_benchmark(
        feats_t1, anchors_t1, feats_t2, anchors_t2, LANDCOVER_CLASSES, run_all_models=run_full_benchmark
    )

    lc_t1, _ = predict_with_uncertainty(benchmark.best_estimator, feats_t1)
    lc_t2, unc_t2 = predict_with_uncertainty(benchmark.best_estimator, feats_t2)

    sq_diff = np.zeros((h, w), dtype=np.float32)
    for b in BAND_KEYS:
        sq_diff += (snap_t2.bands[b] - snap_t1.bands[b]) ** 2
    cva = np.sqrt(sq_diff)

    delta_ndvi = idx_t2["ndvi"] - idx_t1["ndvi"]
    delta_ndbi = idx_t2["ndbi"] - idx_t1["ndbi"]
    delta_bsi = idx_t2["bsi"] - idx_t1["bsi"]
    cva_thresh = max(0.03, 0.065 / max(sensitivity, 0.4))

    change_map = np.zeros((h, w), dtype=np.int32)
    new_urban = binary_opening(
        np.isin(lc_t1, [1, 2, 3]) & (lc_t2 == 4) & ((cva >= cva_thresh) | (lc_t1 == 3) | (delta_ndbi > 0.06)),
        structure=np.ones((2, 2)),
    )
    change_map[new_urban] = 1

    new_const = binary_opening(
        np.isin(lc_t1, [1, 2]) & (lc_t2 == 3) & (delta_bsi > 0.04 / max(sensitivity, 0.4)) & (cva >= cva_thresh * 0.85),
        structure=np.ones((2, 2)),
    )
    change_map[(change_map == 0) & new_const] = 2

    veg_loss = binary_opening((lc_t1 == 1) & (lc_t2 == 2) & (delta_ndvi < -0.14 / max(sensitivity, 0.4)), structure=np.ones((2, 2)))
    change_map[(change_map == 0) & veg_loss] = 3

    veg_gain = binary_opening(np.isin(lc_t1, [2, 3, 4]) & (lc_t2 == 1) & (delta_ndvi > 0.14 / max(sensitivity, 0.4)), structure=np.ones((2, 2)))
    change_map[(change_map == 0) & veg_gain] = 4

    lc_area_t1 = {name: round(float(np.sum(lc_t1 == c) * pixel_area_ha), 2) for c, name in LANDCOVER_CLASSES.items()}
    lc_area_t2 = {name: round(float(np.sum(lc_t2 == c) * pixel_area_ha), 2) for c, name in LANDCOVER_CLASSES.items()}
    change_area = {name: round(float(np.sum(change_map == c) * pixel_area_ha), 2) for c, name in CHANGE_CLASSES.items()}

    class_labels = [LANDCOVER_CLASSES[i] for i in range(5)]
    trans = np.array(
        [[round(float(np.sum((lc_t1 == r) & (lc_t2 == c)) * pixel_area_ha), 2) for c in range(5)] for r in range(5)],
        dtype=np.float64,
    )
    transition_df = pd.DataFrame(trans, index=class_labels, columns=class_labels)

    buffer_px = max(2, int(round(120.0 / max(pixel_size_m, 1.0))))
    historic_urban_env = binary_dilation(lc_t1 == 4, iterations=buffer_px)
    infill_ha = round(float(np.sum((change_map == 1) & historic_urban_env) * pixel_area_ha), 2)
    greenfield_ha = round(float(np.sum((change_map == 1) & (~historic_urban_env)) * pixel_area_ha), 2)
    new_urban_ha = change_area[CHANGE_CLASSES[1]]
    active_const_ha = change_area[CHANGE_CLASSES[2]]
    greenfield_share = round((greenfield_ha / new_urban_ha) * 100.0, 1) if new_urban_ha > 0 else 0.0

    canopy_loss_total = round(float(np.sum((lc_t1 == 1) & (lc_t2 != 1)) * pixel_area_ha), 2)
    canopy_gain_total = round(float(np.sum((lc_t1 != 1) & (lc_t2 == 1)) * pixel_area_ha), 2)
    net_canopy_ha = round(lc_area_t2[LANDCOVER_CLASSES[1]] - lc_area_t1[LANDCOVER_CLASSES[1]], 2)

    hotspots = _detect_hotspots(change_map, lc_t1, lc_t2, snap_t2.bbox, pixel_size_m, pixel_area_ha)

    forecast_result = (
        train_and_forecast_sprawl(
            lc_t1, lc_t2, change_map,
            idx_t1["ndvi"], idx_t1["ndbi"], idx_t1["bsi"], snap_t1.bands["red"],
            idx_t2["ndvi"], idx_t2["ndbi"], idx_t2["bsi"], snap_t2.bands["red"],
            snap_t2.bbox, pixel_size_m, snap_t1.year, snap_t2.year,
        )
        if run_forecast
        else None
    )

    return ChangeAnalysisResult(
        historic_year=snap_t1.year,
        current_year=snap_t2.year,
        bbox=snap_t2.bbox,
        pixel_size_m=pixel_size_m,
        pixel_area_ha=pixel_area_ha,
        total_area_ha=total_area_ha,
        lc_t1=lc_t1,
        lc_t2=lc_t2,
        change_map=change_map,
        ndvi_t1=idx_t1["ndvi"],
        ndvi_t2=idx_t2["ndvi"],
        ndbi_t1=idx_t1["ndbi"],
        ndbi_t2=idx_t2["ndbi"],
        cva_magnitude=cva,
        uncertainty_t2=unc_t2,
        landcover_area_ha_t1=lc_area_t1,
        landcover_area_ha_t2=lc_area_t2,
        change_area_ha=change_area,
        transition_matrix_ha=transition_df,
        new_urban_ha=new_urban_ha,
        active_construction_ha=active_const_ha,
        canopy_loss_ha=canopy_loss_total,
        canopy_gain_ha=canopy_gain_total,
        net_canopy_change_ha=net_canopy_ha,
        infill_urban_ha=infill_ha,
        greenfield_sprawl_ha=greenfield_ha,
        greenfield_share_pct=greenfield_share,
        mean_ndvi_delta=round(float(np.nanmean(delta_ndvi)), 4),
        best_model_name=benchmark.best_model_name,
        spatial_cv_accuracy=benchmark.spatial_cv_accuracy,
        spatial_cv_macro_f1=benchmark.spatial_cv_macro_f1,
        mean_uncertainty=round(float(np.mean(unc_t2)), 4),
        feature_importances=benchmark.permutation_importances,
        benchmark=benchmark,
        forecast=forecast_result,
        hotspots=hotspots,
    )


def render_class_overlay_rgba(class_map: np.ndarray, palette: dict[int, tuple[int, int, int, int]]) -> np.ndarray:
    h, w = class_map.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    for cls_id, color in palette.items():
        mask = class_map == cls_id
        if np.any(mask):
            rgba[mask] = color
    return rgba


def render_uncertainty_rgba(uncertainty: np.ndarray) -> np.ndarray:
    h, w = uncertainty.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    mask = uncertainty >= 0.25
    if not np.any(mask):
        return rgba
    norm = np.clip((uncertainty[mask] - 0.25) / 0.75, 0.0, 1.0)
    rgba[mask, 0] = (180 + 75 * norm).astype(np.uint8)
    rgba[mask, 1] = (60 * (1.0 - norm)).astype(np.uint8)
    rgba[mask, 2] = (200 + 55 * norm).astype(np.uint8)
    rgba[mask, 3] = (90 + 145 * norm).astype(np.uint8)
    return rgba
