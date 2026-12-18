"""Step 5: Predictive 2025 -> 2032 Urban Sprawl Risk Forecasting Model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, uniform_filter
from shapely.geometry import MultiPoint, mapping
from sklearn.base import clone
from sklearn.cluster import DBSCAN
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SPRAWL_FEATURE_NAMES: list[str] = [
    "dist_to_urban_m",
    "dist_to_construction_m",
    "dist_to_water_m",
    "urban_density_150m",
    "urban_density_400m",
    "urban_density_900m",
    "construction_density_400m",
    "canopy_density_300m",
    "ndvi",
    "ndbi",
    "bsi",
    "red_texture_3x3",
    "is_cleared_earthworks",
]


@dataclass
class FutureSprawlZone:
    zone_id: int
    sector: str
    area_ha: float
    mean_risk_prob: float
    max_risk_prob: float
    center_lat: float
    center_lon: float
    geojson_geometry: dict[str, Any]


@dataclass
class ForecastModelScore:
    model_name: str
    spatial_roc_auc: float
    spatial_pr_auc: float
    brier_score: float


@dataclass
class SprawlForecastResult:
    trained_from_year: int
    trained_to_year: int
    forecast_horizon_year: int
    best_model_name: str
    model_scores: list[ForecastModelScore]
    spatial_roc_auc: float
    spatial_pr_auc: float
    brier_score: float
    baseline_urbanization_rate: float
    roc_fpr: list[float]
    roc_tpr: list[float]
    pr_recall: list[float]
    pr_precision: list[float]
    risk_probability_map: np.ndarray
    high_risk_area_ha: float
    moderate_risk_area_ha: float
    feature_correlations: dict[str, float]
    priority_zones: list[FutureSprawlZone] = field(default_factory=list)

    def scores_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Model": s.model_name,
                    "Spatial-CV ROC-AUC": round(s.spatial_roc_auc, 4),
                    "Spatial-CV PR-AUC": round(s.spatial_pr_auc, 4),
                    "Brier Score (lower=better)": round(s.brier_score, 4),
                }
                for s in self.model_scores
            ]
        )

    def zones_dataframe(self) -> pd.DataFrame:
        if not self.priority_zones:
            return pd.DataFrame(
                columns=["Zone #", "Sector", "Area (ha)", "Mean Risk (%)", "Peak Risk (%)", "Latitude", "Longitude"]
            )
        return pd.DataFrame(
            [
                {
                    "Zone #": z.zone_id,
                    "Sector": z.sector,
                    "Area (ha)": z.area_ha,
                    "Mean Risk (%)": round(z.mean_risk_prob * 100.0, 1),
                    "Peak Risk (%)": round(z.max_risk_prob * 100.0, 1),
                    "Latitude": z.center_lat,
                    "Longitude": z.center_lon,
                }
                for z in self.priority_zones
            ]
        )

    def zones_geojson(self) -> dict[str, Any]:
        return {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": z.geojson_geometry,
                    "properties": {
                        "zone_id": z.zone_id,
                        "sector": z.sector,
                        "area_ha": z.area_ha,
                        "mean_risk_prob": round(z.mean_risk_prob, 3),
                        "max_risk_prob": round(z.max_risk_prob, 3),
                        "forecast_year": self.forecast_horizon_year,
                    },
                }
                for z in self.priority_zones
            ],
        }


def _kernel_px(radius_m: float, pixel_size_m: float) -> int:
    px = max(3, int(round((2.0 * radius_m) / max(pixel_size_m, 1.0))))
    return px if px % 2 == 1 else px + 1


def _build_sprawl_drivers(
    lc: np.ndarray,
    ndvi: np.ndarray,
    ndbi: np.ndarray,
    bsi: np.ndarray,
    red_band: np.ndarray,
    pixel_size_m: float,
) -> np.ndarray:
    urban_bin = (lc == 4).astype(np.float32)
    const_bin = (lc == 3).astype(np.float32)
    water_bin = (lc == 0).astype(np.float32)
    canopy_bin = (lc == 1).astype(np.float32)

    dist_urban = (
        np.minimum(distance_transform_edt(urban_bin == 0) * pixel_size_m, 5000.0)
        if np.any(urban_bin > 0)
        else np.full(lc.shape, 5000.0, dtype=np.float32)
    )
    dist_const = (
        np.minimum(distance_transform_edt(const_bin == 0) * pixel_size_m, 5000.0)
        if np.any(const_bin > 0)
        else np.full(lc.shape, 5000.0, dtype=np.float32)
    )
    dist_water = (
        np.minimum(distance_transform_edt(water_bin == 0) * pixel_size_m, 5000.0)
        if np.any(water_bin > 0)
        else np.full(lc.shape, 5000.0, dtype=np.float32)
    )

    u_150 = uniform_filter(urban_bin, size=_kernel_px(150.0, pixel_size_m))
    u_400 = uniform_filter(urban_bin, size=_kernel_px(400.0, pixel_size_m))
    u_900 = uniform_filter(urban_bin, size=_kernel_px(900.0, pixel_size_m))
    c_400 = uniform_filter(const_bin, size=_kernel_px(400.0, pixel_size_m))
    k_300 = uniform_filter(canopy_bin, size=_kernel_px(300.0, pixel_size_m))

    r_mean = uniform_filter(red_band.astype(np.float32), size=3)
    r_sq = uniform_filter((red_band * red_band).astype(np.float32), size=3)
    r_std = np.sqrt(np.maximum(r_sq - r_mean * r_mean, 0.0))

    return np.stack(
        [
            dist_urban.astype(np.float32),
            dist_const.astype(np.float32),
            dist_water.astype(np.float32),
            u_150.astype(np.float32),
            u_400.astype(np.float32),
            u_900.astype(np.float32),
            c_400.astype(np.float32),
            k_300.astype(np.float32),
            ndvi.astype(np.float32),
            ndbi.astype(np.float32),
            bsi.astype(np.float32),
            r_std.astype(np.float32),
            const_bin.astype(np.float32),
        ],
        axis=-1,
    )


def _sector_label(lat: float, lon: float, center_lat: float, center_lon: float, span_lat: float, span_lon: float) -> str:
    dy = (lat - center_lat) / max(span_lat, 1e-6)
    dx = (lon - center_lon) / max(span_lon, 1e-6)
    ns = "North" if dy > 0.12 else ("South" if dy < -0.12 else "")
    ew = "East" if dx > 0.12 else ("West" if dx < -0.12 else "")
    return f"{ns}-{ew}" if (ns and ew) else (ns or ew or "Central")


def _cluster_future_zones(
    prob_map: np.ndarray,
    bbox: tuple[float, float, float, float],
    pixel_size_m: float,
    pixel_area_ha: float,
    threshold: float = 0.65,
    min_zone_ha: float = 1.0,
) -> list[FutureSprawlZone]:
    h, w = prob_map.shape
    west, south, east, north = bbox
    center_lat, center_lon = (south + north) / 2.0, (west + east) / 2.0
    span_lat, span_lon = north - south, east - west

    mask = np.isfinite(prob_map) & (prob_map >= threshold)
    ys, xs = np.where(mask)
    if ys.size < 12:
        return []

    coords_m = np.column_stack([xs * pixel_size_m, ys * pixel_size_m])
    eps_m = max(pixel_size_m * 3.5, 90.0)
    min_samples = max(6, int(round(min_zone_ha / max(pixel_area_ha, 1e-4) * 0.35)))
    labels = DBSCAN(eps=eps_m, min_samples=min_samples).fit_predict(coords_m)

    zones: list[FutureSprawlZone] = []
    for cid in sorted(set(labels)):
        if cid == -1:
            continue
        idx = labels == cid
        c_ys, c_xs = ys[idx], xs[idx]
        area_ha = round(float(c_ys.size * pixel_area_ha), 2)
        if area_ha < min_zone_ha:
            continue

        lons = west + ((c_xs + 0.5) / w) * span_lon
        lats = north - ((c_ys + 0.5) / h) * span_lat
        c_lon, c_lat = round(float(np.mean(lons)), 5), round(float(np.mean(lats)), 5)
        probs = prob_map[c_ys, c_xs]
        geom = MultiPoint(list(zip(lons.tolist(), lats.tolist()))).convex_hull.buffer(0.00018)

        zones.append(
            FutureSprawlZone(
                zone_id=0,
                sector=_sector_label(c_lat, c_lon, center_lat, center_lon, span_lat, span_lon),
                area_ha=area_ha,
                mean_risk_prob=round(float(np.mean(probs)), 4),
                max_risk_prob=round(float(np.max(probs)), 4),
                center_lat=c_lat,
                center_lon=c_lon,
                geojson_geometry=mapping(geom),
            )
        )

    zones.sort(key=lambda z: (z.area_ha * z.mean_risk_prob), reverse=True)
    for i, z in enumerate(zones, start=1):
        z.zone_id = i
    return zones[:12]


def train_and_forecast_sprawl(
    lc_t1: np.ndarray,
    lc_t2: np.ndarray,
    change_map: np.ndarray,
    ndvi_t1: np.ndarray,
    ndbi_t1: np.ndarray,
    bsi_t1: np.ndarray,
    red_t1: np.ndarray,
    ndvi_t2: np.ndarray,
    ndbi_t2: np.ndarray,
    bsi_t2: np.ndarray,
    red_t2: np.ndarray,
    bbox: tuple[float, float, float, float],
    pixel_size_m: float,
    historic_year: int,
    current_year: int,
    random_state: int = 42,
) -> SprawlForecastResult:
    h, w = lc_t1.shape
    pixel_area_ha = (pixel_size_m * pixel_size_m) / 10000.0
    horizon_year = current_year + max(5, current_year - historic_year)

    drivers_t1 = _build_sprawl_drivers(lc_t1, ndvi_t1, ndbi_t1, bsi_t1, red_t1, pixel_size_m)
    drivers_t2 = _build_sprawl_drivers(lc_t2, ndvi_t2, ndbi_t2, bsi_t2, red_t2, pixel_size_m)

    cand_mask_t1 = np.isin(lc_t1, [1, 2, 3])
    y_full = (change_map == 1).astype(np.int32)

    r_block = np.minimum((np.arange(h) * 4) // max(h, 1), 3)
    c_block = np.minimum((np.arange(w) * 4) // max(w, 1), 3)
    blocks_2d = (r_block[:, None] * 4 + c_block[None, :]).astype(np.int32)

    cand_ys, cand_xs = np.where(cand_mask_t1)
    y_cand = y_full[cand_ys, cand_xs]
    pos_idx = np.where(y_cand == 1)[0]
    neg_idx = np.where(y_cand == 0)[0]

    if pos_idx.size < 20 or neg_idx.size < 20:
        return SprawlForecastResult(
            trained_from_year=historic_year,
            trained_to_year=current_year,
            forecast_horizon_year=horizon_year,
            best_model_name="Insufficient Positive Transitions",
            model_scores=[],
            spatial_roc_auc=0.5,
            spatial_pr_auc=0.0,
            brier_score=0.25,
            baseline_urbanization_rate=round(float(pos_idx.size / max(y_cand.size, 1)), 4),
            roc_fpr=[0.0, 1.0],
            roc_tpr=[0.0, 1.0],
            pr_recall=[0.0, 1.0],
            pr_precision=[0.0, 0.0],
            risk_probability_map=np.full((h, w), np.nan, dtype=np.float32),
            high_risk_area_ha=0.0,
            moderate_risk_area_ha=0.0,
            feature_correlations={},
            priority_zones=[],
        )

    rng = np.random.default_rng(random_state)
    baseline_rate = float(pos_idx.size / y_cand.size)

    take_pos = min(pos_idx.size, 2500)
    take_neg = min(neg_idx.size, max(take_pos * 3, 4000))
    sel_rel = np.concatenate(
        [rng.choice(pos_idx, size=take_pos, replace=False), rng.choice(neg_idx, size=take_neg, replace=False)]
    )
    sel_ys, sel_xs = cand_ys[sel_rel], cand_xs[sel_rel]

    X = np.nan_to_num(drivers_t1[sel_ys, sel_xs], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    y = y_full[sel_ys, sel_xs]
    groups = blocks_2d[sel_ys, sel_xs]

    models = {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=400, class_weight="balanced", random_state=random_state)),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=120,
            max_depth=12,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=random_state,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=130,
            max_depth=6,
            learning_rate=0.07,
            l2_regularization=2.0,
            class_weight="balanced",
            random_state=random_state,
        ),
    }

    gkf = GroupKFold(n_splits=max(2, min(4, len(np.unique(groups)))))
    splits = list(gkf.split(X, y, groups=groups))

    scores: list[ForecastModelScore] = []
    oof_probs: dict[str, np.ndarray] = {}
    for name, est in models.items():
        probs = np.full(len(y), np.nan, dtype=np.float32)
        for tr_i, va_i in splits:
            if len(np.unique(y[tr_i])) < 2:
                continue
            m = clone(est)
            m.fit(X[tr_i], y[tr_i])
            probs[va_i] = m.predict_proba(X[va_i])[:, 1]
        valid = np.isfinite(probs)
        if np.any(valid) and len(np.unique(y[valid])) == 2:
            auc = float(roc_auc_score(y[valid], probs[valid]))
            pr_auc = float(average_precision_score(y[valid], probs[valid]))
            brier = float(brier_score_loss(y[valid], probs[valid]))
        else:
            auc, pr_auc, brier = 0.5, baseline_rate, 0.25
        scores.append(ForecastModelScore(name, round(auc, 4), round(pr_auc, 4), round(brier, 4)))
        oof_probs[name] = probs

    scores.sort(key=lambda s: (s.spatial_roc_auc, s.spatial_pr_auc), reverse=True)
    best_score = scores[0]
    best_name = best_score.model_name
    best_oof = oof_probs[best_name]
    valid = np.isfinite(best_oof)

    fpr, tpr, _ = roc_curve(y[valid], best_oof[valid])
    prec, rec, _ = precision_recall_curve(y[valid], best_oof[valid])

    def _downsample(arr: np.ndarray, n: int = 80) -> list[float]:
        if len(arr) <= n:
            return [round(float(v), 4) for v in arr]
        idx = np.linspace(0, len(arr) - 1, n).astype(int)
        return [round(float(arr[i]), 4) for i in idx]

    corrs: dict[str, float] = {}
    for i, fname in enumerate(SPRAWL_FEATURE_NAMES):
        col = X[:, i]
        if float(np.std(col)) > 1e-8:
            c = float(np.corrcoef(col, y)[0, 1])
            if np.isfinite(c):
                corrs[fname] = round(c, 4)
    corrs = dict(sorted(corrs.items(), key=lambda kv: abs(kv[1]), reverse=True))

    best_est = clone(models[best_name])
    best_est.fit(X, y)

    prob_map = np.full((h, w), np.nan, dtype=np.float32)
    cand_t2 = np.isin(lc_t2, [1, 2, 3])
    if np.any(cand_t2):
        X_t2 = np.nan_to_num(drivers_t2[cand_t2], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        prob_map[cand_t2] = best_est.predict_proba(X_t2)[:, 1].astype(np.float32)

    high_risk_ha = round(float(np.sum(np.isfinite(prob_map) & (prob_map >= 0.65)) * pixel_area_ha), 2)
    mod_risk_ha = round(
        float(np.sum(np.isfinite(prob_map) & (prob_map >= 0.40) & (prob_map < 0.65)) * pixel_area_ha), 2
    )
    priority_zones = _cluster_future_zones(prob_map, bbox, pixel_size_m, pixel_area_ha)

    return SprawlForecastResult(
        trained_from_year=historic_year,
        trained_to_year=current_year,
        forecast_horizon_year=horizon_year,
        best_model_name=best_name,
        model_scores=scores,
        spatial_roc_auc=best_score.spatial_roc_auc,
        spatial_pr_auc=best_score.spatial_pr_auc,
        brier_score=best_score.brier_score,
        baseline_urbanization_rate=round(baseline_rate, 4),
        roc_fpr=_downsample(fpr),
        roc_tpr=_downsample(tpr),
        pr_recall=_downsample(rec),
        pr_precision=_downsample(prec),
        risk_probability_map=prob_map,
        high_risk_area_ha=high_risk_ha,
        moderate_risk_area_ha=mod_risk_ha,
        feature_correlations=corrs,
        priority_zones=priority_zones,
    )


def render_risk_overlay_rgba(prob_map: np.ndarray, min_prob: float = 0.35) -> np.ndarray:
    """Render a transparent yellow -> orange -> magenta future sprawl probability overlay."""
    h, w = prob_map.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    valid = np.isfinite(prob_map) & (prob_map >= min_prob)
    if not np.any(valid):
        return rgba
    norm = np.clip((prob_map[valid] - min_prob) / max(1.0 - min_prob, 1e-3), 0.0, 1.0)
    rgba[valid, 0] = (255 - 45 * np.maximum(norm - 0.5, 0.0) * 2.0).astype(np.uint8)
    rgba[valid, 1] = (230 * (1.0 - norm)).astype(np.uint8)
    rgba[valid, 2] = (50 * (1.0 - norm) + 90 * np.maximum(norm - 0.5, 0.0) * 2.0).astype(np.uint8)
    rgba[valid, 3] = (120 + 115 * norm).astype(np.uint8)
    return rgba
