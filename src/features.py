"""Step 3: 20-feature spectral and multi-scale spatial texture engineering."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

from src.satellite import BAND_KEYS

FEATURE_NAMES: list[str] = [
    # 5 Surface Reflectance Bands
    "blue",
    "green",
    "red",
    "nir",
    "swir16",
    # 6 Spectral Indices
    "ndvi",
    "ndbi",
    "bsi",
    "mndwi",
    "savi",
    "ibi",
    # 3x3 Local Mean Context (60m window)
    "ndvi_mean_3x3",
    "ndbi_mean_3x3",
    "bsi_mean_3x3",
    # 7x7 Urban-Block Context (140m window)
    "ndvi_mean_7x7",
    "ndbi_mean_7x7",
    # Multi-scale Spatial Texture (local std dev: suburbs have high roof/road texture)
    "red_std_3x3",
    "nir_std_3x3",
    "ndbi_std_5x5",
    # Hue / Soil-vs-Roof Contrast
    "red_minus_blue",
]


def _local_std(arr: np.ndarray, size: int) -> np.ndarray:
    mean = uniform_filter(arr, size=size)
    mean_sq = uniform_filter(arr * arr, size=size)
    return np.sqrt(np.maximum(mean_sq - mean * mean, 0.0)).astype(np.float32)


def compute_spectral_indices(bands: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute core and advanced urban/vegetation remote-sensing indices."""
    eps = 1e-6
    blue = bands["blue"].astype(np.float32)
    green = bands["green"].astype(np.float32)
    red = bands["red"].astype(np.float32)
    nir = bands["nir"].astype(np.float32)
    swir = bands["swir16"].astype(np.float32)

    ndvi = np.clip((nir - red) / (nir + red + eps), -1.0, 1.0)
    ndbi = np.clip((swir - nir) / (swir + nir + eps), -1.0, 1.0)
    bsi = np.clip(((swir + red) - (nir + blue)) / ((swir + red) + (nir + blue) + eps), -1.0, 1.0)
    mndwi = np.clip((green - swir) / (green + swir + eps), -1.0, 1.0)
    savi = np.clip(1.5 * (nir - red) / (nir + red + 0.5 + eps), -1.5, 1.5)

    denom_ibi = ndbi + ((savi + mndwi) / 2.0)
    ibi = np.clip(
        (ndbi - ((savi + mndwi) / 2.0)) / np.where(np.abs(denom_ibi) < 0.05, 0.05, denom_ibi),
        -2.0,
        2.0,
    )

    return {
        "ndvi": ndvi.astype(np.float32),
        "ndbi": ndbi.astype(np.float32),
        "bsi": bsi.astype(np.float32),
        "mndwi": mndwi.astype(np.float32),
        "savi": savi.astype(np.float32),
        "ibi": ibi.astype(np.float32),
    }


def extract_feature_cube(
    bands: dict[str, np.ndarray],
    indices: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Build a 20-channel (H, W, 20) spectral + multi-scale spatial texture tensor."""
    if indices is None:
        indices = compute_spectral_indices(bands)

    red = bands["red"].astype(np.float32)
    blue = bands["blue"].astype(np.float32)
    nir = bands["nir"].astype(np.float32)

    feats = [bands[k].astype(np.float32) for k in BAND_KEYS] + [
        indices["ndvi"],
        indices["ndbi"],
        indices["bsi"],
        indices["mndwi"],
        indices["savi"],
        indices["ibi"],
        uniform_filter(indices["ndvi"], size=3),
        uniform_filter(indices["ndbi"], size=3),
        uniform_filter(indices["bsi"], size=3),
        uniform_filter(indices["ndvi"], size=7),
        uniform_filter(indices["ndbi"], size=7),
        _local_std(red, size=3),
        _local_std(nir, size=3),
        _local_std(indices["ndbi"], size=5),
        (red - blue).astype(np.float32),
    ]
    return np.stack(feats, axis=-1).astype(np.float32)
