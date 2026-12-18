"""End-to-end tests for Steps 3–6: features, 4-model Spatial-CV, 2032 forecast & reports."""

from __future__ import annotations

import json

import numpy as np

from src.change_detection import (
    CHANGE_COLORS,
    analyze_urban_change,
    render_class_overlay_rgba,
    render_uncertainty_rgba,
)
from src.corridors import get_corridor
from src.features import FEATURE_NAMES, compute_spectral_indices, extract_feature_cube
from src.osm import generate_demo_osm_context
from src.report import (
    build_city_comparison_df,
    build_markdown_report,
    export_summary_json,
    hotspots_dataframe,
    planning_takeaways,
)
from src.satellite import generate_synthetic_pair
from src.sprawl_forecast import render_risk_overlay_rgba


def test_step3_twenty_spectral_and_texture_features() -> None:
    aoi = get_corridor("mel-west")
    snap_t1, _ = generate_synthetic_pair(aoi, 2018, 2025, size=100)
    idx = compute_spectral_indices(snap_t1.bands)
    for k in ("ndvi", "ndbi", "bsi", "mndwi", "savi", "ibi"):
        assert k in idx and idx[k].shape == (100, 100)
    cube = extract_feature_cube(snap_t1.bands, idx)
    assert cube.shape == (100, 100, 20)
    assert len(FEATURE_NAMES) == 20
    assert np.isfinite(cube).all()


def test_steps4_and_5_four_model_benchmark_and_forecast() -> None:
    aoi = get_corridor("mel-west")
    snap_t1, snap_t2 = generate_synthetic_pair(aoi, 2018, 2025, size=150)
    res = analyze_urban_change(snap_t1, snap_t2, run_full_benchmark=True, run_forecast=True)

    assert len(res.benchmark.rows) == 4
    assert {r.model_name for r in res.benchmark.rows} == {
        "LogisticRegression", "RandomForest", "HistGradientBoosting", "MLPNeuralNet"
    }
    assert res.spatial_cv_macro_f1 >= 0.80
    assert res.uncertainty_t2.shape == (150, 150)
    assert render_uncertainty_rgba(res.uncertainty_t2).shape == (150, 150, 4)
    assert res.new_urban_ha > 30.0
    assert len(res.hotspots) >= 1

    fc = res.forecast
    assert fc is not None
    assert len(fc.model_scores) == 3
    assert fc.spatial_roc_auc >= 0.60
    assert render_risk_overlay_rgba(fc.risk_probability_map).shape == (150, 150, 4)


def test_step6_postcode_reports_and_city_comparison() -> None:
    mel = get_corridor("mel-west")
    syd = get_corridor("syd-northwest")
    m_t1, m_t2 = generate_synthetic_pair(mel, 2018, 2025, size=120)
    s_t1, s_t2 = generate_synthetic_pair(syd, 2018, 2025, size=120)

    m_res = analyze_urban_change(m_t1, m_t2, run_full_benchmark=False, run_forecast=True)
    s_res = analyze_urban_change(s_t1, s_t2, run_full_benchmark=False, run_forecast=True)
    m_osm, s_osm = generate_demo_osm_context(mel), generate_demo_osm_context(syd)

    cmp_df = build_city_comparison_df([(mel, m_res, m_osm), (syd, s_res, s_osm)])
    assert list(cmp_df["Postcode"]) == ["3029", "2765"]
    assert "Multi-Model Benchmark" in build_markdown_report(mel, m_t1, m_t2, m_res, m_osm)
    assert json.loads(export_summary_json(syd, s_res, s_osm))["area"]["postcode"] == "2765"
    assert len(planning_takeaways(mel, m_res, m_osm)) >= 4
    assert not hotspots_dataframe(m_res).empty
    assert render_class_overlay_rgba(m_res.change_map, CHANGE_COLORS).shape == (120, 120, 4)
