"""Report, table & GeoJSON export builders for Melbourne & Sydney sprawl analytics."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from src.change_detection import ChangeAnalysisResult
from src.corridors import AreaOfInterest
from src.osm import OsmContext
from src.satellite import SatelliteSnapshot


def hotspots_dataframe(result: ChangeAnalysisResult) -> pd.DataFrame:
    if not result.hotspots:
        return pd.DataFrame(
            columns=["Hotspot #", "Type", "Sector", "Area (ha)", "Transition", "Latitude", "Longitude"]
        )
    return pd.DataFrame(
        [
            {
                "Hotspot #": h.hotspot_id,
                "Type": h.change_type,
                "Sector": h.sector,
                "Area (ha)": h.area_ha,
                "Transition": f"{h.dominant_from} -> {h.dominant_to}",
                "Latitude": h.center_lat,
                "Longitude": h.center_lon,
            }
            for h in result.hotspots
        ]
    )


def planning_takeaways(aoi: AreaOfInterest, result: ChangeAnalysisResult, osm: OsmContext) -> list[str]:
    notes: list[str] = []
    total_dev = round(result.new_urban_ha + result.active_construction_ha, 1)
    pct = round((total_dev / max(result.total_area_ha, 1.0)) * 100.0, 2)
    notes.append(
        f"**Development Footprint:** Detected **{result.new_urban_ha:.1f} ha** of new built-up area plus "
        f"**{result.active_construction_ha:.1f} ha** of active construction/clearing ({pct}% of the "
        f"{result.total_area_ha:.0f} ha window) between {result.historic_year} and {result.current_year}."
    )

    if result.new_urban_ha > 0:
        if result.greenfield_share_pct >= 60:
            pattern = "predominantly outward greenfield sprawl"
        elif result.greenfield_share_pct <= 35:
            pattern = "predominantly compact urban infill"
        else:
            pattern = "a balanced mix of infill and fringe expansion"
        notes.append(
            f"**Growth Pattern:** Expansion is **{pattern}** ({result.greenfield_share_pct:.1f}% greenfield / "
            f"{100.0 - result.greenfield_share_pct:.1f}% infill around existing urban fabric)."
        )

    if result.forecast and result.forecast.model_scores:
        fc = result.forecast
        notes.append(
            f"**{fc.forecast_horizon_year} Sprawl Outlook:** `{fc.best_model_name}` (Spatial-CV ROC-AUC `{fc.spatial_roc_auc:.3f}`) "
            f"flags **{fc.high_risk_area_ha:.1f} ha** of remaining undeveloped land at high urbanization risk (P >= 65%)."
        )

    if result.net_canopy_change_ha < -5:
        notes.append(
            f"**Green Canopy Alert:** Net tree canopy declined by **{abs(result.net_canopy_change_ha):.1f} ha** "
            f"(mean NDVI shift: {result.mean_ndvi_delta:+.3f})."
        )
    else:
        notes.append(
            f"**Canopy Balance:** Net tree canopy shifted by **{result.net_canopy_change_ha:+.1f} ha** "
            f"(mean NDVI shift: {result.mean_ndvi_delta:+.3f})."
        )

    if result.hotspots:
        top = result.hotspots[0]
        notes.append(
            f"**Top Change Hotspot:** Hotspot #{top.hotspot_id} in the **{top.sector}** sector "
            f"({top.area_ha:.1f} ha — {top.dominant_from} -> {top.dominant_to}, `{top.center_lat:.4f}, {top.center_lon:.4f}`)."
        )

    if osm.total_amenities > 0:
        notes.append(
            f"**Mapped Services (OSM):** {osm.counts.get('parks', 0)} parks, {osm.counts.get('schools', 0)} schools, "
            f"{osm.counts.get('healthcare', 0)} healthcare, {osm.counts.get('retail', 0)} retail, and "
            f"{osm.counts.get('transit', 0)} transit stops."
        )

    if aoi.census_ref and aoi.census_ref.get("pop_2016") and aoi.census_ref.get("pop_2021"):
        p16, p21 = aoi.census_ref["pop_2016"], aoi.census_ref["pop_2021"]
        growth = round(((p21 - p16) / p16) * 100.0, 1)
        notes.append(f"**ABS Census Context:** Population grew from **{p16:,}** (2016) to **{p21:,}** (2021) (**{growth:+.1f}%**).")
    return notes


def build_markdown_report(
    aoi: AreaOfInterest,
    snap_t1: SatelliteSnapshot,
    snap_t2: SatelliteSnapshot,
    result: ChangeAnalysisResult,
    osm: OsmContext,
) -> str:
    takeaways = planning_takeaways(aoi, result, osm)
    hs_df = hotspots_dataframe(result)

    lines = [
        f"# Urban Sprawl ML Report — {aoi.name} (Postcode {aoi.postcode}, {aoi.state})",
        "",
        f"- **Region / Council:** {aoi.region}",
        f"- **Study Window:** {result.historic_year} -> {result.current_year} ({result.total_area_ha:.0f} ha, ~{result.pixel_size_m:.0f}m grid)",
        f"- **Imagery Source:** {snap_t2.source}",
        f"- **Winning ML Model:** `{result.best_model_name}` | Spatial-CV Accuracy=`{result.spatial_cv_accuracy:.1%}` | "
        f"Macro-F1=`{result.spatial_cv_macro_f1:.1%}` | Leakage Gap=`{result.benchmark.spatial_leakage_gap:+.2%}`",
        "",
        "## Key Findings",
    ] + [f"- {t}" for t in takeaways]

    lines += [
        "",
        "## Multi-Model Benchmark (Spatial Block CV vs. Random CV)",
        "",
        "| Model | Spatial-CV Acc | Spatial-CV Macro-F1 | Random-CV Macro-F1 | Leakage Gap | CV Time (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in result.benchmark.rows:
        lines.append(
            f"| {r.model_name} | {r.spatial_cv_accuracy:.2%} | {r.spatial_cv_macro_f1:.2%} | "
            f"{r.random_cv_macro_f1:.2%} | {r.spatial_leakage_gap:+.2%} | {r.fit_predict_ms:.1f} |"
        )

    if result.forecast and result.forecast.model_scores:
        fc = result.forecast
        lines += [
            "",
            f"## Predictive Sprawl Risk Forecast ({fc.trained_to_year} -> {fc.forecast_horizon_year})",
            f"- **Best Forecast Model:** `{fc.best_model_name}` | ROC-AUC=`{fc.spatial_roc_auc:.3f}` | PR-AUC=`{fc.spatial_pr_auc:.3f}`",
            f"- **High-Risk Undeveloped Land (P >= 65%):** {fc.high_risk_area_ha:,.1f} ha | Moderate Risk: {fc.moderate_risk_area_ha:,.1f} ha",
        ]

    lines += ["", "## Top Detected Change Hotspots", ""]
    if not hs_df.empty:
        lines += [
            "| # | Type | Sector | Area (ha) | Transition | Coordinates |",
            "|---:|---|---|---:|---|---|",
        ]
        for _, row in hs_df.iterrows():
            lines.append(
                f"| {row['Hotspot #']} | {row['Type']} | {row['Sector']} | "
                f"{row['Area (ha)']:.2f} | {row['Transition']} | {row['Latitude']:.4f}, {row['Longitude']:.4f} |"
            )
    else:
        lines.append("_No multi-hectare hotspots detected above threshold._")

    return "\n".join(lines)


def export_summary_json(aoi: AreaOfInterest, result: ChangeAnalysisResult, osm: OsmContext) -> str:
    payload: dict[str, Any] = {
        "area": {
            "postcode": aoi.postcode,
            "city": aoi.city,
            "name": aoi.name,
            "state": aoi.state,
            "region": aoi.region,
            "bbox_wgs84": list(aoi.bbox),
            "study_area_ha": result.total_area_ha,
        },
        "years": {"historic": result.historic_year, "current": result.current_year},
        "metrics_ha": {
            "new_urban_sprawl": result.new_urban_ha,
            "active_construction": result.active_construction_ha,
            "greenfield_sprawl": result.greenfield_sprawl_ha,
            "infill_urban": result.infill_urban_ha,
            "greenfield_share_pct": result.greenfield_share_pct,
            "canopy_loss": result.canopy_loss_ha,
            "canopy_gain": result.canopy_gain_ha,
            "net_canopy_change": result.net_canopy_change_ha,
        },
        "ml_validation": result.benchmark.to_dict(),
        "sprawl_forecast": (
            {
                "horizon_year": result.forecast.forecast_horizon_year,
                "best_model": result.forecast.best_model_name,
                "spatial_roc_auc": result.forecast.spatial_roc_auc,
                "spatial_pr_auc": result.forecast.spatial_pr_auc,
                "brier_score": result.forecast.brier_score,
                "high_risk_area_ha": result.forecast.high_risk_area_ha,
                "moderate_risk_area_ha": result.forecast.moderate_risk_area_ha,
                "priority_zones_count": len(result.forecast.priority_zones),
                "top_spatial_drivers": dict(list(result.forecast.feature_correlations.items())[:8]),
            }
            if result.forecast
            else None
        ),
        "osm_amenities": osm.counts,
        "hotspots_count": len(result.hotspots),
    }
    return json.dumps(payload, indent=2)


def build_city_comparison_df(
    entries: list[tuple[AreaOfInterest, ChangeAnalysisResult, OsmContext]],
) -> pd.DataFrame:
    rows = []
    for aoi, res, osm in entries:
        pop_growth = None
        if aoi.census_ref and aoi.census_ref.get("pop_2016") and aoi.census_ref.get("pop_2021"):
            p16, p21 = aoi.census_ref["pop_2016"], aoi.census_ref["pop_2021"]
            pop_growth = round(((p21 - p16) / p16) * 100.0, 1)
        rows.append(
            {
                "City": aoi.city or aoi.state,
                "Corridor": aoi.name,
                "Postcode": aoi.postcode,
                "New Urban (ha)": res.new_urban_ha,
                "Active Clearing (ha)": res.active_construction_ha,
                "Greenfield Share (%)": res.greenfield_share_pct,
                "Net Canopy (ha)": res.net_canopy_change_ha,
                "Winning Model": res.best_model_name,
                "Spatial-CV F1 (%)": round(res.spatial_cv_macro_f1 * 100.0, 1),
                "2032 Risk ROC-AUC": res.forecast.spatial_roc_auc if res.forecast else None,
                "2032 High-Risk (ha)": res.forecast.high_risk_area_ha if res.forecast else None,
                "OSM Amenities": osm.total_amenities,
                "Census Pop Growth 16-21 (%)": pop_growth,
            }
        )
    return pd.DataFrame(rows)
