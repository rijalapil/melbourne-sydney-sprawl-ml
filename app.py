"""Step 6: Postcode-Driven Interactive Frontend for Melbourne & Sydney Urban Sprawl ML."""

from __future__ import annotations

import base64
import io

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from streamlit_folium import st_folium

from src.change_detection import (
    CHANGE_COLORS,
    LANDCOVER_COLORS,
    ChangeAnalysisResult,
    analyze_urban_change,
    render_class_overlay_rgba,
    render_uncertainty_rgba,
)
from src.corridors import AreaOfInterest, get_corridor, load_corridors, resolve_location
from src.osm import OsmContext, fetch_osm_context, generate_demo_osm_context
from src.report import (
    build_city_comparison_df,
    build_markdown_report,
    export_summary_json,
    hotspots_dataframe,
    planning_takeaways,
)
from src.satellite import (
    SatelliteSnapshot,
    fetch_sentinel2_composite,
    generate_synthetic_pair,
)
from src.sprawl_forecast import render_risk_overlay_rgba

st.set_page_config(
    page_title="Melbourne & Sydney Urban Sprawl ML | Postcode Explorer",
    page_icon="🛰️",
    layout="wide",
)

AMENITY_STYLES: dict[str, tuple[str, str]] = {
    "schools": ("blue", "graduation-cap"),
    "healthcare": ("red", "plus-sign"),
    "parks": ("green", "tree-conifer"),
    "retail": ("orange", "shopping-cart"),
    "transit": ("purple", "road"),
}


def _array_to_data_url(arr: np.ndarray) -> str:
    mode = "RGBA" if arr.ndim == 3 and arr.shape[2] == 4 else "RGB"
    img = Image.fromarray(arr.astype(np.uint8), mode=mode)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def _blend_overlay(base_rgb: np.ndarray, overlay_rgba: np.ndarray, strength: float = 0.74) -> np.ndarray:
    base = base_rgb.astype(np.float32)
    ov = overlay_rgba.astype(np.float32)
    alpha = (ov[:, :, 3:4] / 255.0) * strength
    return np.clip(base * (1.0 - alpha) + ov[:, :, :3] * alpha, 0, 255).astype(np.uint8)


def _build_interactive_map(
    aoi: AreaOfInterest,
    snap_t1: SatelliteSnapshot,
    snap_t2: SatelliteSnapshot,
    result: ChangeAnalysisResult,
    osm: OsmContext,
    show_amenities: bool = True,
) -> folium.Map:
    west, south, east, north = aoi.bbox
    bounds = [[south, west], [north, east]]

    fmap = folium.Map(location=[aoi.lat, aoi.lon], zoom_start=12, tiles="OpenStreetMap", control_scale=True)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Esri Satellite Basemap",
        overlay=False,
    ).add_to(fmap)

    folium.raster_layers.ImageOverlay(
        image=_array_to_data_url(snap_t1.true_color_rgb()),
        bounds=bounds,
        opacity=0.88,
        name=f"Historic Sentinel-2 ({snap_t1.year})",
        show=False,
    ).add_to(fmap)

    folium.raster_layers.ImageOverlay(
        image=_array_to_data_url(snap_t2.true_color_rgb()),
        bounds=bounds,
        opacity=0.88,
        name=f"Current Sentinel-2 ({snap_t2.year})",
        show=True,
    ).add_to(fmap)

    folium.raster_layers.ImageOverlay(
        image=_array_to_data_url(render_class_overlay_rgba(result.change_map, CHANGE_COLORS)),
        bounds=bounds,
        opacity=0.78,
        name="ML Detected Sprawl & Change",
        show=True,
    ).add_to(fmap)

    folium.raster_layers.ImageOverlay(
        image=_array_to_data_url(render_class_overlay_rgba(result.lc_t2, LANDCOVER_COLORS)),
        bounds=bounds,
        opacity=0.65,
        name=f"ML Land-Cover ({snap_t2.year} — {result.best_model_name})",
        show=False,
    ).add_to(fmap)

    if result.forecast and np.isfinite(result.forecast.risk_probability_map).any():
        folium.raster_layers.ImageOverlay(
            image=_array_to_data_url(render_risk_overlay_rgba(result.forecast.risk_probability_map)),
            bounds=bounds,
            opacity=0.75,
            name=f"Predicted {result.forecast.forecast_horizon_year} Sprawl Risk",
            show=False,
        ).add_to(fmap)

    folium.raster_layers.ImageOverlay(
        image=_array_to_data_url(render_uncertainty_rgba(result.uncertainty_t2)),
        bounds=bounds,
        opacity=0.70,
        name="Model Uncertainty (Shannon Entropy)",
        show=False,
    ).add_to(fmap)

    hs_group = folium.FeatureGroup(name="Detected Sprawl Hotspots (DBSCAN)", show=True)
    for hs in result.hotspots:
        color = "#e31a1c" if "Urban" in hs.change_type else "#ff8c00"
        popup_html = (
            f"<b>Hotspot #{hs.hotspot_id} — {hs.sector}</b><br>"
            f"<b>Type:</b> {hs.change_type}<br>"
            f"<b>Area:</b> {hs.area_ha:.2f} ha<br>"
            f"<b>Transition:</b> {hs.dominant_from} &rarr; {hs.dominant_to}<br>"
            f"<b>Coords:</b> {hs.center_lat:.4f}, {hs.center_lon:.4f}"
        )
        folium.GeoJson(
            hs.geojson_geometry,
            style_function=lambda _feat, c=color: {"fillColor": c, "color": c, "weight": 2.5, "fillOpacity": 0.25},
            tooltip=f"Hotspot #{hs.hotspot_id}: {hs.area_ha:.1f} ha ({hs.sector})",
            popup=folium.Popup(popup_html, max_width=280),
        ).add_to(hs_group)
        folium.CircleMarker(
            location=[hs.center_lat, hs.center_lon],
            radius=5,
            color="#ffffff",
            weight=1.5,
            fill=True,
            fill_color=color,
            fill_opacity=0.95,
            tooltip=f"#{hs.hotspot_id} ({hs.area_ha:.1f} ha)",
        ).add_to(hs_group)
    hs_group.add_to(fmap)

    if show_amenities and osm.points:
        am_group = folium.FeatureGroup(name="OSM Local Amenities (Schools, Parks, Health, Transit)", show=False)
        for pt in osm.points[:200]:
            color, _ = AMENITY_STYLES.get(pt.category, ("gray", "info-sign"))
            folium.CircleMarker(
                location=[pt.lat, pt.lon],
                radius=4,
                color=color,
                fill=True,
                fill_opacity=0.85,
                tooltip=f"[{pt.category.title()}] {pt.name}",
            ).add_to(am_group)
        am_group.add_to(fmap)

    folium.Rectangle(
        bounds=bounds,
        color="#1f2937",
        weight=1.5,
        dash_array="6 4",
        fill=False,
        tooltip=f"Postcode {aoi.postcode}: {aoi.name}",
    ).add_to(fmap)

    folium.LayerControl(collapsed=False).add_to(fmap)
    fmap.fit_bounds(bounds)
    return fmap


def _run_pipeline(
    aoi: AreaOfInterest,
    historic_year: int,
    current_year: int,
    use_live_data: bool,
    sensitivity: float,
) -> tuple[SatelliteSnapshot, SatelliteSnapshot, ChangeAnalysisResult, OsmContext, str | None]:
    warning_msg: str | None = None
    if use_live_data:
        try:
            snap_t1 = fetch_sentinel2_composite(aoi, year=historic_year)
            snap_t2 = fetch_sentinel2_composite(aoi, year=current_year)
        except Exception as exc:
            warning_msg = (
                f"Live Sentinel-2 fetch could not complete ({exc}). "
                "Showing Fast Offline Demo Mode so you can still explore every ML chart and map layer."
            )
            snap_t1, snap_t2 = generate_synthetic_pair(aoi, historic_year=historic_year, current_year=current_year)
            osm = generate_demo_osm_context(aoi)
            result = analyze_urban_change(snap_t1, snap_t2, sensitivity=sensitivity)
            return snap_t1, snap_t2, result, osm, warning_msg

        osm = fetch_osm_context(aoi)
        if osm.error:
            warning_msg = f"Satellite imagery loaded live; OpenStreetMap Overpass unavailable ({osm.error})."
    else:
        snap_t1, snap_t2 = generate_synthetic_pair(aoi, historic_year=historic_year, current_year=current_year)
        osm = generate_demo_osm_context(aoi)

    result = analyze_urban_change(snap_t1, snap_t2, sensitivity=sensitivity)
    return snap_t1, snap_t2, result, osm, warning_msg


def main() -> None:
    corridors = load_corridors()
    mel_keys = [k for k, v in corridors.items() if v.get("city") == "Melbourne"]
    syd_keys = [k for k, v in corridors.items() if v.get("city") == "Sydney"]
    preset_labels = {k: f"[{v['city']}] {v['postcode']} — {v['name']}" for k, v in corridors.items()}

    if "active_postcode" not in st.session_state:
        st.session_state["active_postcode"] = "3029"

    st.title("🛰️ Melbourne & Sydney Urban Sprawl ML — Postcode Explorer")
    st.caption(
        "Enter any Melbourne, Sydney, or Australian postcode to inspect historic vs. current satellite changes, "
        "4-model Spatial-CV benchmarks, DBSCAN sprawl hotspots, local amenities, and **2032 urbanization risk forecasts**."
    )

    # Top Postcode Search Bar + Quick-Select Melbourne & Sydney Postcodes
    sc1, sc2 = st.columns([4, 1])
    with sc1:
        typed_postcode = st.text_input(
            "Search by Postcode or Suburb",
            value=st.session_state["active_postcode"],
            placeholder="e.g. 3029 (Tarneit), 2765 (Marsden Park), 3978 (Clyde North), 2555 (Western Sydney Airport)",
            label_visibility="collapsed",
        )
    with sc2:
        search_clicked = st.button("🔍 Analyze Postcode", type="primary", use_container_width=True)

    st.markdown("**Quick-Select Melbourne & Sydney Growth Postcodes:**")
    qcols = st.columns(4)
    quick_items = [
        ("3029", "3029 · Tarneit (MEL)"),
        ("3978", "3978 · Clyde North (MEL)"),
        ("3064", "3064 · Craigieburn (MEL)"),
        ("3335", "3335 · Rockbank (MEL)"),
        ("2765", "2765 · Marsden Park (SYD)"),
        ("2557", "2557 · Oran Park (SYD)"),
        ("2555", "2555 · WS Airport (SYD)"),
        ("2179", "2179 · Leppington (SYD)"),
    ]
    quick_clicked_code: str | None = None
    for idx, (code, label) in enumerate(quick_items):
        with qcols[idx % 4]:
            if st.button(label, key=f"quick_{code}", use_container_width=True):
                quick_clicked_code = code

    if quick_clicked_code is not None:
        st.session_state["active_postcode"] = quick_clicked_code
        typed_postcode = quick_clicked_code
        search_clicked = True
    elif search_clicked:
        st.session_state["active_postcode"] = typed_postcode.strip() or "3029"

    # Sidebar settings
    with st.sidebar:
        st.header("Analysis Controls")
        col_y1, col_y2 = st.columns(2)
        with col_y1:
            historic_year = st.selectbox("Historic Year", [2017, 2018, 2019, 2020, 2021, 2022], index=1)
        with col_y2:
            current_year = st.selectbox("Current Year", [2022, 2023, 2024, 2025], index=3)

        radius_km = st.slider("Postcode Window Radius (km)", 2.0, 6.0, 4.0, 0.5)
        data_source = st.radio(
            "Imagery & Map Source",
            options=["Live Sentinel-2 + OSM", "Fast Offline Demo Mode"],
            index=0,
        )
        sensitivity = st.slider("Change Detection Sensitivity", 0.7, 1.4, 1.0, 0.1)
        show_amenities = st.checkbox("Show OSM Amenities Layer", value=True)
        rerun_sidebar = st.button("Re-run with Settings", use_container_width=True)

    if current_year <= historic_year:
        st.error("Current Year must be later than Historic Year.")
        return

    use_live = data_source == "Live Sentinel-2 + OSM"
    active_query = st.session_state["active_postcode"]

    if search_clicked or rerun_sidebar or "analysis_bundle" not in st.session_state:
        with st.spinner(
            f"Fetching satellite maps & running 4-model ML benchmark + 2032 forecast for '{active_query}'..."
        ):
            try:
                aoi = resolve_location(active_query, radius_km=radius_km)
                snap_t1, snap_t2, result, osm, warn = _run_pipeline(
                    aoi, historic_year, current_year, use_live, sensitivity
                )
                st.session_state["analysis_bundle"] = (aoi, snap_t1, snap_t2, result, osm, warn)
            except Exception as exc:
                st.error(f"Could not analyze '{active_query}': {exc}")
                return

    aoi, snap_t1, snap_t2, result, osm, warn = st.session_state["analysis_bundle"]
    if warn:
        st.warning(warn)

    # Postcode Details Header Card
    st.divider()
    st.subheader(f"📍 Postcode {aoi.postcode} — {aoi.name} ({aoi.state})")
    meta_parts = [
        f"**Council / Region:** {aoi.region}",
        f"**Study Window:** {result.total_area_ha:,.0f} ha ({result.historic_year} → {result.current_year})",
        f"**Imagery:** {snap_t2.source}",
    ]
    if aoi.census_ref and aoi.census_ref.get("pop_2016") and aoi.census_ref.get("pop_2021"):
        p16, p21 = aoi.census_ref["pop_2016"], aoi.census_ref["pop_2021"]
        pct_pop = ((p21 - p16) / p16) * 100.0
        meta_parts.append(f"**ABS Population (2016→2021):** {p16:,} → {p21:,} (`{pct_pop:+.1f}%`)")
    st.markdown(" · ".join(meta_parts))
    if aoi.planning_notes:
        st.caption(aoi.planning_notes)

    fc_risk_val = f"{result.forecast.high_risk_area_ha:.1f} ha" if result.forecast else "N/A"
    fc_auc_val = f"ROC-AUC {result.forecast.spatial_roc_auc:.3f}" if result.forecast else "N/A"

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("New Urban Sprawl", f"{result.new_urban_ha:.1f} ha", f"{result.greenfield_share_pct:.0f}% greenfield")
    k2.metric("Active Clearing", f"{result.active_construction_ha:.1f} ha", "Bare earth / earthworks")
    k3.metric("Predicted High-Risk Land", fc_risk_val, fc_auc_val)
    k4.metric("Net Tree Canopy", f"{result.net_canopy_change_ha:+.1f} ha", f"ΔNDVI {result.mean_ndvi_delta:+.3f}")
    k5.metric("Winning ML Model", result.best_model_name, f"Spatial F1 {result.spatial_cv_macro_f1:.1%}")

    tab_map, tab_ml, tab_lc, tab_hotspots, tab_cmp, tab_rep = st.tabs(
        [
            "🗺️ Postcode Map",
            "🧠 ML Benchmark & 2032 Forecast",
            "📊 Land-Use & Sprawl Split",
            "📍 Hotspots & Amenities",
            "⚖️ Melbourne vs. Sydney",
            "📄 Report & Downloads",
        ]
    )

    with tab_map:
        st.markdown(
            "**Overlay Legend:** 🟥 New Urban Sprawl · 🟧 Active Construction · 🟪 Canopy Loss · 🟩 Regrowth · "
            "*(Toggle **2032 Sprawl Risk**, **Uncertainty**, and **OSM Amenities** in the map Layer Control)*"
        )
        fmap = _build_interactive_map(aoi, snap_t1, snap_t2, result, osm, show_amenities=show_amenities)
        st_folium(fmap, height=540, use_container_width=True, returned_objects=[])

        st.markdown("#### Side-by-Side Satellite Comparison")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.image(snap_t1.true_color_rgb(), caption=f"Historic ({snap_t1.year})", use_container_width=True)
        with c2:
            st.image(snap_t2.true_color_rgb(), caption=f"Current ({snap_t2.year})", use_container_width=True)
        with c3:
            blended = _blend_overlay(snap_t2.true_color_rgb(), render_class_overlay_rgba(result.change_map, CHANGE_COLORS))
            st.image(blended, caption=f"ML Detected Change ({result.best_model_name})", use_container_width=True)

    with tab_ml:
        st.markdown("### 1. 4-Model Benchmark: Spatial Block CV vs. Random CV")
        st.caption(
            f"Trained on {result.benchmark.n_train_samples:,} pixels across {result.benchmark.n_spatial_blocks} "
            "geographic blocks using 20 spectral & multi-scale texture features."
        )
        bench_df = result.benchmark.comparison_dataframe()
        st.dataframe(bench_df, use_container_width=True, hide_index=True)

        mc1, mc2 = st.columns(2)
        with mc1:
            melt_b = bench_df.melt(
                id_vars="Model",
                value_vars=["Spatial-CV Macro-F1", "Random-CV Macro-F1"],
                var_name="CV Scheme",
                value_name="Macro-F1 (%)",
            )
            fig_b = px.bar(melt_b, x="Model", y="Macro-F1 (%)", color="CV Scheme", barmode="group", title="Spatial Leakage Diagnostic")
            fig_b.update_yaxes(range=[max(0, float(melt_b["Macro-F1 (%)"].min()) - 10), 101])
            st.plotly_chart(fig_b, use_container_width=True)

        with mc2:
            cm = result.benchmark.confusion_matrix
            cm_norm = np.divide(cm.astype(float), np.maximum(cm.sum(axis=1, keepdims=True), 1)) * 100.0
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm_norm,
                    x=result.benchmark.class_names,
                    y=result.benchmark.class_names,
                    text=np.round(cm_norm, 1),
                    texttemplate="%{text}%",
                    colorscale="Blues",
                )
            )
            fig_cm.update_layout(title=f"Spatial-CV Confusion Matrix ({result.best_model_name})", height=360)
            st.plotly_chart(fig_cm, use_container_width=True)

        pc1, pc2 = st.columns(2)
        with pc1:
            imp_df = pd.DataFrame(
                {"Feature": list(result.feature_importances.keys()), "Permutation ΔF1": list(result.feature_importances.values())}
            )
            fig_imp = px.bar(imp_df.head(12), x="Permutation ΔF1", y="Feature", orientation="h", title="Held-Out Permutation Feature Importance")
            fig_imp.update_layout(yaxis={"categoryorder": "total ascending"}, height=350)
            st.plotly_chart(fig_imp, use_container_width=True)

        with pc2:
            unc_img = _blend_overlay(snap_t2.true_color_rgb(), render_uncertainty_rgba(result.uncertainty_t2), strength=0.78)
            st.image(unc_img, caption=f"Epistemic Uncertainty Map (Mean Shannon Entropy = {result.mean_uncertainty:.3f})", use_container_width=True)

        st.divider()
        st.markdown("### 2. Predictive Sprawl Risk Forecast")
        if result.forecast and result.forecast.model_scores:
            fc = result.forecast
            st.dataframe(fc.scores_dataframe(), use_container_width=True, hide_index=True)

            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                fig_roc = go.Figure()
                fig_roc.add_trace(go.Scatter(x=fc.roc_fpr, y=fc.roc_tpr, mode="lines", name=f"{fc.best_model_name} (AUC={fc.spatial_roc_auc:.3f})"))
                fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash"), name="Random"))
                fig_roc.update_layout(title="Spatial-CV ROC Curve", xaxis_title="FPR", yaxis_title="TPR", height=320)
                st.plotly_chart(fig_roc, use_container_width=True)

            with rc2:
                corr_df = pd.DataFrame(
                    {"Spatial Driver": list(fc.feature_correlations.keys()), "Correlation": list(fc.feature_correlations.values())}
                )
                fig_corr = px.bar(
                    corr_df.head(10), x="Correlation", y="Spatial Driver", orientation="h",
                    color="Correlation", color_continuous_scale="RdBu_r", title="Top Spatial Drivers of Sprawl",
                )
                fig_corr.update_layout(yaxis={"categoryorder": "total ascending"}, height=320, coloraxis_showscale=False)
                st.plotly_chart(fig_corr, use_container_width=True)

            with rc3:
                risk_img = _blend_overlay(snap_t2.true_color_rgb(), render_risk_overlay_rgba(fc.risk_probability_map), strength=0.80)
                st.image(risk_img, caption=f"Predicted {fc.forecast_horizon_year} Risk Heatmap (Yellow→Magenta)", use_container_width=True)

            z_df = fc.zones_dataframe()
            if not z_df.empty:
                z_df["Google Maps"] = z_df.apply(lambda r: f"https://www.google.com/maps?q={r['Latitude']},{r['Longitude']}", axis=1)
                st.markdown(f"#### Priority Predicted {fc.forecast_horizon_year} Growth Zones")
                st.dataframe(
                    z_df, use_container_width=True, hide_index=True,
                    column_config={"Google Maps": st.column_config.LinkColumn("Inspect", display_text="Open Pin")},
                )
                st.download_button(
                    f"Download {fc.forecast_horizon_year} Priority Zones (.geojson)",
                    data=pd.io.json.dumps(fc.zones_geojson(), indent=2),
                    file_name=f"sprawl_zones_{aoi.postcode}_{fc.forecast_horizon_year}.geojson",
                    mime="application/geo+json",
                )
        else:
            st.info("Insufficient historic urbanization transitions in this window to train a forecast classifier.")

    with tab_lc:
        ca, cb = st.columns(2)
        with ca:
            lc_df = pd.DataFrame(
                {
                    "Class": list(result.landcover_area_ha_t1.keys()),
                    str(result.historic_year): list(result.landcover_area_ha_t1.values()),
                    str(result.current_year): list(result.landcover_area_ha_t2.values()),
                }
            ).melt(id_vars="Class", var_name="Year", value_name="Area (ha)")
            st.plotly_chart(px.bar(lc_df, x="Class", y="Area (ha)", color="Year", barmode="group", title="Land-Cover Change (ha)"), use_container_width=True)

        with cb:
            sp_df = pd.DataFrame(
                {"Type": ["Greenfield Sprawl (Fringe)", "Urban Infill (Core)"], "Area (ha)": [result.greenfield_sprawl_ha, result.infill_urban_ha]}
            )
            st.plotly_chart(
                px.pie(sp_df, names="Type", values="Area (ha)", hole=0.45, title="Infill vs. Greenfield Sprawl", color_discrete_sequence=["#e31a1c", "#3182bd"]),
                use_container_width=True,
            )

        fig_hm = go.Figure(
            data=go.Heatmap(
                z=result.transition_matrix_ha.values,
                x=list(result.transition_matrix_ha.columns),
                y=list(result.transition_matrix_ha.index),
                text=np.round(result.transition_matrix_ha.values, 1),
                texttemplate="%{text} ha",
                colorscale="YlOrRd",
            )
        )
        fig_hm.update_layout(title="5×5 Land-Use Transition Matrix (Historic Rows → Current Columns)", height=380)
        st.plotly_chart(fig_hm, use_container_width=True)

    with tab_hotspots:
        hs_df = hotspots_dataframe(result)
        if not hs_df.empty:
            hs_df["Google Maps"] = hs_df.apply(lambda r: f"https://www.google.com/maps?q={r['Latitude']},{r['Longitude']}", axis=1)
            st.dataframe(
                hs_df, use_container_width=True, hide_index=True,
                column_config={"Google Maps": st.column_config.LinkColumn("Open Map", display_text="View Pin")},
            )
        else:
            st.info("No concentrated multi-hectare hotspots exceeded threshold.")

        co, cc = st.columns(2)
        with co:
            osm_df = pd.DataFrame({"Category": [k.title() for k in osm.counts.keys()], "Count": list(osm.counts.values())})
            fig_osm = px.bar(osm_df, x="Category", y="Count", color="Category", title=f"Mapped Local Services ({osm.source})")
            fig_osm.update_layout(showlegend=False, height=320)
            st.plotly_chart(fig_osm, use_container_width=True)

        with cc:
            if aoi.census_ref:
                st.markdown("##### ABS Census Growth Reference (2016 vs. 2021)")
                cdf = pd.DataFrame(
                    {
                        "Metric": ["Population", "Dwellings"],
                        "2016": [aoi.census_ref["pop_2016"], aoi.census_ref["dwellings_2016"]],
                        "2021": [aoi.census_ref["pop_2021"], aoi.census_ref["dwellings_2021"]],
                    }
                )
                cdf["Growth (%)"] = ((cdf["2021"] - cdf["2016"]) / cdf["2016"] * 100).round(1)
                st.dataframe(cdf, use_container_width=True, hide_index=True)
                st.caption(aoi.census_ref.get("note", ""))
            else:
                st.info("Custom postcode geocoded via OpenStreetMap Nominatim.")

    with tab_cmp:
        st.markdown("#### Side-by-Side Postcode Benchmark: Melbourne vs. Sydney")
        cc1, cc2 = st.columns(2)
        with cc1:
            mel_sel = st.selectbox("Melbourne Postcode", options=mel_keys, format_func=lambda k: preset_labels[k], index=0)
        with cc2:
            syd_sel = st.selectbox("Sydney Postcode", options=syd_keys, format_func=lambda k: preset_labels[k], index=0)

        if st.button("Compare Selected Melbourne vs. Sydney Postcodes", type="primary"):
            with st.spinner("Running full ML benchmark & 2032 forecast for both cities..."):
                m_aoi = get_corridor(mel_sel, radius_km=radius_km)
                s_aoi = get_corridor(syd_sel, radius_km=radius_km)
                st.session_state["city_compare"] = (
                    (m_aoi, *_run_pipeline(m_aoi, historic_year, current_year, use_live, sensitivity)),
                    (s_aoi, *_run_pipeline(s_aoi, historic_year, current_year, use_live, sensitivity)),
                )

        if "city_compare" in st.session_state:
            (m_aoi, _, m_t2, m_res, m_osm, _), (s_aoi, _, s_t2, s_res, s_osm, _) = st.session_state["city_compare"]
            cmp_df = build_city_comparison_df([(m_aoi, m_res, m_osm), (s_aoi, s_res, s_osm)])
            st.dataframe(cmp_df, use_container_width=True, hide_index=True)

            ic1, ic2 = st.columns(2)
            with ic1:
                st.image(
                    _blend_overlay(m_t2.true_color_rgb(), render_class_overlay_rgba(m_res.change_map, CHANGE_COLORS)),
                    caption=f"Melbourne {m_aoi.postcode} (+{m_res.new_urban_ha:.1f} ha urban)",
                    use_container_width=True,
                )
            with ic2:
                st.image(
                    _blend_overlay(s_t2.true_color_rgb(), render_class_overlay_rgba(s_res.change_map, CHANGE_COLORS)),
                    caption=f"Sydney {s_aoi.postcode} (+{s_res.new_urban_ha:.1f} ha urban)",
                    use_container_width=True,
                )

    with tab_rep:
        st.markdown("#### Plain-English Postcode Findings")
        for note in planning_takeaways(aoi, result, osm):
            st.markdown(f"- {note}")

        md_report = build_markdown_report(aoi, snap_t1, snap_t2, result, osm)
        d1, d2, d3, d4 = st.columns(4)
        d1.download_button("Download Report (.md)", data=md_report, file_name=f"sprawl_report_{aoi.postcode}.md", mime="text/markdown", use_container_width=True)
        d2.download_button("Download Hotspots (.geojson)", data=pd.io.json.dumps(result.hotspots_geojson(), indent=2), file_name=f"hotspots_{aoi.postcode}.geojson", mime="application/geo+json", use_container_width=True)
        d3.download_button("Download Hotspots (.csv)", data=hotspots_dataframe(result).to_csv(index=False), file_name=f"hotspots_{aoi.postcode}.csv", mime="text/csv", use_container_width=True)
        d4.download_button("Download ML Summary (.json)", data=export_summary_json(aoi, result, osm), file_name=f"ml_summary_{aoi.postcode}.json", mime="application/json", use_container_width=True)

        with st.expander("Preview Markdown Report"):
            st.markdown(md_report)


if __name__ == "__main__":
    main()
