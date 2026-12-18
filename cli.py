"""CLI experiment runner for Melbourne & Sydney Urban Sprawl ML Analytics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.change_detection import (
    CHANGE_COLORS,
    analyze_urban_change,
    render_class_overlay_rgba,
    render_uncertainty_rgba,
)
from src.corridors import resolve_location
from src.osm import fetch_osm_context, generate_demo_osm_context
from src.report import (
    build_city_comparison_df,
    build_markdown_report,
    export_summary_json,
    hotspots_dataframe,
)
from src.satellite import fetch_sentinel2_composite, generate_synthetic_pair
from src.sprawl_forecast import render_risk_overlay_rgba


def _blend(base_rgb: np.ndarray, overlay_rgba: np.ndarray, strength: float = 0.75) -> np.ndarray:
    base = base_rgb.astype(np.float32)
    ov = overlay_rgba.astype(np.float32)
    alpha = (ov[:, :, 3:4] / 255.0) * strength
    return np.clip(base * (1.0 - alpha) + ov[:, :, :3] * alpha, 0, 255).astype(np.uint8)


def save_comparison_figure(snap_t1, snap_t2, result, title: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=150)
    axes[0].imshow(snap_t1.true_color_rgb())
    axes[0].set_title(f"Historic ({snap_t1.year})", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(snap_t2.true_color_rgb())
    axes[1].set_title(f"Current ({snap_t2.year})", fontsize=11, fontweight="bold")
    axes[1].axis("off")

    blended = _blend(snap_t2.true_color_rgb(), render_class_overlay_rgba(result.change_map, CHANGE_COLORS))
    axes[2].imshow(blended)
    axes[2].set_title(
        f"ML Detected Change ({result.best_model_name})\n"
        f"(+{result.new_urban_ha:.1f} ha urban | {result.greenfield_share_pct:.0f}% greenfield)",
        fontsize=10,
        fontweight="bold",
    )
    axes[2].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_ml_diagnostics_figure(result, title: str, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)

    ax = axes[0, 0]
    rows = result.benchmark.rows
    names = [r.model_name for r in rows]
    sp_f1 = [r.spatial_cv_macro_f1 * 100 for r in rows]
    rn_f1 = [r.random_cv_macro_f1 * 100 for r in rows]
    x = np.arange(len(names))
    ax.bar(x - 0.18, sp_f1, 0.35, label="Spatial Block CV", color="#1f77b4")
    ax.bar(x + 0.18, rn_f1, 0.35, label="Random Stratified CV", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_ylim(max(0, min(sp_f1 + rn_f1) - 10), 102)
    ax.set_title("1. 4-Model Benchmark (Spatial-CV vs. Random-CV)", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[0, 1]
    cm = result.benchmark.confusion_matrix
    cm_norm = np.divide(cm.astype(float), np.maximum(cm.sum(axis=1, keepdims=True), 1)) * 100.0
    short = [n.split("/")[0].strip() for n in result.benchmark.class_names]
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(short)))
    ax.set_yticks(range(len(short)))
    ax.set_xticklabels(short, rotation=25, ha="right", fontsize=8)
    ax.set_yticklabels(short, fontsize=8)
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            v = cm_norm[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", color="white" if v > 55 else "black", fontsize=8)
    ax.set_title(f"2. Spatial-CV Confusion Matrix ({result.best_model_name})", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 0]
    top_imp = list(result.feature_importances.items())[:10][::-1]
    ax.barh([k for k, _ in top_imp], [v for _, v in top_imp], color="#2ca02c")
    ax.set_xlabel("Held-Out Spatial Block Δ Macro-F1")
    ax.set_title("3. Permutation Feature Importance (Top 10 of 20 Features)", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    ax = axes[1, 1]
    if result.forecast and result.forecast.model_scores:
        fc = result.forecast
        ax.plot(fc.roc_fpr, fc.roc_tpr, color="#d62728", lw=2.2, label=f"{fc.best_model_name} (AUC = {fc.spatial_roc_auc:.3f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random (0.500)")
        ax.set_title(f"4. Sprawl Risk Forecast ROC (PR-AUC={fc.spatial_pr_auc:.3f})", fontweight="bold")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(alpha=0.3)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_forecast_figure(snap_t2, result, title: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=150)
    rgb = snap_t2.true_color_rgb()
    axes[0].imshow(rgb)
    axes[0].set_title(f"Current Baseline ({snap_t2.year})", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    if result.forecast and np.isfinite(result.forecast.risk_probability_map).any():
        fc = result.forecast
        axes[1].imshow(_blend(rgb, render_risk_overlay_rgba(fc.risk_probability_map), strength=0.80))
        axes[1].set_title(
            f"Predicted {fc.forecast_horizon_year} Risk ({fc.best_model_name})\n"
            f"High-Risk: {fc.high_risk_area_ha:.1f} ha | ROC-AUC={fc.spatial_roc_auc:.3f}",
            fontsize=10,
            fontweight="bold",
        )
    else:
        axes[1].imshow(rgb)
        axes[1].set_title("Predicted Risk (N/A)", fontsize=10, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(_blend(rgb, render_uncertainty_rgba(result.uncertainty_t2), strength=0.80))
    axes[2].set_title(f"Epistemic Uncertainty\n(Entropy Mean = {result.mean_uncertainty:.3f})", fontsize=10, fontweight="bold")
    axes[2].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_corridor(query: str, historic: int, current: int, radius_km: float, demo: bool, out_root: Path):
    aoi = resolve_location(query, radius_km=radius_km)
    print(f"Analyzing Postcode {aoi.postcode}: {aoi.name} ({aoi.state})")
    if demo:
        snap_t1, snap_t2 = generate_synthetic_pair(aoi, historic, current)
        osm = generate_demo_osm_context(aoi)
    else:
        snap_t1 = fetch_sentinel2_composite(aoi, year=historic)
        snap_t2 = fetch_sentinel2_composite(aoi, year=current)
        osm = fetch_osm_context(aoi)

    result = analyze_urban_change(snap_t1, snap_t2, run_full_benchmark=True, run_forecast=True)
    out_dir = out_root / f"{aoi.key}_{historic}_{current}"
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "report.md").write_text(build_markdown_report(aoi, snap_t1, snap_t2, result, osm), encoding="utf-8")
    (out_dir / "summary.json").write_text(export_summary_json(aoi, result, osm), encoding="utf-8")
    result.benchmark.comparison_dataframe().to_csv(out_dir / "model_comparison.csv", index=False)
    (out_dir / "hotspots.geojson").write_text(json.dumps(result.hotspots_geojson(), indent=2), encoding="utf-8")
    hotspots_dataframe(result).to_csv(out_dir / "hotspots.csv", index=False)
    if result.forecast:
        (out_dir / "future_sprawl_zones.geojson").write_text(json.dumps(result.forecast.zones_geojson(), indent=2), encoding="utf-8")

    save_comparison_figure(snap_t1, snap_t2, result, f"{aoi.name} ({aoi.postcode}) — {historic} vs {current}", out_dir / "comparison.png")
    save_ml_diagnostics_figure(result, f"ML Diagnostics — {aoi.name} ({aoi.postcode})", out_dir / "ml_diagnostics.png")
    horizon = result.forecast.forecast_horizon_year if result.forecast else (current + 5)
    save_forecast_figure(snap_t2, result, f"{horizon} Sprawl Risk & Uncertainty — {aoi.name} ({aoi.postcode})", out_dir / "sprawl_forecast.png")
    print(f"Saved outputs to: {out_dir.resolve()}")
    return aoi, result, osm


def main() -> None:
    parser = argparse.ArgumentParser(description="Melbourne & Sydney Urban Sprawl ML CLI")
    parser.add_argument("--postcode", default="3029", help="Postcode or corridor key (default: 3029)")
    parser.add_argument("--compare-mel-syd", action="store_true", help="Compare Melbourne (3029) vs Sydney (2765)")
    parser.add_argument("--historic", type=int, default=2018)
    parser.add_argument("--current", type=int, default=2025)
    parser.add_argument("--radius-km", type=float, default=4.0)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    if args.compare_mel_syd:
        mel = run_corridor("3029", args.historic, args.current, args.radius_km, args.demo, out_root)
        syd = run_corridor("2765", args.historic, args.current, args.radius_km, args.demo, out_root)
        cmp_df = build_city_comparison_df([mel, syd])
        cmp_df.to_csv(out_root / f"melbourne_vs_sydney_{args.historic}_{args.current}.csv", index=False)
        print(cmp_df.to_string(index=False))
    else:
        run_corridor(args.postcode, args.historic, args.current, args.radius_km, args.demo, out_root)


if __name__ == "__main__":
    main()
