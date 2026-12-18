"""Step 2 runner: Fetch and visually inspect real 2018 vs. 2025 Sentinel-2 imagery."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.corridors import resolve_location
from src.satellite import fetch_sentinel2_composite, utm_epsg_from_lonlat


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & visualize Step 2 Sentinel-2 composites.")
    parser.add_argument("--corridor", default="mel-west", help="Corridor key or postcode (default: mel-west)")
    parser.add_argument("--historic", type=int, default=2018)
    parser.add_argument("--current", type=int, default=2025)
    parser.add_argument("--out", default="docs/step2_melbourne_2018_2025.png")
    args = parser.parse_args()

    aoi = resolve_location(args.corridor)
    epsg = utm_epsg_from_lonlat(aoi.lon, aoi.lat)
    print(f"Corridor : {aoi.name} ({aoi.postcode}, {aoi.state})")
    print(f"WGS84    : {aoi.bbox}  (~{aoi.approx_area_ha:,.0f} ha)")
    print(f"UTM CRS  : {epsg}")

    snap_t1 = fetch_sentinel2_composite(aoi, year=args.historic)
    snap_t2 = fetch_sentinel2_composite(aoi, year=args.current)

    print(f"Historic ({args.historic}): shape={snap_t1.shape}, pixel={snap_t1.pixel_size_m:.1f}m, dates={snap_t1.scene_dates}")
    print(f"Current  ({args.current}): shape={snap_t2.shape}, pixel={snap_t2.pixel_size_m:.1f}m, dates={snap_t2.scene_dates}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=150)
    axes[0].imshow(snap_t1.true_color_rgb())
    axes[0].set_title(f"{aoi.name}\nHistoric ({args.historic}) — {snap_t1.scene_dates[0]}", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(snap_t2.true_color_rgb())
    axes[1].set_title(f"{aoi.name}\nCurrent ({args.current}) — {snap_t2.scene_dates[0]}", fontsize=10, fontweight="bold")
    axes[1].axis("off")

    fig.suptitle(
        f"Step 2: Aligned 20m Sentinel-2 Composites ({epsg} | {snap_t2.shape[0]}x{snap_t2.shape[1]} px)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved preview image to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
