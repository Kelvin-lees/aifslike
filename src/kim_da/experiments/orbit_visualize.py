"""Visualize satellite-orbit OSE coverage.

Reads an obs-locations NPZ saved by assimilate_real_orbit.py --save-obs and
produces:
  - swath_panels_<TAG>.png : per-time-step obs maps (with East Asia coastlines)
  - obs_count_<TAG>.png    : observation count per (time_step, sensor)
  - obs_density_<TAG>.png  : total spatial density heatmap across the window
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False

DOMAIN = dict(lat_min=15.0, lat_max=60.0, lon_min=90.0, lon_max=170.0)

SENSOR_COLORS = {
    "amsua": "tab:red",
    "mhs": "tab:blue",
    "iasi_temperature": "tab:green",
    "gk2a_wv": "tab:orange",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize orbit-OSE observations.")
    p.add_argument("--obs-npz", required=True, help="NPZ saved by assimilate_real_orbit.py --save-obs")
    p.add_argument("--output-dir", type=Path, default=Path("./forecasts"))
    p.add_argument("--tag", default=None, help="Filename suffix (defaults to NPZ stem).")
    p.add_argument("--no-cartopy", action="store_true")
    return p.parse_args()


def add_map(ax, use_cartopy):
    if use_cartopy:
        ax.set_extent([DOMAIN["lon_min"], DOMAIN["lon_max"],
                       DOMAIN["lat_min"], DOMAIN["lat_max"]],
                      crs=ccrs.PlateCarree())
        ax.coastlines(resolution="50m", linewidth=0.6)
        ax.add_feature(cfeature.BORDERS, linewidth=0.4, edgecolor="gray")
        ax.gridlines(draw_labels=False, alpha=0.3)
    else:
        ax.set_xlim(DOMAIN["lon_min"], DOMAIN["lon_max"])
        ax.set_ylim(DOMAIN["lat_min"], DOMAIN["lat_max"])
        ax.set_xlabel("Lon")
        ax.set_ylabel("Lat")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    use_cartopy = HAS_CARTOPY and not args.no_cartopy
    tag = args.tag or Path(args.obs_npz).stem

    data = np.load(args.obs_npz)
    window_steps = int(data["window_steps"])
    dt_min = float(data["dt_min"])

    by_step: dict[int, dict[str, np.ndarray]] = defaultdict(dict)
    for key in data.files:
        if not key.startswith("step"):
            continue
        # key format: stepNN_<sensor>_latlon
        rest = key[len("step"):]
        step_str, _, sensor_latlon = rest.partition("_")
        sensor = sensor_latlon.rsplit("_latlon", 1)[0]
        by_step[int(step_str)][sensor] = data[key]

    n_steps = window_steps + 1
    sensors = sorted({s for v in by_step.values() for s in v})
    print(f"loaded {sum(len(v) for v in by_step.values())} sensor-steps, "
          f"{n_steps} time steps, sensors: {sensors}")

    # ===== Panel 1: per-step obs maps =====
    n_cols = min(4, n_steps)
    n_rows = (n_steps + n_cols - 1) // n_cols
    subplot_kw = {"projection": ccrs.PlateCarree()} if use_cartopy else {}
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(4.5 * n_cols, 3.5 * n_rows),
        subplot_kw=subplot_kw, squeeze=False,
    )
    axes = axes.flatten()

    for k in range(n_steps):
        ax = axes[k]
        add_map(ax, use_cartopy)
        total = 0
        for sensor in sensors:
            if sensor in by_step.get(k, {}):
                pts = by_step[k][sensor]
                color = SENSOR_COLORS.get(sensor, "black")
                kwargs = {"s": 1.2, "alpha": 0.55, "color": color, "label": f"{sensor} ({len(pts)})"}
                if use_cartopy:
                    kwargs["transform"] = ccrs.PlateCarree()
                ax.scatter(pts[:, 1], pts[:, 0], **kwargs)
                total += len(pts)
        ax.set_title(f"T+{int(k * dt_min / 60)}h  ({total} obs)", fontsize=10)
        if k == 0:
            ax.legend(loc="lower left", fontsize=7, markerscale=4, framealpha=0.85)

    for j in range(n_steps, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Orbit-OSE observation coverage per model time step", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = args.output_dir / f"swath_panels_{tag}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")

    # ===== Panel 2: stacked bar of obs count per step =====
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(n_steps)
    bottom = np.zeros(n_steps)
    for sensor in sensors:
        counts = np.array([len(by_step.get(k, {}).get(sensor, [])) for k in range(n_steps)])
        ax.bar(x, counts, bottom=bottom, label=sensor,
               color=SENSOR_COLORS.get(sensor, "gray"), alpha=0.85)
        bottom += counts
    ax.set_xticks(x)
    ax.set_xticklabels([f"T+{int(k * dt_min / 60)}h" for k in range(n_steps)])
    ax.set_ylabel("Observations")
    ax.set_title("Observation count per time step")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    out = args.output_dir / f"obs_count_{tag}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")

    # ===== Panel 3: spatial density heatmap (all sensors, all time steps) =====
    all_lat: list[np.ndarray] = []
    all_lon: list[np.ndarray] = []
    for k in range(n_steps):
        for sensor in by_step.get(k, {}):
            pts = by_step[k][sensor]
            all_lat.append(pts[:, 0])
            all_lon.append(pts[:, 1])
    lat = np.concatenate(all_lat)
    lon = np.concatenate(all_lon)

    fig, ax = plt.subplots(
        figsize=(9, 6),
        subplot_kw={"projection": ccrs.PlateCarree()} if use_cartopy else {},
    )
    add_map(ax, use_cartopy)
    lat_bins = np.arange(DOMAIN["lat_min"], DOMAIN["lat_max"] + 1e-6, 1.0)
    lon_bins = np.arange(DOMAIN["lon_min"], DOMAIN["lon_max"] + 1e-6, 1.0)
    H, _, _ = np.histogram2d(lat, lon, bins=[lat_bins, lon_bins])
    pcm_kwargs = dict(cmap="hot_r", shading="auto")
    if use_cartopy:
        pcm_kwargs["transform"] = ccrs.PlateCarree()
    im = ax.pcolormesh(lon_bins, lat_bins, H, **pcm_kwargs)
    plt.colorbar(im, ax=ax, fraction=0.04, label="obs per 1°x1° bin (all sensors, full window)")
    ax.set_title(f"Total observation density ({len(lat)} obs across {n_steps} steps)")
    fig.tight_layout()
    out = args.output_dir / f"obs_density_{tag}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
