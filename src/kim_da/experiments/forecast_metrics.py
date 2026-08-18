"""Regional RMSE/Bias time series for a forecast from a trained Regional AIFS.

Initialize from ERA5 analysis at a chosen date, roll out the model hourly, and
plot RMSE & Bias vs lead time for one or more sub-regions on the same figure.
Default compares the Korean Peninsula against the full East Asia domain.

Dependencies: Python 3.9+; torch, numpy, matplotlib, xarray, and a Zarr backend.
External commands/modules: none. Preflight: ``python3 -c "import torch,xarray"``.
Example: ``python3 -m kim_da.experiments.forecast_metrics --help``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from kim_da.real_world import (
    AnalysisDataset,
    NormalizationStats,
    PersistenceBoundaryProvider,
    SequenceBoundaryProvider,
    build_real_aifs,
    east_asia_025_spec,
)

REGIONS = {
    "korea":      {"lat_min": 33.0, "lat_max": 43.0, "lon_min": 124.0, "lon_max": 132.0},
    "korea-wide": {"lat_min": 30.0, "lat_max": 45.0, "lon_min": 120.0, "lon_max": 135.0},
    "east-asia":  {"lat_min": 15.0, "lat_max": 60.0, "lon_min": 90.0, "lon_max": 170.0},
}

REGION_COLORS = {
    "korea":      "C0",
    "korea-wide": "C2",
    "east-asia":  "C1",
    "custom":     "C3",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Plot regional-mean RMSE/Bias time series vs lead time "
                    "for one or more regions on the same figure.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--date", required=True, help="Initialization date (e.g. 2023-07-15T12:00).")
    p.add_argument("--max-lead-hours", type=int, default=24)
    p.add_argument("--variables", nargs="+",
                   default=["z500", "t850", "q700", "msl", "t2m", "tcwv"])
    p.add_argument("--regions", nargs="+", default=["korea", "east-asia"],
                   help=f"One or more region names from {list(REGIONS)}, "
                        "or 'custom' to use --lat-min/max + --lon-min/max.")
    p.add_argument("--lat-min", type=float, default=None)
    p.add_argument("--lat-max", type=float, default=None)
    p.add_argument("--lon-min", type=float, default=None)
    p.add_argument("--lon-max", type=float, default=None)
    p.add_argument("--output-dir", type=Path, default=Path("./forecasts"))
    p.add_argument("--hidden", type=int, default=96)
    p.add_argument(
        "--boundary-source",
        choices=("persistence", "oracle"),
        default="persistence",
        help="Lateral boundary source; oracle uses future analysis and is not operational skill.",
    )
    return p.parse_args()


def channel_index(spec, name: str) -> int:
    if name in spec.surface_variables:
        return spec.upper_air_channels + spec.surface_variables.index(name)
    for var in spec.upper_air_variables:
        if name.startswith(var) and name[len(var):].isdigit():
            level = int(name[len(var):])
            if level in spec.pressure_levels_hpa:
                return spec.pressure_index(var, level)
    raise ValueError(f"Unknown channel name: {name}")


def find_time_index(times: np.ndarray, date_str: str) -> tuple[int, np.datetime64]:
    target = np.datetime64(date_str)
    idx = int(np.argmin(np.abs(times - target)))
    actual = times[idx]
    diff_min = abs(int((actual - target).astype("timedelta64[m]").astype(int)))
    if diff_min > 30:
        raise ValueError(f"No close match for {date_str}; nearest is {actual}")
    return idx, actual


def display_units(varname: str, data: np.ndarray) -> tuple[np.ndarray, str]:
    if varname.startswith("z"):
        return data / 9.80665, "gpm"
    if varname in ("msl", "sp"):
        return data / 100.0, "hPa"
    if varname.startswith("q"):
        return data * 1000.0, "g/kg"
    if varname == "tcwv":
        return data, "kg/m²"
    if varname in ("t2m", "d2m", "sst"):
        return data - 273.15, "°C"
    if varname.startswith("t") and varname[1:].isdigit():
        return data - 273.15, "°C"
    if varname.startswith(("u", "v")):
        return data, "m/s"
    return data, ""


def resolve_regions(args: argparse.Namespace) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for name in args.regions:
        if name == "custom":
            if None in (args.lat_min, args.lat_max, args.lon_min, args.lon_max):
                raise ValueError("'custom' region needs --lat-min/max and --lon-min/max.")
            out["custom"] = dict(lat_min=args.lat_min, lat_max=args.lat_max,
                                 lon_min=args.lon_min, lon_max=args.lon_max)
        elif name in REGIONS:
            out[name] = REGIONS[name].copy()
        else:
            raise ValueError(f"Unknown region: {name}. Known: {list(REGIONS)} or 'custom'")
    return out


def region_indices(lats: np.ndarray, lons: np.ndarray, region: dict) -> tuple[int, int, int, int]:
    lat_mask = (lats >= region["lat_min"]) & (lats <= region["lat_max"])
    lon_mask = (lons >= region["lon_min"]) & (lons <= region["lon_max"])
    yi = np.where(lat_mask)[0]
    xi = np.where(lon_mask)[0]
    if len(yi) == 0 or len(xi) == 0:
        raise ValueError(f"Region {region} has no grid points in domain.")
    return int(yi[0]), int(yi[-1]) + 1, int(xi[0]), int(xi[-1]) + 1


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    regions = resolve_regions(args)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}")
    for name, r in regions.items():
        print(f"region {name}: {r}")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    domain = ckpt.get("domain")
    spec = ckpt.get("spec")
    if domain is None or spec is None:
        domain, spec = east_asia_025_spec()
    stats = NormalizationStats(mean=ckpt["stats_mean"], std=ckpt["stats_std"])

    dataset = AnalysisDataset(args.data, domain, spec, stats=stats)
    times = dataset.times

    dt_seconds = int((times[1] - times[0]).astype("timedelta64[s]").astype(int))
    dt_hours = dt_seconds // 3600
    if dt_hours <= 0:
        raise ValueError(f"Cannot determine dt from times: {times[0]} -> {times[1]}")

    init_idx, init_time = find_time_index(times, args.date)
    max_steps = args.max_lead_hours // dt_hours
    if init_idx - (spec.history - 1) < 0:
        raise ValueError("Init date too early.")
    if init_idx + max_steps >= len(times):
        raise ValueError("Init date too late.")

    print(f"Init time: {init_time} (idx {init_idx})")
    print(f"Rolling out {max_steps} steps of dt={dt_hours}h ({max_steps * dt_hours}h total)")

    lats = domain.coordinates()[0].numpy()
    lons = domain.coordinates()[1].numpy()
    region_slices = {name: region_indices(lats, lons, r) for name, r in regions.items()}
    for name, (y0, y1, x0, x1) in region_slices.items():
        print(f"  {name}: grid {y1 - y0}x{x1 - x0} "
              f"(lat {lats[y0]:.2f}..{lats[y1-1]:.2f}, lon {lons[x0]:.2f}..{lons[x1-1]:.2f})")

    history_states = [
        dataset._read_state(init_idx - spec.history + 1 + k) for k in range(spec.history)
    ]
    history = torch.stack(history_states, dim=0).unsqueeze(0).to(device)

    model_config = ckpt.get("model_config", {"hidden": args.hidden})
    model = build_real_aifs(domain, spec, model_config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    if args.boundary_source == "oracle":
        boundary_states = [dataset._read_state(init_idx + step) for step in range(1, max_steps + 1)]
        boundary_provider = SequenceBoundaryProvider(
            torch.stack(boundary_states, dim=0).unsqueeze(0).to(device),
            source="era5-oracle",
        )
    else:
        boundary_provider = PersistenceBoundaryProvider()
    print(f"boundary source: {args.boundary_source}")
    with torch.no_grad():
        forecast = model.differentiable_rollout(
            history, max_steps, boundary_provider=boundary_provider
        )

    lead_hours_list = list(range(dt_hours, args.max_lead_hours + 1, dt_hours))

    # per_region[region][varname] -> {"rmse": np.array, "bias": np.array}
    per_region: dict[str, dict[str, dict[str, np.ndarray]]] = {n: {} for n in regions}

    for varname in args.variables:
        try:
            cidx = channel_index(spec, varname)
        except ValueError as e:
            print(f"[skip] {e}")
            continue

        mean_c = float(stats.mean[cidx, 0, 0])
        std_c = float(stats.std[cidx, 0, 0])

        for region_name in regions:
            per_region[region_name][varname] = {"rmse": [], "bias": []}

        for h in lead_hours_list:
            steps = h // dt_hours
            fc_raw = forecast[0, steps - 1, cidx].cpu().numpy() * std_c + mean_c
            tr_raw = dataset._read_state(init_idx + steps).numpy()[cidx] * std_c + mean_c
            fc_disp, _ = display_units(varname, fc_raw)
            tr_disp, _ = display_units(varname, tr_raw)

            for region_name, (y0, y1, x0, x1) in region_slices.items():
                fc_reg = fc_disp[y0:y1, x0:x1]
                tr_reg = tr_disp[y0:y1, x0:x1]
                err = fc_reg - tr_reg
                per_region[region_name][varname]["rmse"].append(float(np.sqrt((err ** 2).mean())))
                per_region[region_name][varname]["bias"].append(float(err.mean()))

        for region_name in regions:
            per_region[region_name][varname]["rmse"] = np.array(per_region[region_name][varname]["rmse"])
            per_region[region_name][varname]["bias"] = np.array(per_region[region_name][varname]["bias"])

    plotted_vars = [v for v in args.variables if v in per_region[list(regions)[0]]]
    n_vars = len(plotted_vars)
    n_cols = 3
    n_rows = (n_vars + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 3.4 * n_rows))
    axes = np.atleast_2d(axes).flatten()

    init_tag = str(init_time).replace(":", "").replace("-", "")[:13]

    for i, varname in enumerate(plotted_vars):
        ax = axes[i]
        _, unit = display_units(varname, np.zeros(1))
        unit_str = f" [{unit}]" if unit else ""

        for region_name in regions:
            color = REGION_COLORS.get(region_name, "C7")
            r = per_region[region_name][varname]
            ax.plot(lead_hours_list, r["rmse"],
                    "-o", color=color, label=f"{region_name} RMSE",
                    linewidth=2, markersize=4)
            ax.plot(lead_hours_list, r["bias"],
                    "--", color=color, label=f"{region_name} Bias",
                    linewidth=1.2, alpha=0.7)

        ax.axhline(0, color="gray", linewidth=0.5)
        ax.set_xlabel("Lead time [h]")
        ax.set_ylabel(unit_str.strip("[] ") or "value")
        ax.set_title(f"{varname}", fontsize=11)
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8, ncol=len(regions))
        if args.max_lead_hours <= 24:
            ax.set_xticks([1, 6, 12, 18, 24])

    for j in range(n_vars, len(axes)):
        axes[j].axis("off")

    region_label = " vs ".join(regions.keys())
    fig.suptitle(
        f"Regional RMSE & Bias time series — {region_label}\n"
        f"init = {init_time}",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    region_tag = "_vs_".join(regions.keys())
    out_png = args.output_dir / f"rmse_timeseries_{region_tag}_{init_tag}.png"
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_png}")

    save_dict: dict[str, np.ndarray] = {"lead_hours": np.array(lead_hours_list)}
    for region_name in regions:
        for v in plotted_vars:
            save_dict[f"{region_name}_{v}_rmse"] = per_region[region_name][v]["rmse"]
            save_dict[f"{region_name}_{v}_bias"] = per_region[region_name][v]["bias"]
    npz_path = args.output_dir / f"rmse_timeseries_{region_tag}_{init_tag}.npz"
    np.savez(npz_path, **save_dict)
    print(f"saved {npz_path}")

    for region_name in regions:
        print()
        print(f"=== RMSE table ({region_name}) ===")
        header = f"{'Lead (h)':>8}" + "".join(f"{v:>14}" for v in plotted_vars)
        print(header)
        print("-" * len(header))
        for i, h in enumerate(lead_hours_list):
            row = f"{h:>8}" + "".join(
                f"{per_region[region_name][v]['rmse'][i]:>14.4f}" for v in plotted_vars
            )
            print(row)


if __name__ == "__main__":
    main()
