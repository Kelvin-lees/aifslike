"""Run a forecast from a trained Regional AIFS checkpoint and visualize it.

Initialize from ERA5 analysis at a chosen date, roll out the model, and compare
against ERA5 truth at several lead times. Saves per-variable PNG comparison
plots (forecast | truth | error) and a NPZ with raw arrays.

Dependencies: Python 3.9+; torch, numpy, matplotlib, xarray; cartopy is optional.
External commands/modules: none. Preflight: ``python3 -c "import torch,xarray"``.
Example: ``python3 -m kim_da.experiments.forecast_real --help``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False

from kim_da.real_world import (
    AnalysisDataset,
    NormalizationStats,
    PersistenceBoundaryProvider,
    SequenceBoundaryProvider,
    build_real_aifs,
    east_asia_025_spec,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run a forecast from a trained Regional AIFS checkpoint and visualize it.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data", required=True, help="ERA5 Zarr store.")
    p.add_argument("--checkpoint", required=True, help="Trained RealRegionalAIFS checkpoint (.pt).")
    p.add_argument("--date", required=True,
                   help="Initialization date in ISO form (e.g. 2023-07-15T12:00).")
    p.add_argument("--lead-hours", type=int, nargs="+", default=[1, 3, 6, 12, 24],
                   help="Forecast lead times (hours). Must be multiples of dt_hours.")
    p.add_argument("--variables", nargs="+",
                   default=["z500", "t850", "q700", "msl", "t2m", "tcwv"])
    p.add_argument("--output-dir", type=Path, default=Path("./forecasts"))
    p.add_argument("--hidden", type=int, default=96, help="Must match the trained checkpoint.")
    p.add_argument(
        "--boundary-source",
        choices=("persistence", "oracle"),
        default="persistence",
        help="Lateral boundary source; oracle uses future analysis and is not operational skill.",
    )
    p.add_argument("--no-cartopy", action="store_true",
                   help="Skip cartopy even if available (plain lat/lon axes).")
    p.add_argument("--timeseries", action="store_true",
                   help="Also save an hourly RMSE/Bias error-growth timeseries "
                   "(every lead from dt up to max lead) per variable.")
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
        raise ValueError(f"No close match for {date_str}; nearest is {actual} ({diff_min} min away)")
    return idx, actual


def display_units(varname: str, data: np.ndarray) -> tuple[np.ndarray, str]:
    """Convert raw model units (SI) to display units."""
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


def make_panel(ax, lons, lats, data, title, vmin, vmax, cmap, use_cartopy):
    if use_cartopy:
        im = ax.pcolormesh(lons, lats, data, cmap=cmap, vmin=vmin, vmax=vmax,
                           shading="auto", transform=ccrs.PlateCarree())
        ax.coastlines(resolution="50m", linewidth=0.6)
        ax.add_feature(cfeature.BORDERS, linewidth=0.4, edgecolor="gray")
        ax.gridlines(draw_labels=False, alpha=0.3)
    else:
        im = ax.pcolormesh(lons, lats, data, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
        ax.set_xlabel("Lon")
        ax.set_ylabel("Lat")
    ax.set_title(title, fontsize=10)
    return im


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    use_cartopy = HAS_CARTOPY and not args.no_cartopy

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}  cartopy: {use_cartopy}")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    domain = ckpt.get("domain")
    spec = ckpt.get("spec")
    if domain is None or spec is None:
        domain, spec = east_asia_025_spec()

    if "stats_mean" not in ckpt or "stats_std" not in ckpt:
        raise ValueError("Checkpoint missing normalization stats.")
    stats = NormalizationStats(mean=ckpt["stats_mean"], std=ckpt["stats_std"])

    dataset = AnalysisDataset(args.data, domain, spec, stats=stats)
    times = dataset.times

    dt_seconds = int((times[1] - times[0]).astype("timedelta64[s]").astype(int))
    dt_hours = dt_seconds // 3600
    if dt_hours <= 0:
        raise ValueError(f"Cannot determine dt from times: {times[0]} -> {times[1]}")
    if dt_hours != spec.dt_hours:
        print(f"note: dataset dt={dt_hours}h overrides spec.dt_hours={spec.dt_hours}h "
              f"(model step matches data spacing)")

    init_idx, init_time = find_time_index(times, args.date)
    max_steps = max(args.lead_hours) // dt_hours

    if init_idx - (spec.history - 1) < 0:
        raise ValueError(f"Init date too early; need {spec.history} prior time steps.")
    if init_idx + max_steps >= len(times):
        raise ValueError(f"Init date too late; need {max_steps} future steps after init.")
    for h in args.lead_hours:
        if h % dt_hours != 0:
            raise ValueError(f"Lead {h}h is not a multiple of data dt={dt_hours}h.")

    print(f"Init time: {init_time} (idx {init_idx})")
    print(f"Rolling out {max_steps} steps of dt={dt_hours}h ({max_steps * dt_hours}h total)")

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

    truth = {}
    for h in args.lead_hours:
        steps = h // dt_hours
        truth[h] = dataset._read_state(init_idx + steps).unsqueeze(0).to(device)

    lats = domain.coordinates()[0].numpy()
    lons = domain.coordinates()[1].numpy()
    init_tag = str(init_time).replace(":", "").replace("-", "")[:13]

    raw_arrays: dict[str, np.ndarray] = {
        "lats": lats, "lons": lons, "lead_hours": np.array(args.lead_hours),
    }
    metric_rows: list[tuple[str, int, float, float]] = []

    for varname in args.variables:
        try:
            cidx = channel_index(spec, varname)
        except ValueError as e:
            print(f"[skip] {e}")
            continue

        mean_c = float(stats.mean[cidx, 0, 0])
        std_c = float(stats.std[cidx, 0, 0])

        n_rows = len(args.lead_hours)
        subplot_kw = {"projection": ccrs.PlateCarree()} if use_cartopy else {}
        fig, axes = plt.subplots(
            n_rows, 3, figsize=(14, 3.2 * n_rows),
            subplot_kw=subplot_kw, squeeze=False,
        )

        for ri, h in enumerate(args.lead_hours):
            steps = h // dt_hours
            fc_raw = forecast[0, steps - 1, cidx].cpu().numpy() * std_c + mean_c
            tr_raw = truth[h][0, cidx].cpu().numpy() * std_c + mean_c

            fc_disp, unit = display_units(varname, fc_raw)
            tr_disp, _ = display_units(varname, tr_raw)
            err_disp = fc_disp - tr_disp

            vmin = float(min(fc_disp.min(), tr_disp.min()))
            vmax = float(max(fc_disp.max(), tr_disp.max()))
            emax = float(np.abs(err_disp).max())
            rmse = float(np.sqrt((err_disp ** 2).mean()))
            bias = float(err_disp.mean())
            metric_rows.append((varname, h, rmse, bias))

            unit_str = f" [{unit}]" if unit else ""
            im = make_panel(axes[ri, 0], lons, lats, fc_disp,
                            f"Forecast T+{h}h{unit_str}",
                            vmin, vmax, "viridis", use_cartopy)
            plt.colorbar(im, ax=axes[ri, 0], fraction=0.04, pad=0.02)

            im = make_panel(axes[ri, 1], lons, lats, tr_disp,
                            f"ERA5 Truth T+{h}h{unit_str}",
                            vmin, vmax, "viridis", use_cartopy)
            plt.colorbar(im, ax=axes[ri, 1], fraction=0.04, pad=0.02)

            im = make_panel(axes[ri, 2], lons, lats, err_disp,
                            f"Error (FC-TR) RMSE={rmse:.3f} Bias={bias:+.3f}",
                            -emax, emax, "RdBu_r", use_cartopy)
            plt.colorbar(im, ax=axes[ri, 2], fraction=0.04, pad=0.02)

            raw_arrays[f"{varname}_fc_T{h}h"] = fc_raw
            raw_arrays[f"{varname}_tr_T{h}h"] = tr_raw

        fig.suptitle(f"{varname}   init = {init_time}", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        outpath = args.output_dir / f"forecast_{varname}_{init_tag}.png"
        fig.savefig(outpath, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"saved {outpath}")

    if args.timeseries:
        ts_steps = list(range(1, max_steps + 1))
        truth_all = {s: dataset._read_state(init_idx + s).unsqueeze(0).to(device) for s in ts_steps}
        n_var = len(args.variables)
        fig, axes = plt.subplots(n_var, 2, figsize=(11, 2.6 * n_var), squeeze=False)
        for vi, varname in enumerate(args.variables):
            try:
                cidx = channel_index(spec, varname)
            except ValueError:
                continue
            mean_c = float(stats.mean[cidx, 0, 0])
            std_c = float(stats.std[cidx, 0, 0])
            leads, rmses, biases, unit = [], [], [], ""
            for s in ts_steps:
                fc_raw = forecast[0, s - 1, cidx].cpu().numpy() * std_c + mean_c
                tr_raw = truth_all[s][0, cidx].cpu().numpy() * std_c + mean_c
                fc_disp, unit = display_units(varname, fc_raw)
                tr_disp, _ = display_units(varname, tr_raw)
                err = fc_disp - tr_disp
                leads.append(s * dt_hours)
                rmses.append(float(np.sqrt((err ** 2).mean())))
                biases.append(float(err.mean()))
            leads, rmses, biases = np.array(leads), np.array(rmses), np.array(biases)
            raw_arrays[f"ts_{varname}_lead"] = leads
            raw_arrays[f"ts_{varname}_rmse"] = rmses
            raw_arrays[f"ts_{varname}_bias"] = biases
            unit_str = f" [{unit}]" if unit else ""
            axes[vi, 0].plot(leads, rmses, "-o", ms=3, color="C3")
            axes[vi, 0].set_ylabel(f"{varname}\nRMSE{unit_str}")
            axes[vi, 0].grid(alpha=0.3)
            axes[vi, 1].plot(leads, biases, "-o", ms=3, color="C0")
            axes[vi, 1].axhline(0, color="gray", lw=0.7)
            axes[vi, 1].set_ylabel(f"Bias{unit_str}")
            axes[vi, 1].grid(alpha=0.3)
        axes[0, 0].set_title("RMSE vs lead")
        axes[0, 1].set_title("Bias vs lead")
        axes[-1, 0].set_xlabel("Lead [h]")
        axes[-1, 1].set_xlabel("Lead [h]")
        fig.suptitle(f"Hourly error growth   init = {init_time}", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.98])
        ts_path = args.output_dir / f"timeseries_{init_tag}.png"
        fig.savefig(ts_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"saved {ts_path}")

    npz_path = args.output_dir / f"forecast_arrays_{init_tag}.npz"
    np.savez(npz_path, **raw_arrays)
    print(f"saved raw arrays {npz_path}")

    print()
    print(f"{'Variable':<8} {'Lead':>6} {'RMSE':>10} {'Bias':>10}")
    print("-" * 38)
    for v, h, r, b in metric_rows:
        print(f"{v:<8} {h:>5}h {r:>10.4f} {b:>+10.4f}")


if __name__ == "__main__":
    main()
