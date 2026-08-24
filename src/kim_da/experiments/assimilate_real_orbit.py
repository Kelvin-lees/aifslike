"""Realistic-OSE 4D-Var: orbit-pattern observations from LEO + GEO satellites.

Same forward operator as assimilate_real.py (PressureLevelRadianceOperator) but
observation locations come from analytical satellite orbits instead of uniform
random points. Demonstrates how spatial/temporal sampling gaps affect 4D-Var
performance.

Dependencies: Python 3.9+; torch, numpy, xarray, and a NetCDF/Zarr backend.
External commands/modules: none. Preflight: ``python3 -c "import torch,numpy,xarray"``.
Example: ``python3 -m kim_da.experiments.assimilate_real_orbit --help``.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from kim_da.real_world import (
    AnalysisDataset,
    NormalizationStats,
    PressureLevelRadianceOperator,
    build_real_aifs,
    east_asia_025_spec,
)
from kim_da.real_world.assimilation import RealRadianceBatch, real_fourdvar_optimize
from kim_da.real_world.orbit import (
    GEO_PRESETS, LEO_PRESETS,
    simulate_geo_grid, simulate_leo_window,
)
from kim_da.real_world.radiance import default_real_channel_sets


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run 4D-Var with orbit-pattern OSE observations.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--stats", default=None)
    p.add_argument("--time-index", type=int, default=0,
                   help="Dataset index for the assimilation window start.")
    p.add_argument("--window-steps", type=int, default=6,
                   help="Forecast steps in the 4D-Var window (= window hours when dt=1h).")
    p.add_argument("--outer-steps", type=int, default=60)
    p.add_argument("--lr", type=float, default=0.08)
    p.add_argument("--background-noise", type=float, default=0.5,
                   help="Std (normalized space) of perturbation added to truth to make background.")
    p.add_argument("--background-std", type=float, default=0.6,
                   help="Static prior std used in the Jb cost term.")
    p.add_argument("--hidden", type=int, default=96, help="Must match the trained checkpoint.")
    p.add_argument("--leo-satellites", nargs="*",
                   default=["noaa19_amsua", "metopb_mhs"],
                   help=f"LEO presets to assimilate (empty = none). Available: {list(LEO_PRESETS)}")
    p.add_argument("--geo-satellites", nargs="*",
                   default=["gk2a"],
                   help=f"GEO presets to assimilate (empty = none). Available: {list(GEO_PRESETS)}")
    p.add_argument("--scan-dt-min", type=float, default=2.0,
                   help="LEO scan interval (minutes). Lower = more obs, more memory.")
    p.add_argument("--save-analysis", default=None)
    p.add_argument("--save-obs", default=None,
                   help="Optional path to save the OSE observation set (.npz) for visualization.")
    p.add_argument("--seed", type=int, default=0)
    return parser_validate(p)


def parser_validate(p: argparse.ArgumentParser) -> argparse.Namespace:
    args = p.parse_args()
    for s in args.leo_satellites:
        if s not in LEO_PRESETS:
            p.error(f"Unknown LEO preset '{s}'. Available: {list(LEO_PRESETS)}")
    for s in args.geo_satellites:
        if s not in GEO_PRESETS:
            p.error(f"Unknown GEO preset '{s}'. Available: {list(GEO_PRESETS)}")
    return args


def build_orbit_obs(
    leo_configs, geo_configs,
    n_steps: int, dt_min: float, domain_bounds,
    scan_dt_min: float,
) -> dict[int, dict[str, np.ndarray]]:
    """Returns {time_index: {sensor_key: latlon[N,2]}}."""
    obs_by_step: dict[int, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    window_min = (n_steps - 1) * dt_min

    for cfg in leo_configs:
        passes = simulate_leo_window(cfg, 0.0, window_min, domain_bounds, scan_dt_min)
        for t_min, latlon in passes:
            k = int(round(t_min / dt_min))
            if 0 <= k < n_steps:
                obs_by_step[k][cfg.instrument].append(latlon)

    for cfg in geo_configs:
        grid = simulate_geo_grid(cfg, domain_bounds)
        for k in range(n_steps):
            obs_by_step[k][cfg.instrument].append(grid)

    result: dict[int, dict[str, np.ndarray]] = {}
    for k, sensors in obs_by_step.items():
        result[k] = {s: np.concatenate(arrs, axis=0) for s, arrs in sensors.items()}
    return result


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    domain = ckpt.get("domain")
    spec = ckpt.get("spec")
    if domain is None or spec is None:
        domain, spec = east_asia_025_spec()

    if args.stats is not None:
        stats = NormalizationStats.from_npz(args.stats)
    elif "stats_mean" in ckpt and "stats_std" in ckpt:
        stats = NormalizationStats(mean=ckpt["stats_mean"], std=ckpt["stats_std"])
    else:
        raise ValueError("No normalization stats; pass --stats explicitly.")

    dataset = AnalysisDataset(args.data, domain, spec, stats=stats)
    times = dataset.times
    dt_seconds = int((times[1] - times[0]).astype("timedelta64[s]").astype(int))
    dt_min = dt_seconds / 60.0
    n_steps = args.window_steps + 1
    if args.time_index + n_steps > len(times):
        raise ValueError("Window extends past end of dataset.")

    print(f"device: {device}")
    print(f"window: {args.window_steps} steps x dt={dt_min:.0f}min = {n_steps * dt_min - dt_min:.0f}min")
    print(f"init time: {times[args.time_index + spec.history - 1]}")

    # Load truth states for full window
    truth = torch.stack(
        [dataset._read_state(args.time_index + t) for t in range(spec.history + args.window_steps)],
        dim=0,
    ).unsqueeze(0).to(device)

    background_history = truth[:, : spec.history].clone()
    state_mask = dataset.loss_mask.to(device=device, dtype=truth.dtype).unsqueeze(0)
    background_history[:, -1] = (
        background_history[:, -1]
        + state_mask * args.background_noise * torch.randn_like(background_history[:, -1])
    )
    boundaries = truth[:, spec.history : spec.history + args.window_steps].detach()

    model_config = ckpt.get("model_config", {"hidden": args.hidden})
    model = build_real_aifs(domain, spec, model_config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    operator = PressureLevelRadianceOperator(domain, spec, stats.mean, stats.std)
    channel_sets = default_real_channel_sets()
    leo_cfgs = [LEO_PRESETS[s] for s in args.leo_satellites]
    geo_cfgs = [GEO_PRESETS[s] for s in args.geo_satellites]
    domain_bounds = (domain.lat_min, domain.lat_max, domain.lon_min, domain.lon_max)

    obs_by_step = build_orbit_obs(leo_cfgs, geo_cfgs, n_steps, dt_min, domain_bounds, args.scan_dt_min)

    print()
    print("=== OSE coverage summary ===")
    print(f"{'time_idx':>9} {'sensor':>15} {'n_obs':>8}")
    total = 0
    for k in sorted(obs_by_step):
        for sensor, latlon in obs_by_step[k].items():
            print(f"{k:>9} {sensor:>15} {len(latlon):>8}")
            total += len(latlon)
    print(f"{'TOTAL':>9} {'':>15} {total:>8}")

    observations: list[RealRadianceBatch] = []
    for k in sorted(obs_by_step):
        for sensor_key, latlon_np in obs_by_step[k].items():
            cset = channel_sets[sensor_key]
            latlon = torch.tensor(latlon_np, dtype=truth.dtype, device=device)
            err_std = torch.tensor(cset.error_std, dtype=truth.dtype, device=device)
            with torch.no_grad():
                clean = operator.observe_points(truth[:, spec.history - 1 + k], cset, latlon)
            noisy = clean + err_std.view(1, -1, 1) * torch.randn_like(clean)
            observations.append(
                RealRadianceBatch(
                    time_index=k,
                    channel_set=cset,
                    latlon=latlon,
                    values=noisy.detach(),
                    error_std=err_std,
                )
            )

    background_std = torch.full(
        (spec.prognostic_channels, 1, 1),
        args.background_std, dtype=torch.float32, device=device,
    )

    truth_x0 = truth[:, spec.history - 1]
    background_x0 = background_history[:, -1]
    xb_rmse = torch.sqrt(
        torch.sum(state_mask * (background_x0 - truth_x0) ** 2) / state_mask.sum()
    ).item()

    print()
    print(f"running LBFGS 4D-Var, outer_steps={args.outer_steps} ...")
    analysis, costs = real_fourdvar_optimize(
        model=model,
        background_history=background_history,
        boundaries=boundaries,
        observations=observations,
        radiance_operator=operator,
        background_std=background_std,
        outer_steps=args.outer_steps,
        lr=args.lr,
    )

    xa_rmse = torch.sqrt(
        torch.sum(state_mask * (analysis - truth_x0) ** 2) / state_mask.sum()
    ).item()
    print()
    print("=== Result ===")
    print(f"  background_rmse  = {xb_rmse:.4f}")
    print(f"  analysis_rmse    = {xa_rmse:.4f}  (improvement: {(xb_rmse - xa_rmse) / xb_rmse * 100:+.2f}%)")
    print(f"  cost             = {costs[0]:.4f}  -->  {costs[-1]:.4f}  ({(costs[0] - costs[-1]) / costs[0] * 100:.1f}% drop)")

    if args.save_analysis:
        torch.save(
            {
                "analysis_normalized": analysis.detach().cpu(),
                "background_normalized": background_x0.detach().cpu(),
                "truth_normalized": truth_x0.detach().cpu(),
                "stats_mean": stats.mean,
                "stats_std": stats.std,
                "costs": costs,
                "channel_names": spec.channel_names(),
                "time_index": args.time_index,
            },
            args.save_analysis,
        )
        print(f"  saved analysis → {args.save_analysis}")

    if args.save_obs:
        save = {"window_steps": np.array(args.window_steps), "dt_min": np.array(dt_min)}
        for k in sorted(obs_by_step):
            for sensor, latlon in obs_by_step[k].items():
                save[f"step{k:02d}_{sensor}_latlon"] = latlon
        np.savez(args.save_obs, **save)
        print(f"  saved obs locations → {args.save_obs}")


if __name__ == "__main__":
    main()
