"""Run proxy-radiance 4D-Var on a real-data regional forecast checkpoint.

Dependencies: Python 3.9+; torch, numpy, xarray, and a NetCDF/Zarr backend.
External commands/modules: none. Preflight: ``python3 -c "import torch,xarray"``.
Example: ``python3 -m kim_da.experiments.assimilate_real --help``.
"""
import argparse

import torch

from kim_da.real_world import (
    AnalysisDataset,
    NormalizationStats,
    PressureLevelRadianceOperator,
    build_real_aifs,
    east_asia_025_spec,
)
from kim_da.real_world.assimilation import RealRadianceBatch, real_fourdvar_optimize
from kim_da.real_world.radiance import default_real_channel_sets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run differentiable 4D-Var on the real East Asia regional AIFS."
    )
    parser.add_argument("--data", required=True, help="NetCDF or Zarr analysis dataset (used for truth/background).")
    parser.add_argument("--checkpoint", required=True, help="Trained RealRegionalAIFS checkpoint (.pt).")
    parser.add_argument("--stats", default=None, help="Optional NPZ normalization stats override.")
    parser.add_argument("--time-index", type=int, default=0,
                        help="Dataset index for the assimilation window start.")
    parser.add_argument("--window-steps", type=int, default=4,
                        help="Forecast steps inside the 4D-Var window.")
    parser.add_argument("--outer-steps", type=int, default=60)
    parser.add_argument("--lr", type=float, default=0.08)
    parser.add_argument("--obs-points", type=int, default=200,
                        help="Satellite footprints per observation cycle.")
    parser.add_argument("--background-noise", type=float, default=0.5,
                        help="Std (normalized space) of perturbation added to truth to form the background.")
    parser.add_argument("--background-std", type=float, default=0.6,
                        help="Static prior std used in the Jb cost term.")
    parser.add_argument("--hidden", type=int, default=96,
                        help="Must match the trained checkpoint.")
    parser.add_argument("--instruments", nargs="+", default=["amsua", "mhs"],
                        help="Channel sets to assimilate (amsua, mhs, iasi_temperature).")
    parser.add_argument("--save-analysis", default=None,
                        help="Optional path to save analysis tensor (.pt).")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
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
        raise ValueError("No normalization stats in checkpoint; pass --stats explicitly.")

    dataset = AnalysisDataset(args.data, domain, spec, stats=stats)
    required_times = spec.history + args.window_steps
    if args.time_index + required_times > len(dataset.times):
        raise ValueError(
            f"--time-index {args.time_index} with window_steps={args.window_steps} needs "
            f"{required_times} time steps but only {len(dataset.times) - args.time_index} remain."
        )

    truth = torch.stack(
        [dataset._read_state(args.time_index + t) for t in range(required_times)],
        dim=0,
    ).unsqueeze(0).to(device)
    # truth shape: [1, history + window_steps, C, Y, X]; analysis target is truth[:, spec.history - 1]

    background_history = truth[:, : spec.history].clone()
    state_mask = dataset.loss_mask.to(device=device, dtype=truth.dtype).unsqueeze(0)
    background_history[:, -1] = background_history[:, -1] + state_mask * (
        args.background_noise * torch.randn_like(background_history[:, -1])
    )
    boundaries = truth[:, spec.history : spec.history + args.window_steps].detach()

    model_config = ckpt.get("model_config", {"hidden": args.hidden})
    model = build_real_aifs(domain, spec, model_config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    operator = PressureLevelRadianceOperator(domain, spec, stats.mean, stats.std)
    channel_sets = default_real_channel_sets()
    selected = [channel_sets[name] for name in args.instruments]
    if not selected:
        raise ValueError("At least one instrument is required via --instruments.")

    lats = torch.empty(args.obs_points, device=device).uniform_(domain.lat_min, domain.lat_max)
    lons = torch.empty(args.obs_points, device=device).uniform_(domain.lon_min, domain.lon_max)
    latlon = torch.stack([lats, lons], dim=1)

    observations: list[RealRadianceBatch] = []
    for k in range(args.window_steps + 1):
        cset = selected[k % len(selected)]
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
        args.background_std,
        dtype=torch.float32,
        device=device,
    )

    truth_x0 = truth[:, spec.history - 1]
    background_x0 = background_history[:, -1]
    xb_rmse = torch.sqrt(
        torch.sum(state_mask * (background_x0 - truth_x0) ** 2) / state_mask.sum()
    ).item()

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

    xa_rmse = torch.sqrt(torch.sum(state_mask * (analysis - truth_x0) ** 2) / state_mask.sum()).item()
    print(f"window_steps={args.window_steps} instruments={','.join(args.instruments)} obs_points={args.obs_points}")
    print(f"background_rmse={xb_rmse:.4f}")
    print(f"analysis_rmse={xa_rmse:.4f}")
    print(f"initial_cost={costs[0]:.4f} final_cost={costs[-1]:.4f} iterations={len(costs) - 1}")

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
        print(f"saved analysis to {args.save_analysis}")


if __name__ == "__main__":
    main()
