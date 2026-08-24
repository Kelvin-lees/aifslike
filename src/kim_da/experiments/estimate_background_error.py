#!/usr/bin/env python3
"""Estimate 4D-Var background-error statistics from GNN forecast errors.

Dependencies:
  Runtime:
    - Python 3.9+
  Python packages:
    - torch
    - numpy
    - xarray
    - zarr (when the input is a Zarr store)
  External commands:
    - none
  Suggested environment modules:
    - module load python (site-dependent)
  Preflight checks:
    - PYTHONPATH=src python3 -c "import torch, numpy, xarray, zarr"
  Example:
    - PYTHONPATH=src python3 -m kim_da.experiments.estimate_background_error --help
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from kim_da.real_world import AnalysisDataset, NormalizationStats
from kim_da.real_world.background_error import estimate_forecast_error_statistics
from kim_da.real_world.factory import build_real_aifs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate normalized background covariance from forecast-minus-analysis fields."
    )
    parser.add_argument("--data", required=True, help="NetCDF or Zarr verification dataset.")
    parser.add_argument("--checkpoint", required=True, help="Trained forecast checkpoint.")
    parser.add_argument("--stats", default=None, help="Optional normalization-stat NPZ override.")
    parser.add_argument("--forecast-lead", type=int, default=6)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument(
        "--start-time",
        default=None,
        help="Optional inclusive first verification time, e.g. 2025-01-01T00:00:00.",
    )
    parser.add_argument(
        "--end-time",
        default=None,
        help="Optional inclusive last verification time, e.g. 2025-06-30T23:00:00.",
    )
    parser.add_argument("--spatial-stride", type=int, default=4)
    parser.add_argument("--interior-margin-grid", type=int, default=8)
    parser.add_argument("--correlation-shrinkage", type=float, default=0.1)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("forecasts/background_error/forecast_error_stats.npz"),
    )
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available.")
    return torch.device(name)


def main() -> None:
    args = parse_args()
    if args.forecast_lead < 1:
        raise ValueError("--forecast-lead must be positive.")
    if args.samples < 2:
        raise ValueError("--samples must be at least 2.")
    if args.interior_margin_grid < 0:
        raise ValueError("--interior-margin-grid must be non-negative.")

    device = resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    domain = checkpoint["domain"]
    spec = checkpoint["spec"]
    stats = (
        NormalizationStats.from_npz(args.stats)
        if args.stats
        else NormalizationStats(checkpoint["stats_mean"], checkpoint["stats_std"])
    )
    dataset = AnalysisDataset(args.data, domain, spec, stats=stats)
    model = build_real_aifs(domain, spec, checkpoint.get("model_config", {})).to(device)
    model.load_state_dict(checkpoint["model"])
    model.set_static_fields(dataset.static_fields)
    model.eval().requires_grad_(False)

    first_target = args.forecast_lead + spec.history - 1
    expected_step = np.timedelta64(spec.dt_hours, "h")
    candidates = np.asarray(
        [
            target
            for target in range(first_target, len(dataset.times))
            if np.all(
                np.diff(
                    dataset.times[
                        target - args.forecast_lead - spec.history + 1 : target + 1
                    ]
                )
                == expected_step
            )
        ],
        dtype=np.int64,
    )
    candidate_times = dataset.times[candidates].astype("datetime64[ns]")
    if args.start_time:
        candidates = candidates[candidate_times >= np.datetime64(args.start_time, "ns")]
        candidate_times = dataset.times[candidates].astype("datetime64[ns]")
    if args.end_time:
        candidates = candidates[candidate_times <= np.datetime64(args.end_time, "ns")]
    if len(candidates) < args.samples:
        raise ValueError(
            f"Only {len(candidates)} target times support lead {args.forecast_lead}; "
            f"cannot select {args.samples} samples."
        )
    targets = candidates[np.linspace(0, len(candidates) - 1, args.samples, dtype=int)]
    margin = args.interior_margin_grid
    if margin * 2 >= min(domain.shape):
        raise ValueError("--interior-margin-grid removes the complete domain.")

    errors: list[torch.Tensor] = []
    selected_times: list[str] = []
    with torch.no_grad():
        for number, target_index_value in enumerate(targets, start=1):
            target_index = int(target_index_value)
            initial_end = target_index - args.forecast_lead
            initial_start = initial_end - spec.history + 1
            history = torch.stack(
                [dataset._read_state(index) for index in range(initial_start, initial_end + 1)]
            ).unsqueeze(0).to(device)
            forecast = model.differentiable_rollout(history, args.forecast_lead)[:, -1]
            truth = dataset._read_state(target_index).unsqueeze(0).to(device)
            error = (forecast - truth)[0]
            if margin:
                error = error[:, margin:-margin, margin:-margin]
            errors.append(error.cpu())
            selected_times.append(str(dataset.times[target_index]))
            rmse = torch.sqrt(torch.mean(error.square())).item()
            print(
                f"sample={number:03d}/{len(targets):03d} "
                f"time={selected_times[-1]} rmse={rmse:.6f}"
            )

    estimates = estimate_forecast_error_statistics(
        errors,
        spatial_stride=args.spatial_stride,
        correlation_shrinkage=args.correlation_shrinkage,
    )
    metadata = {
        "checkpoint": str(args.checkpoint),
        "data": str(args.data),
        "forecast_lead_hours": args.forecast_lead,
        "samples": args.samples,
        "start_time": args.start_time,
        "end_time": args.end_time,
        "spatial_stride": args.spatial_stride,
        "interior_margin_grid": margin,
        "correlation_shrinkage": args.correlation_shrinkage,
        "channel_names": spec.channel_names(),
        "selected_times": selected_times,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        **estimates,
        metadata_json=np.asarray(json.dumps(metadata)),
        channel_names=np.asarray(spec.channel_names()),
    )
    std = estimates["standard_deviation"]
    sigma = estimates["horizontal_sigma_grid"]
    print(
        f"saved={args.output} std[min/median/max]={std.min():.6f}/"
        f"{np.median(std):.6f}/{std.max():.6f} horizontal_sigma_grid"
        f"[min/median/max]={sigma.min():.3f}/{np.median(sigma):.3f}/{sigma.max():.3f}"
    )


if __name__ == "__main__":
    main()
