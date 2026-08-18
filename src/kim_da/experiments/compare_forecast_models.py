"""Compare the original dilated-CNN checkpoint with the explicit-graph model.

Dependencies:
  Runtime:
    - Python 3.9+
  Python packages:
    - torch, numpy, matplotlib, xarray, and a Zarr backend
  External commands:
    - none
  Suggested environment modules:
    - none; use the project virtual environment or editable installation
  Preflight checks:
    - python3 -c "import torch,numpy,matplotlib,xarray,zarr"
  Example:
    - python3 -m kim_da.experiments.compare_forecast_models --help
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from kim_da.real_world import (
    AnalysisDataset,
    NormalizationStats,
    PersistenceBoundaryProvider,
    build_real_aifs,
    east_asia_025_spec,
)
from kim_da.real_world.static import boundary_mask
from kim_da.experiments.forecast_metrics import (
    REGION_COLORS,
    REGIONS,
    channel_index,
    display_units,
    find_time_index,
    region_indices,
)


class OriginalDilatedResidualBlock(nn.Module):
    """Residual block used by the May 2026 5,000-step prototype checkpoint."""

    def __init__(self, hidden: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8 if hidden % 8 == 0 else 1, hidden),
            nn.GELU(),
            nn.Conv2d(
                hidden,
                hidden,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                padding_mode="replicate",
            ),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden, hidden, kernel_size=1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.net(inputs)


def original_static_features(domain, device: torch.device) -> torch.Tensor:
    """Return the six analytic static fields used by the original checkpoint."""

    lat, lon = domain.coordinates(device=device)
    yy, xx = torch.meshgrid(lat, lon, indexing="ij")
    lat_rad = torch.deg2rad(yy)
    lon_rad = torch.deg2rad(xx)
    y = torch.linspace(-1.0, 1.0, domain.ny, device=device)[:, None].expand(domain.shape)
    x = torch.linspace(-1.0, 1.0, domain.nx, device=device)[None, :].expand(domain.shape)
    return torch.stack(
        [torch.sin(lat_rad), torch.cos(lat_rad), torch.sin(lon_rad), torch.cos(lon_rad), y, x]
    )


class OriginalDilatedRegionalAIFS(nn.Module):
    """Exact architecture used to create ``real_aifs_5k.pt``."""

    architecture = "original_dilated_cnn"

    def __init__(
        self,
        domain,
        spec,
        hidden: int = 96,
        processor_blocks: int = 10,
        dilation_cycle: tuple[int, ...] = (1, 2, 4, 8),
        dropout: float = 0.05,
        boundary_blend_width: int = 8,
    ) -> None:
        super().__init__()
        self.domain = domain
        self.spec = spec
        self.boundary_blend_width = boundary_blend_width
        in_channels = spec.history * spec.prognostic_channels + 6 + spec.prognostic_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=1),
        )
        self.processor = nn.Sequential(
            *[
                OriginalDilatedResidualBlock(
                    hidden,
                    dilation=dilation_cycle[index % len(dilation_cycle)],
                    dropout=dropout,
                )
                for index in range(processor_blocks)
            ]
        )
        self.decoder = nn.Sequential(
            nn.GroupNorm(8 if hidden % 8 == 0 else 1, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, spec.prognostic_channels, kernel_size=1),
        )

    def forward(self, history: torch.Tensor, boundary: torch.Tensor | None = None) -> torch.Tensor:
        batch, hist, channels, ny, nx = history.shape
        if boundary is None:
            boundary = history[:, -1]
        static = original_static_features(self.domain, history.device).to(history.dtype)
        static = static.unsqueeze(0).expand(batch, -1, -1, -1)
        features = torch.cat(
            [history.reshape(batch, hist * channels, ny, nx), static, boundary], dim=1
        )
        prediction = history[:, -1] + self.decoder(self.processor(self.encoder(features)))
        if self.boundary_blend_width > 0:
            mask = boundary_mask(
                self.domain,
                self.boundary_blend_width,
                device=history.device,
                dtype=history.dtype,
            ).unsqueeze(0)
            prediction = mask * boundary + (1.0 - mask) * prediction
        return prediction

    def differentiable_rollout(self, initial_history: torch.Tensor, steps: int) -> torch.Tensor:
        states = []
        history = initial_history
        for _ in range(steps):
            state = self(history)
            states.append(state)
            history = torch.cat([history[:, 1:], state[:, None]], dim=1)
        return torch.stack(states, dim=1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare physical-unit forecast errors from old and new checkpoints.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--date", required=True)
    parser.add_argument("--old-checkpoint", default="real_aifs_5k.pt")
    parser.add_argument("--new-checkpoint", default="strict_split_explicit/best_checkpoint.pt")
    parser.add_argument("--max-lead-hours", type=int, default=24)
    parser.add_argument(
        "--variables", nargs="+", default=["z500", "t850", "q700", "msl", "t2m", "tcwv"]
    )
    parser.add_argument("--regions", nargs="+", default=["korea", "east-asia"])
    parser.add_argument("--output-dir", type=Path, default=Path("forecasts/model_comparison"))
    return parser.parse_args()


def load_models(args: argparse.Namespace, device: torch.device):
    old_checkpoint = torch.load(args.old_checkpoint, map_location="cpu", weights_only=False)
    new_checkpoint = torch.load(args.new_checkpoint, map_location="cpu", weights_only=False)
    domain = new_checkpoint.get("domain")
    spec = new_checkpoint.get("spec")
    if domain is None or spec is None:
        domain, spec = east_asia_025_spec()

    old_model = OriginalDilatedRegionalAIFS(domain, spec).to(device)
    old_model.load_state_dict(old_checkpoint["model"], strict=True)
    new_model = build_real_aifs(domain, spec, new_checkpoint["model_config"]).to(device)
    new_model.load_state_dict(new_checkpoint["model"], strict=True)
    old_model.eval()
    new_model.eval()
    return domain, spec, old_checkpoint, new_checkpoint, old_model, new_model


def evaluate_model(
    name: str,
    model: nn.Module,
    checkpoint: dict,
    data_path: str,
    date: str,
    max_lead_hours: int,
    variables: list[str],
    region_slices: dict[str, tuple[int, int, int, int]],
    device: torch.device,
) -> tuple[np.datetime64, list[dict[str, object]]]:
    stats = NormalizationStats(checkpoint["stats_mean"], checkpoint["stats_std"])
    dataset = AnalysisDataset(data_path, model.domain, model.spec, stats=stats)
    init_idx, init_time = find_time_index(dataset.times, date)
    history_states = [
        dataset._read_state(init_idx - model.spec.history + 1 + offset)
        for offset in range(model.spec.history)
    ]
    history = torch.stack(history_states).unsqueeze(0).to(device)
    with torch.no_grad():
        if name == "new_explicit_graph":
            forecast = model.differentiable_rollout(
                history,
                max_lead_hours,
                boundary_provider=PersistenceBoundaryProvider(),
            )
        else:
            forecast = model.differentiable_rollout(history, max_lead_hours)

    rows: list[dict[str, object]] = []
    for lead in range(1, max_lead_hours + 1):
        truth = dataset._read_state(init_idx + lead).numpy()
        for variable in variables:
            index = channel_index(model.spec, variable)
            mean = float(stats.mean[index, 0, 0])
            std = float(stats.std[index, 0, 0])
            predicted_raw = forecast[0, lead - 1, index].cpu().numpy() * std + mean
            truth_raw = truth[index] * std + mean
            predicted, unit = display_units(variable, predicted_raw)
            observed, _ = display_units(variable, truth_raw)
            for region, (y0, y1, x0, x1) in region_slices.items():
                error = predicted[y0:y1, x0:x1] - observed[y0:y1, x0:x1]
                rows.append(
                    {
                        "model": name,
                        "region": region,
                        "variable": variable,
                        "unit": unit,
                        "lead_hours": lead,
                        "rmse": float(np.sqrt(np.mean(error**2))),
                        "bias": float(np.mean(error)),
                    }
                )
    return init_time, rows


def plot_comparison(
    rows: list[dict[str, object]],
    variables: list[str],
    regions: list[str],
    init_time: np.datetime64,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 7.4), squeeze=False)
    model_styles = {
        "original_dilated_cnn": ("--", "o"),
        "new_explicit_graph": ("-", "s"),
    }
    for axis, variable in zip(axes.flat, variables):
        unit = next(str(row["unit"]) for row in rows if row["variable"] == variable)
        for model, (line_style, marker) in model_styles.items():
            for region in regions:
                selected = [
                    row
                    for row in rows
                    if row["model"] == model
                    and row["region"] == region
                    and row["variable"] == variable
                ]
                label = f"{'old CNN' if model.startswith('original') else 'new graph'} / {region}"
                axis.plot(
                    [int(row["lead_hours"]) for row in selected],
                    [float(row["rmse"]) for row in selected],
                    linestyle=line_style,
                    marker=marker,
                    markevery=[0, 5, 11, 23],
                    markersize=3,
                    color=REGION_COLORS.get(region, "C7"),
                    linewidth=1.8,
                    alpha=0.95 if model == "new_explicit_graph" else 0.65,
                    label=label,
                )
        axis.set_title(variable)
        axis.set_xlabel("Lead time [h]")
        axis.set_ylabel(f"RMSE [{unit}]" if unit else "RMSE")
        axis.set_xticks([1, 6, 12, 18, 24])
        axis.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f"Old dilated CNN vs new explicit graph — init {init_time}", y=0.995)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.958),
        ncol=4,
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.885])
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    domain, spec, old_checkpoint, new_checkpoint, old_model, new_model = load_models(args, device)
    lats, lons = (coordinate.numpy() for coordinate in domain.coordinates())
    region_slices = {
        name: region_indices(lats, lons, REGIONS[name])
        for name in args.regions
    }
    init_time, old_rows = evaluate_model(
        "original_dilated_cnn",
        old_model,
        old_checkpoint,
        args.data,
        args.date,
        args.max_lead_hours,
        args.variables,
        region_slices,
        device,
    )
    new_time, new_rows = evaluate_model(
        "new_explicit_graph",
        new_model,
        new_checkpoint,
        args.data,
        args.date,
        args.max_lead_hours,
        args.variables,
        region_slices,
        device,
    )
    if new_time != init_time:
        raise RuntimeError(f"Model initialization times differ: {init_time} vs {new_time}")
    rows = old_rows + new_rows
    tag = str(init_time).replace(":", "").replace("-", "")[:13]
    csv_path = args.output_dir / f"model_comparison_{tag}.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_path = args.output_dir / f"model_comparison_{tag}.png"
    plot_comparison(rows, args.variables, args.regions, init_time, plot_path)
    print(f"device={device} init={init_time}")
    print(f"old_parameters={sum(parameter.numel() for parameter in old_model.parameters())}")
    print(f"new_parameters={sum(parameter.numel() for parameter in new_model.parameters())}")
    print(f"saved {csv_path}")
    print(f"saved {plot_path}")


if __name__ == "__main__":
    main()
