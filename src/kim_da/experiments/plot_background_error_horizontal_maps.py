#!/usr/bin/env python3
"""Plot horizontal columns of the implemented forecast-error covariance B.

Dependencies:
  Runtime:
    - Python 3.9+
  Python packages:
    - numpy
    - torch
    - matplotlib
  External commands:
    - none
  Suggested environment modules:
    - module load python (site-dependent)
  Preflight checks:
    - python3 -c "import numpy, torch, matplotlib"
  Example:
    - PYTHONPATH=src python3 -m kim_da.experiments.plot_background_error_horizontal_maps \
        --stats forecasts/background_error/convergence/forecast_error_stats_6h_n180_2024_independent.npz \
        --level 500 --variables z t q u v
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from kim_da.real_world.background_error import ForecastErrorBackgroundTransform


PRESSURE_LEVELS_HPA = {1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot normalized self-correlation and covariance maps from exact B columns "
            "for selected pressure-level variables."
        )
    )
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--level", type=int, default=500)
    parser.add_argument(
        "--variables",
        nargs="+",
        default=["z", "t", "q", "u", "v"],
        choices=("z", "t", "q", "u", "v"),
    )
    parser.add_argument(
        "--control-variables",
        nargs="+",
        default=["z", "t", "q", "u", "v"],
        choices=("z", "t", "q", "u", "v"),
        help="Variables included in the multivariate transform used to form B=L L^T.",
    )
    parser.add_argument("--extent-grid", type=int, default=22)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "forecasts/background_error/figures/"
            "background_error_2024_independent_500hpa_horizontal_maps.png"
        ),
    )
    return parser.parse_args()


def pressure_channel(name: str) -> tuple[str, int] | None:
    match = re.fullmatch(r"([a-z]+)(\d+)", name)
    if match is None:
        return None
    variable, level_text = match.groups()
    level = int(level_text)
    if variable not in {"z", "t", "q", "u", "v"} or level not in PRESSURE_LEVELS_HPA:
        return None
    return variable, level


def load_channel_names(path: Path) -> list[str]:
    with np.load(path, allow_pickle=False) as data:
        if "channel_names" not in data.files:
            raise ValueError("Statistics do not contain channel_names.")
        return [str(value) for value in data["channel_names"]]


def covariance_column_maps(
    transform: ForecastErrorBackgroundTransform,
    source_indices: list[int],
    grid_size: int,
) -> list[np.ndarray]:
    """Return same-channel horizontal maps from exact columns of B=L L^T."""
    center = grid_size // 2
    maps: list[np.ndarray] = []
    for source_index in source_indices:
        control = torch.zeros(
            1,
            transform.standard_deviation.shape[0],
            grid_size,
            grid_size,
            dtype=torch.float32,
            requires_grad=True,
        )
        increment = transform(control)
        probe = increment[0, source_index, center, center]
        transpose_column = torch.autograd.grad(probe, control)[0]
        covariance_column = transform(transpose_column).detach()
        maps.append(covariance_column[0, source_index].cpu().numpy())
    return maps


def crop_center(field: np.ndarray, half_width: int) -> np.ndarray:
    center_y, center_x = np.asarray(field.shape) // 2
    return field[
        center_y - half_width : center_y + half_width + 1,
        center_x - half_width : center_x + half_width + 1,
    ]


def plot_maps(
    output: Path,
    variables: list[str],
    level: int,
    covariance_maps: list[np.ndarray],
    extent_grid: int,
    control_variables: list[str],
) -> None:
    covariance_maps = [crop_center(field, extent_grid) for field in covariance_maps]
    center = extent_grid
    center_variances = np.asarray([field[center, center] for field in covariance_maps])
    if not np.isfinite(center_variances).all() or np.any(center_variances <= 0):
        raise ValueError("B diagonal must be finite and positive.")
    correlations = [field / variance for field, variance in zip(covariance_maps, center_variances)]

    columns = len(variables)
    figure, axes = plt.subplots(2, columns, figsize=(3.25 * columns, 7.0), squeeze=False)
    image_extent = [
        -extent_grid - 0.5,
        extent_grid + 0.5,
        -extent_grid - 0.5,
        extent_grid + 0.5,
    ]
    top_image = None
    bottom_image = None
    covariance_max = float(center_variances.max())
    covariance_min = covariance_max * 1e-5

    for column, (variable, correlation, covariance, variance) in enumerate(
        zip(variables, correlations, covariance_maps, center_variances)
    ):
        top_axis = axes[0, column]
        top_image = top_axis.imshow(
            correlation,
            origin="lower",
            extent=image_extent,
            vmin=0,
            vmax=1,
            cmap="viridis",
            interpolation="nearest",
        )
        coordinates = np.arange(-extent_grid, extent_grid + 1)
        top_axis.contour(
            coordinates,
            coordinates,
            correlation,
            levels=[np.exp(-1), 0.5],
            colors=["white", "black"],
            linewidths=1.0,
        )
        top_axis.plot(0, 0, marker="+", color="red", markersize=8, markeredgewidth=1.5)
        top_axis.set_title(f"{variable.upper()}{level}\nBᵢᵢ(0)={variance:.4g}")
        top_axis.set_aspect("equal")
        top_axis.set_xlabel("x offset (grid)")
        if column == 0:
            top_axis.set_ylabel("y offset (grid)\nNormalized Bᵢᵢ(r)")

        bottom_axis = axes[1, column]
        masked_covariance = np.ma.masked_less_equal(covariance, 0)
        bottom_image = bottom_axis.imshow(
            masked_covariance,
            origin="lower",
            extent=image_extent,
            norm=LogNorm(vmin=covariance_min, vmax=covariance_max),
            cmap="magma",
            interpolation="nearest",
        )
        bottom_axis.plot(0, 0, marker="+", color="cyan", markersize=8, markeredgewidth=1.5)
        bottom_axis.set_aspect("equal")
        bottom_axis.set_xlabel("x offset (grid)")
        if column == 0:
            bottom_axis.set_ylabel("y offset (grid)\nBᵢᵢ(r), normalized units²")

    if top_image is None or bottom_image is None:
        raise ValueError("At least one variable is required.")
    top_colorbar_axis = figure.add_axes([0.91, 0.55, 0.012, 0.29])
    top_colorbar = figure.colorbar(top_image, cax=top_colorbar_axis)
    top_colorbar.set_label("Self-correlation")
    bottom_colorbar_axis = figure.add_axes([0.91, 0.13, 0.012, 0.29])
    bottom_colorbar = figure.colorbar(bottom_image, cax=bottom_colorbar_axis)
    bottom_colorbar.set_label("Self-covariance (normalized units², log scale)")
    controls = ", ".join(variable.upper() for variable in control_variables)
    figure.suptitle(
        f"Implemented B=L Lᵀ horizontal columns at {level} hPa "
        f"(active controls: {controls})"
    )
    figure.subplots_adjust(left=0.06, right=0.88, bottom=0.08, top=0.88, wspace=0.22, hspace=0.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.level not in PRESSURE_LEVELS_HPA:
        raise ValueError(f"Unsupported pressure level: {args.level}")
    if args.extent_grid < 1:
        raise ValueError("--extent-grid must be positive.")

    names = load_channel_names(args.stats)
    active_indices = [
        index
        for index, name in enumerate(names)
        if (parsed := pressure_channel(name)) is not None
        and parsed[0] in args.control_variables
    ]
    source_names = [f"{variable}{args.level}" for variable in args.variables]
    missing = [name for name in source_names if name not in names]
    if missing:
        raise ValueError(f"Requested channels are unavailable: {missing}")
    source_indices = [names.index(name) for name in source_names]

    transform = ForecastErrorBackgroundTransform.from_npz(
        args.stats,
        active_channels=active_indices,
    )
    minimum_size = 2 * (args.extent_grid + 2 * transform.radius) + 1
    covariance_maps = covariance_column_maps(transform, source_indices, minimum_size)
    plot_maps(
        args.output,
        args.variables,
        args.level,
        covariance_maps,
        args.extent_grid,
        args.control_variables,
    )
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
