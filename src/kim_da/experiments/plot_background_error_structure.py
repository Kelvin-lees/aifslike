#!/usr/bin/env python3
"""Visualize vertical and horizontal structure in forecast-error B statistics.

Dependencies:
  Runtime:
    - Python 3.9+
  Python packages:
    - numpy
    - matplotlib
  External commands:
    - none
  Suggested environment modules:
    - module load python (site-dependent)
  Preflight checks:
    - python3 -c "import numpy, matplotlib"
  Example:
    - PYTHONPATH=src python3 -m kim_da.experiments.plot_background_error_structure \
        --stats forecasts/background_error/convergence/forecast_error_stats_6h_n180_2024_independent.npz
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PRESSURE_VARIABLES = ("z", "t", "q", "u", "v")
PRESSURE_LEVELS_HPA = {1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50}
VARIABLE_COLORS = {
    "z": "#4477AA",
    "t": "#EE6677",
    "q": "#228833",
    "u": "#CCBB44",
    "v": "#66CCEE",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot vertical amplitudes, channel correlations, and horizontal scales."
    )
    parser.add_argument(
        "--stats",
        type=Path,
        required=True,
        help="Forecast-error B statistics in NPZ format.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("forecasts/background_error/figures"),
    )
    parser.add_argument(
        "--prefix",
        default="background_error_2024_independent",
    )
    return parser.parse_args()


def channel_variable(name: str) -> str:
    match = re.match(r"[a-z]+", name)
    if match is None:
        raise ValueError(f"Cannot parse channel name: {name}")
    return match.group(0)


def channel_level(name: str) -> float | None:
    match = re.search(r"(\d+)$", name)
    if match is None:
        return None
    level = int(match.group(1))
    return float(level) if level in PRESSURE_LEVELS_HPA else None


def channel_group_label(name: str) -> str:
    """Return a compact variable-block label without hiding surface-channel names."""
    if channel_level(name) is None:
        return name.upper()
    return channel_variable(name).upper()


def load_statistics(path: Path) -> dict[str, object]:
    with np.load(path, allow_pickle=False) as data:
        required = {
            "standard_deviation",
            "channel_correlation",
            "horizontal_sigma_grid",
            "channel_names",
            "metadata_json",
        }
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"Statistics are missing keys: {sorted(missing)}")
        result: dict[str, object] = {key: data[key].copy() for key in required}
    result["metadata"] = json.loads(str(np.asarray(result["metadata_json"]).item()))
    return result


def pressure_indices(names: list[str], variable: str) -> np.ndarray:
    indices = [
        index
        for index, name in enumerate(names)
        if channel_variable(name) == variable and channel_level(name) is not None
    ]
    return np.asarray(indices, dtype=int)


def style_pressure_axis(axis: plt.Axes, show_ylabel: bool = False) -> None:
    axis.set_yscale("log")
    axis.set_ylim(1050, 45)
    axis.set_yticks([1000, 850, 700, 500, 300, 200, 100, 50])
    axis.set_yticklabels(["1000", "850", "700", "500", "300", "200", "100", "50"])
    axis.grid(True, alpha=0.25)
    if show_ylabel:
        axis.set_ylabel("Pressure (hPa)")


def plot_vertical_amplitude(
    output: Path,
    names: list[str],
    standard_deviation: np.ndarray,
    metadata: dict[str, object],
) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(11.5, 8.0))
    for position, variable in enumerate(PRESSURE_VARIABLES):
        axis = axes.flat[position]
        indices = pressure_indices(names, variable)
        levels = np.asarray([channel_level(names[index]) for index in indices], dtype=float)
        values = standard_deviation[indices]
        axis.plot(values, levels, marker="o", color=VARIABLE_COLORS[variable], linewidth=2)
        axis.set_title(variable.upper())
        axis.set_xlabel("Normalized std. dev.")
        axis.set_xlim(left=0)
        style_pressure_axis(axis, show_ylabel=position % 3 == 0)

    surface_axis = axes.flat[-1]
    surface_indices = np.asarray(
        [
            index
            for index, name in enumerate(names)
            if channel_level(name) is None
        ],
        dtype=int,
    )
    surface_names = [names[index] for index in surface_indices]
    surface_values = standard_deviation[surface_indices]
    order = np.argsort(surface_values)
    surface_axis.barh(
        np.arange(len(order)),
        surface_values[order],
        color="#AA3377",
        alpha=0.85,
    )
    surface_axis.set_yticks(np.arange(len(order)), [surface_names[index] for index in order])
    surface_axis.set_xlabel("Normalized std. dev.")
    surface_axis.set_title("Surface / single-level channels")
    surface_axis.grid(True, axis="x", alpha=0.25)

    lead = metadata.get("forecast_lead_hours", "?")
    samples = metadata.get("samples", "?")
    figure.suptitle(
        f"Vertical background-error amplitude ({lead} h forecast errors, n={samples})"
    )
    figure.tight_layout()
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_channel_correlation(
    output: Path,
    names: list[str],
    channel_correlation: np.ndarray,
    metadata: dict[str, object],
) -> None:
    figure, axis = plt.subplots(figsize=(10.0, 8.5))
    image = axis.imshow(
        channel_correlation,
        vmin=-1,
        vmax=1,
        cmap="RdBu_r",
        interpolation="nearest",
        aspect="equal",
    )

    starts: list[int] = []
    centers: list[float] = []
    labels: list[str] = []
    previous = None
    for index, name in enumerate(names):
        label = channel_group_label(name)
        if label != previous:
            starts.append(index)
            labels.append(label)
            previous = label
    ends = starts[1:] + [len(names)]
    centers = [(start + end - 1) / 2 for start, end in zip(starts, ends)]
    for boundary in starts[1:]:
        axis.axhline(boundary - 0.5, color="0.25", linewidth=0.6)
        axis.axvline(boundary - 0.5, color="0.25", linewidth=0.6)
    axis.set_xticks(centers, labels, rotation=45, ha="right")
    axis.set_yticks(centers, labels)
    axis.set_xlabel("Channel")
    axis.set_ylabel("Channel")
    shrinkage = metadata.get("correlation_shrinkage", "?")
    axis.set_title(f"B channel-correlation structure (shrinkage={shrinkage})")
    colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Correlation")
    figure.tight_layout()
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)


def covariance_correlation(distance_grid: np.ndarray, sigma_grid: float) -> np.ndarray:
    """Approximate B correlation after convolving white control by Gaussian L."""
    return np.exp(-(distance_grid**2) / (4.0 * sigma_grid**2))


def plot_horizontal_structure(
    output: Path,
    names: list[str],
    horizontal_sigma_grid: np.ndarray,
    metadata: dict[str, object],
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(14.5, 5.4))
    sigma_ceiling = 1.0 / np.sqrt(-4.0 * np.log(0.98))

    profile_axis = axes[0]
    median_sigmas: dict[str, float] = {}
    for variable in PRESSURE_VARIABLES:
        indices = pressure_indices(names, variable)
        levels = np.asarray([channel_level(names[index]) for index in indices], dtype=float)
        values = horizontal_sigma_grid[indices]
        median_sigmas[variable] = float(np.median(values))
        profile_axis.plot(
            values,
            levels,
            marker="o",
            label=variable.upper(),
            color=VARIABLE_COLORS[variable],
            linewidth=1.8,
        )
    style_pressure_axis(profile_axis, show_ylabel=True)
    profile_axis.set_xlabel(r"Gaussian $\sigma$ (grid intervals)")
    profile_axis.set_title("Pressure-level length scales")
    profile_axis.set_xlim(left=0)
    profile_axis.axvline(
        sigma_ceiling, color="0.35", linestyle="--", linewidth=1, label="ρ₁ cap"
    )
    profile_axis.legend(frameon=False, ncol=2)

    surface_axis = axes[1]
    surface_indices = np.asarray(
        [
            index
            for index, name in enumerate(names)
            if channel_level(name) is None
        ],
        dtype=int,
    )
    surface_names = [names[index] for index in surface_indices]
    surface_values = horizontal_sigma_grid[surface_indices]
    order = np.argsort(surface_values)
    surface_axis.barh(
        np.arange(len(order)),
        surface_values[order],
        color="#AA3377",
        alpha=0.85,
    )
    surface_axis.set_yticks(np.arange(len(order)), [surface_names[index] for index in order])
    surface_axis.set_xlabel(r"Gaussian $\sigma$ (grid intervals)")
    surface_axis.set_title("Surface / single-level scales")
    surface_axis.set_xlim(left=0)
    surface_axis.grid(True, axis="x", alpha=0.25)
    surface_axis.axvline(sigma_ceiling, color="0.35", linestyle="--", linewidth=1)

    decay_axis = axes[2]
    distance = np.linspace(0, 12, 241)
    for variable in PRESSURE_VARIABLES:
        sigma = median_sigmas[variable]
        decay_axis.plot(
            distance,
            covariance_correlation(distance, sigma),
            label=f"{variable.upper()} (median σ={sigma:.2f})",
            color=VARIABLE_COLORS[variable],
            linewidth=2,
        )
    decay_axis.axhline(np.exp(-1), color="0.35", linestyle="--", linewidth=1)
    decay_axis.set_xlim(0, 12)
    decay_axis.set_ylim(0, 1.02)
    decay_axis.set_xlabel("Separation (grid intervals)")
    decay_axis.set_ylabel("Approximate B correlation")
    decay_axis.set_title("Horizontal correlation decay")
    decay_axis.grid(True, alpha=0.25)
    decay_axis.legend(frameon=False)

    figure.suptitle("Horizontal background-error structure (native-grid lag-one estimate)")
    figure.tight_layout()
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    statistics = load_statistics(args.stats)
    names = [str(value) for value in np.asarray(statistics["channel_names"])]
    standard_deviation = np.asarray(statistics["standard_deviation"], dtype=float)
    channel_correlation = np.asarray(statistics["channel_correlation"], dtype=float)
    horizontal_sigma_grid = np.asarray(statistics["horizontal_sigma_grid"], dtype=float)
    metadata = dict(statistics["metadata"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "vertical": args.output_dir / f"{args.prefix}_vertical.png",
        "channel_correlation": args.output_dir / f"{args.prefix}_channel_correlation.png",
        "horizontal": args.output_dir / f"{args.prefix}_horizontal.png",
    }
    plot_vertical_amplitude(outputs["vertical"], names, standard_deviation, metadata)
    plot_channel_correlation(
        outputs["channel_correlation"], names, channel_correlation, metadata
    )
    plot_horizontal_structure(outputs["horizontal"], names, horizontal_sigma_grid, metadata)
    for label, path in outputs.items():
        print(f"{label}={path}")


if __name__ == "__main__":
    main()
