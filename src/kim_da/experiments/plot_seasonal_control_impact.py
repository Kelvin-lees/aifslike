#!/usr/bin/env python3
"""Plot mean forecast impact by lead time for fixed seasonal case sets.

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
    - PYTHONPATH=src python3 -m kim_da.experiments.plot_seasonal_control_impact
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SEASON_DIRECTORIES = {
    "spring": "spring_multivariate",
    "summer": "summer_multivariate",
    "autumn": "autumn_multivariate",
    "winter": "winter_multivariate",
}
SEASON_LABELS = {
    "spring": "Spring (May 2026)",
    "summer": "Summer (Jul–Aug 2025)",
    "autumn": "Autumn (Sep–Nov 2025)",
    "winter": "Winter (Dec 2025)",
}
CONFIGURATIONS = {
    "ztquv": "z, t, q, u, v",
    "tq": "t, q",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot seasonal 4D-Var forecast RMSE impact with bootstrap intervals."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("forecasts/final_cases"),
    )
    parser.add_argument(
        "--seasons",
        nargs="+",
        choices=tuple(SEASON_DIRECTORIES),
        default=list(SEASON_DIRECTORIES),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("forecasts/final_cases/four_season_multivariate_control_impact.png"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20_260_818)
    return parser.parse_args()


def load_impacts(input_root: Path, season: str, configuration: str) -> np.ndarray:
    directory = input_root / SEASON_DIRECTORIES[season] / configuration
    paths = sorted(directory.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No JSON results found in {directory}")

    rows = []
    for path in paths:
        result = json.loads(path.read_text(encoding="utf-8"))
        metrics = result["metrics"]
        if len(metrics) != 25 or [item["lead_hours"] for item in metrics] != list(range(25)):
            raise ValueError(f"Expected T+0..T+24 metrics in {path}")
        rows.append([item["impact_percent"] for item in metrics])
    return np.asarray(rows, dtype=np.float64)


def bootstrap_interval(
    values: np.ndarray,
    *,
    samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    indices = rng.integers(0, values.shape[0], size=(samples, values.shape[0]))
    bootstrap_means = values[indices].mean(axis=1)
    low, high = np.quantile(bootstrap_means, [0.025, 0.975], axis=0)
    return low, high


def main() -> None:
    args = parse_args()
    if args.bootstrap_samples <= 0:
        raise ValueError("--bootstrap-samples must be positive")

    rng = np.random.default_rng(args.seed)
    if len(args.seasons) == 4:
        nrows, ncols, figsize = 2, 2, (10.0, 8.0)
    else:
        nrows, ncols, figsize = 1, len(args.seasons), (4.7 * len(args.seasons), 4.5)
    figure, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    colors = {"ztquv": "#2864dc", "tq": "#db6b28"}
    leads = np.arange(25)

    flat_axes = axes.ravel()
    for axis, season in zip(flat_axes, args.seasons):
        for configuration, label in CONFIGURATIONS.items():
            values = load_impacts(args.input_root, season, configuration)
            mean = values.mean(axis=0)
            low, high = bootstrap_interval(
                values,
                samples=args.bootstrap_samples,
                rng=rng,
            )
            color = colors[configuration]
            axis.fill_between(leads, low, high, color=color, alpha=0.14, linewidth=0)
            axis.plot(leads, mean, color=color, linewidth=2.2, label=f"{label} (n={len(values)})")
            axis.scatter([24], [mean[24]], color=color, s=22, zorder=3)
            axis.annotate(
                f"{mean[24]:+.3f}%",
                (24, mean[24]),
                xytext=(-5, 8 if configuration == "ztquv" else -14),
                textcoords="offset points",
                ha="right",
                fontsize=8,
            )

        axis.axhline(0.0, color="black", linewidth=0.9)
        axis.set_title(SEASON_LABELS[season])
        axis.set_xticks([0, 6, 12, 18, 24])
        axis.set_xlim(0, 24)
        axis.grid(axis="y", alpha=0.22)
        axis.set_xlabel("Forecast lead time (h)")

    for index, axis in enumerate(flat_axes):
        if index >= len(args.seasons):
            axis.set_visible(False)
        elif index % ncols == 0:
            axis.set_ylabel("RMSE impact (%) — positive is improvement")
    flat_axes[0].legend(frameon=False, loc="upper right")
    figure.suptitle("4D-Var forecast impact by control-variable set", fontsize=13)
    figure.text(0.5, 0.01, "Lines: case mean · Shading: case-bootstrap 95% interval", ha="center", fontsize=9)
    figure.tight_layout(rect=(0, 0.04, 1, 0.95))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
