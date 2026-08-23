#!/usr/bin/env python3
"""Plot seasonal 4D-Var improvement for B choices and control-variable sets.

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
    - PYTHONPATH=src python3 -m kim_da.experiments.plot_balanced_seasonal_impact
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SEASONS = ("spring", "summer", "autumn", "winter")
SEASON_LABELS = {
    "spring": "Spring (Mar–May 2026)",
    "summer": "Summer (Jun–Aug 2025)",
    "autumn": "Autumn (Sep–Nov 2025)",
    "winter": "Winter (Dec 2025–Feb 2026)",
}
BACKGROUNDS = ("diagonal", "forecast_error")
CONTROLS = ("ztquv", "tq")
SERIES_LABELS = {
    ("diagonal", "ztquv"): "Diagonal B · z,t,q,u,v",
    ("diagonal", "tq"): "Diagonal B · t,q",
    ("forecast_error", "ztquv"): "Forecast-error B · z,t,q,u,v",
    ("forecast_error", "tq"): "Forecast-error B · t,q",
}
SERIES_COLORS = {
    ("diagonal", "ztquv"): "#6d7280",
    ("diagonal", "tq"): "#6d7280",
    ("forecast_error", "ztquv"): "#2375d8",
    ("forecast_error", "tq"): "#d94b45",
}
SERIES_STYLES = {
    "ztquv": ("-", "o"),
    "tq": ("--", "s"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot balanced seasonal 4D-Var RMSE improvement by lead time."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("forecasts/final_cases_balanced_b2024"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "forecasts/final_cases_balanced_b2024/"
            "balanced_four_season_b_control_impact.png"
        ),
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path(
            "forecasts/final_cases_balanced_b2024/"
            "balanced_four_season_b_control_impact.pdf"
        ),
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path(
            "forecasts/final_cases_balanced_b2024/"
            "balanced_four_season_b_control_impact.json"
        ),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20_260_823)
    return parser.parse_args()


def load_impacts(
    input_root: Path,
    season: str,
    background: str,
    control: str,
) -> np.ndarray:
    directory = input_root / season / background / control
    paths = sorted(directory.glob("*.json"))
    if len(paths) != 9:
        raise ValueError(f"Expected 9 case results in {directory}, found {len(paths)}")

    rows: list[list[float]] = []
    for path in paths:
        result = json.loads(path.read_text(encoding="utf-8"))
        metrics = result["metrics"]
        leads = [item["lead_hours"] for item in metrics]
        if leads != list(range(25)):
            raise ValueError(f"Expected T+0..T+24 metrics in {path}")
        rows.append([float(item["impact_percent"]) for item in metrics])
    values = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite improvement value in {directory}")
    return values


def bootstrap_interval(
    values: np.ndarray,
    *,
    samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    indices = rng.integers(0, values.shape[0], size=(samples, values.shape[0]))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975], axis=0)
    return low, high


def summarize(args: argparse.Namespace) -> dict[str, object]:
    rng = np.random.default_rng(args.seed)
    series: dict[str, dict[str, object]] = {}
    for season in SEASONS:
        season_data: dict[str, object] = {}
        for background in BACKGROUNDS:
            for control in CONTROLS:
                values = load_impacts(args.input_root, season, background, control)
                low, high = bootstrap_interval(
                    values,
                    samples=args.bootstrap_samples,
                    rng=rng,
                )
                key = f"{background}_{control}"
                season_data[key] = {
                    "n": int(values.shape[0]),
                    "mean": values.mean(axis=0).round(6).tolist(),
                    "ci_low": low.round(6).tolist(),
                    "ci_high": high.round(6).tolist(),
                    "positive_cases_t24": int(np.sum(values[:, 24] > 0.0)),
                }
        series[season] = season_data
    return {
        "metric": "RMSE improvement relative to background (%)",
        "lead_hours": list(range(25)),
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.seed,
        "seasons": series,
    }


def plot(summary: dict[str, object], output: Path, pdf: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.5,
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), sharex=True, sharey=True)
    leads = np.asarray(summary["lead_hours"], dtype=np.float64)
    season_data = summary["seasons"]

    for axis, season in zip(axes.ravel(), SEASONS):
        for background in BACKGROUNDS:
            for control in CONTROLS:
                item = season_data[season][f"{background}_{control}"]
                mean = np.asarray(item["mean"])
                low = np.asarray(item["ci_low"])
                high = np.asarray(item["ci_high"])
                color = SERIES_COLORS[(background, control)]
                linestyle, marker = SERIES_STYLES[control]
                axis.fill_between(leads, low, high, color=color, alpha=0.09, linewidth=0)
                axis.plot(
                    leads,
                    mean,
                    color=color,
                    linestyle=linestyle,
                    linewidth=2.0,
                    marker=marker,
                    markevery=6,
                    markersize=4.0,
                    markerfacecolor="white",
                    markeredgewidth=1.2,
                    label=SERIES_LABELS[(background, control)],
                )

        axis.axhline(0.0, color="#222222", linewidth=0.8, zorder=0)
        axis.set_title(SEASON_LABELS[season])
        axis.set_xticks([0, 6, 12, 18, 24])
        axis.set_xlim(0, 24)
        axis.grid(axis="y", color="#d7d9de", linewidth=0.6)
        axis.set_xlabel("Forecast lead time (h)")

    axes[0, 0].set_ylabel("RMSE improvement (%)")
    axes[1, 0].set_ylabel("RMSE improvement (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        ncol=2,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
    )
    figure.suptitle("Balanced seasonal 4D-Var forecast improvement", y=0.995, fontsize=14)
    figure.text(
        0.5,
        0.015,
        "Each line is the 9-case mean; shading is the case-bootstrap 95% interval. "
        "Positive values indicate lower RMSE than the background forecast.",
        ha="center",
        fontsize=8.7,
    )
    figure.tight_layout(rect=(0.03, 0.045, 1, 0.91))

    output.parent.mkdir(parents=True, exist_ok=True)
    pdf.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight")
    figure.savefig(pdf, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.bootstrap_samples <= 0:
        raise ValueError("--bootstrap-samples must be positive")
    summary = summarize(args)
    plot(summary, args.output, args.pdf)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"saved={args.output}")
    print(f"saved={args.pdf}")
    print(f"saved={args.summary_json}")


if __name__ == "__main__":
    main()
