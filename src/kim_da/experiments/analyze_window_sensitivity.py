#!/usr/bin/env python3
"""Summarize paired 1/3/6-hour 4D-Var window experiments.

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
    - PYTHONPATH=src python3 -m kim_da.experiments.analyze_window_sensitivity
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


WINDOWS = (1, 3, 6)
SEASONS = ("winter", "spring", "summer")
SEASON_LABELS = {
    "winter": "Winter (Jan–Feb 2026)",
    "spring": "Spring (Mar–May 2026)",
    "summer": "Summer (Jun–Aug 2026)",
}
WINDOW_COLORS = {1: "#4c78a8", 3: "#f58518", 6: "#54a24b"}
WINDOW_MARKERS = {1: "o", 3: "s", 6: "^"}
HEADLINE_LEADS = (0, 6, 12, 24)
VARIABLES = ("z", "t", "q", "u", "v")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze paired 2026 independent-case assimilation-window tests."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("configs/independent_test_cases_2026.csv"),
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("forecasts/independent_2026_window_sensitivity"),
    )
    parser.add_argument(
        "--background", choices=("forecast_error",), default="forecast_error"
    )
    parser.add_argument("--control", choices=("ztquv",), default="ztquv")
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20_260_823)
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path(
            "forecasts/independent_2026_window_sensitivity/"
            "window_sensitivity_summary.json"
        ),
    )
    parser.add_argument(
        "--case-csv",
        type=Path,
        default=Path(
            "forecasts/independent_2026_window_sensitivity/"
            "window_sensitivity_cases.csv"
        ),
    )
    parser.add_argument(
        "--comparison-csv",
        type=Path,
        default=Path(
            "forecasts/independent_2026_window_sensitivity/"
            "window_sensitivity_paired_comparisons.csv"
        ),
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path(
            "forecasts/independent_2026_window_sensitivity/"
            "window_sensitivity_overall.png"
        ),
    )
    parser.add_argument(
        "--seasonal-plot",
        type=Path,
        default=Path(
            "forecasts/independent_2026_window_sensitivity/"
            "window_sensitivity_by_season.png"
        ),
    )
    return parser.parse_args()


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    counts = Counter(row["case_id"] for row in rows)
    duplicates = sorted(case_id for case_id, count in counts.items() if count != 1)
    if duplicates:
        raise ValueError(f"Manifest case IDs must be unique: {duplicates}")
    unknown = sorted({row["season"] for row in rows} - set(SEASONS))
    if unknown:
        raise ValueError(f"Unsupported seasons in manifest: {unknown}")
    return rows


def result_path(
    root: Path,
    row: dict[str, str],
    window: int,
    background: str,
    control: str,
) -> Path:
    stem = f"{row['case_id']}_{control}_{background}_w{window:02d}h.json"
    return root / f"window_{window:02d}h" / row["season"] / background / control / stem


def validate_result(
    result: dict[str, Any],
    row: dict[str, str],
    window: int,
    background: str,
    control: str,
    path: Path,
) -> None:
    expected_time = row["init_time_utc"].removesuffix("Z") + ".000000000"
    checks = {
        "case_id": result.get("case_id") == row["case_id"],
        "analysis_time": result.get("analysis_time") == expected_time,
        "evaluation_role": result.get("evaluation_role") == "independent_test",
        "window_steps": result.get("window_steps") == window,
        "forecast_steps": result.get("forecast_steps") == 24,
        "control_variables": control == "ztquv"
        and result.get("control_variables") == list(VARIABLES),
        "background_type": result.get("background_error", {}).get("type")
        == background,
        "withheld_not_in_cost": result.get("observation_partition", {}).get(
            "withheld_used_in_cost_function"
        )
        is False,
        "metrics": [item.get("lead_hours") for item in result.get("metrics", [])]
        == list(range(25)),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"Invalid result {path}: {failed}")
    costs = result.get("cost_history", [])
    if len(costs) < 2 or not all(math.isfinite(float(value)) for value in costs):
        raise ValueError(f"Invalid cost history in {path}")


def load_results(args: argparse.Namespace) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    manifest = load_manifest(args.manifest)
    for row in manifest:
        for window in WINDOWS:
            path = result_path(
                args.input_root, row, window, args.background, args.control
            )
            if not path.exists():
                raise FileNotFoundError(f"Missing experiment result: {path}")
            result = json.loads(path.read_text(encoding="utf-8"))
            validate_result(
                result, row, window, args.background, args.control, path
            )
            metrics = result["metrics"]
            holdout = result["observation_departures"]["withheld"]["aggregate"]
            costs = np.asarray(result["cost_history"], dtype=np.float64)
            record = {
                "case_id": row["case_id"],
                "season": row["season"],
                "init_time_utc": row["init_time_utc"],
                "window_hours": window,
                "forecast_impact": np.asarray(
                    [item["impact_percent"] for item in metrics], dtype=np.float64
                ),
                "variable_impact": {
                    variable: np.asarray(
                        [item["variables"][variable]["impact_percent"] for item in metrics],
                        dtype=np.float64,
                    )
                    for variable in VARIABLES
                },
                "holdout_ob": float(holdout["o_minus_b_normalized_rms"]),
                "holdout_oa": float(holdout["o_minus_a_normalized_rms"]),
                "holdout_improvement": float(
                    holdout["normalized_rms_improvement_percent"]
                ),
                "cost_reduction_percent": float(
                    100.0 * (costs[0] - costs[-1]) / max(costs[0], 1e-12)
                ),
                "scalar_observations": int(result["scalar_observations"]),
                "validation_scalar_observations": int(
                    result["validation_scalar_observations"]
                ),
                "checkpoint": result["checkpoint"],
                "background_stats": result["background_error"]["statistics_path"],
                "seed": int(result["observation_partition"]["seed"]),
            }
            if not np.isfinite(record["forecast_impact"]).all():
                raise ValueError(f"Non-finite forecast impact in {path}")
            records.append(record)

    for case_id in {record["case_id"] for record in records}:
        paired = [record for record in records if record["case_id"] == case_id]
        if {record["window_hours"] for record in paired} != set(WINDOWS):
            raise ValueError(f"Incomplete paired windows for {case_id}")
        for key in ("checkpoint", "background_stats", "seed"):
            if len({record[key] for record in paired}) != 1:
                raise ValueError(f"Paired {key} differs for {case_id}")
    return records


def bootstrap_interval(
    values: np.ndarray,
    samples: int,
    rng: np.random.Generator,
    strata: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if strata is None:
        indices = rng.integers(0, values.shape[0], size=(samples, values.shape[0]))
        means = values[indices].mean(axis=1)
    else:
        strata = np.asarray(strata)
        if len(strata) != values.shape[0]:
            raise ValueError("Bootstrap strata must match the first value dimension")
        means = np.zeros((samples, *values.shape[1:]), dtype=np.float64)
        for stratum in np.unique(strata):
            positions = np.flatnonzero(strata == stratum)
            indices = rng.integers(
                0, len(positions), size=(samples, len(positions))
            )
            means += (
                values[positions[indices]].mean(axis=1)
                * len(positions)
                / values.shape[0]
            )
    low, high = np.quantile(means, [0.025, 0.975], axis=0)
    return low, high


def summarize_values(
    values: np.ndarray,
    samples: int,
    rng: np.random.Generator,
    strata: np.ndarray | None = None,
) -> dict[str, Any]:
    low, high = bootstrap_interval(values, samples, rng, strata)
    return {
        "n": int(values.shape[0]),
        "mean": np.asarray(values.mean(axis=0)).round(6).tolist(),
        "sample_std": np.asarray(values.std(axis=0, ddof=1)).round(6).tolist(),
        "ci_low": np.asarray(low).round(6).tolist(),
        "ci_high": np.asarray(high).round(6).tolist(),
    }


def records_for(
    records: list[dict[str, Any]], window: int, season: str | None = None
) -> list[dict[str, Any]]:
    return [
        record
        for record in records
        if record["window_hours"] == window
        and (season is None or record["season"] == season)
    ]


def build_summary(args: argparse.Namespace, records: list[dict[str, Any]]) -> dict[str, Any]:
    rng = np.random.default_rng(args.seed)
    groups: dict[str, Any] = {}
    groups_to_summarize = [("overall", None), *((item, item) for item in SEASONS)]
    for group_name, season in groups_to_summarize:
        window_summaries: dict[str, Any] = {}
        for window in WINDOWS:
            selected = records_for(records, window, season)
            strata = (
                np.asarray([record["season"] for record in selected])
                if season is None
                else None
            )
            impacts = np.stack([record["forecast_impact"] for record in selected])
            holdout = np.asarray(
                [record["holdout_improvement"] for record in selected], dtype=np.float64
            )
            costs = np.asarray(
                [record["cost_reduction_percent"] for record in selected], dtype=np.float64
            )
            window_summaries[str(window)] = {
                "forecast_impact_percent": summarize_values(
                    impacts, args.bootstrap_samples, rng, strata
                ),
                "holdout_normalized_rms_improvement_percent": summarize_values(
                    holdout, args.bootstrap_samples, rng, strata
                ),
                "cost_reduction_percent": summarize_values(
                    costs, args.bootstrap_samples, rng, strata
                ),
                "positive_cases_t24": int(np.sum(impacts[:, 24] > 0.0)),
                "positive_holdout_cases": int(np.sum(holdout > 0.0)),
                "mean_holdout_ob_normalized_rms": float(
                    np.mean([record["holdout_ob"] for record in selected])
                ),
                "mean_holdout_oa_normalized_rms": float(
                    np.mean([record["holdout_oa"] for record in selected])
                ),
                "scalar_observations_per_case": sorted(
                    {record["scalar_observations"] for record in selected}
                ),
            }
        groups[group_name] = window_summaries

    comparisons: list[dict[str, Any]] = []
    indexed = {
        (record["case_id"], record["window_hours"]): record for record in records
    }
    case_ids = sorted({record["case_id"] for record in records})
    case_strata = np.asarray([indexed[(case_id, 1)]["season"] for case_id in case_ids])
    for longer, shorter in ((3, 1), (6, 1), (6, 3)):
        for metric, lead in (("forecast_t0", 0), ("forecast_t6", 6),
                             ("forecast_t12", 12), ("forecast_t24", 24)):
            values = np.asarray(
                [
                    indexed[(case_id, longer)]["forecast_impact"][lead]
                    - indexed[(case_id, shorter)]["forecast_impact"][lead]
                    for case_id in case_ids
                ],
                dtype=np.float64,
            )
            low, high = bootstrap_interval(
                values, args.bootstrap_samples, rng, case_strata
            )
            comparisons.append(
                {
                    "comparison": f"{longer}h-{shorter}h",
                    "metric": metric,
                    "n": len(values),
                    "mean_difference_percentage_points": float(values.mean()),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "positive_cases": int(np.sum(values > 0.0)),
                }
            )
        values = np.asarray(
            [
                indexed[(case_id, longer)]["holdout_improvement"]
                - indexed[(case_id, shorter)]["holdout_improvement"]
                for case_id in case_ids
            ],
            dtype=np.float64,
        )
        low, high = bootstrap_interval(
            values, args.bootstrap_samples, rng, case_strata
        )
        comparisons.append(
            {
                "comparison": f"{longer}h-{shorter}h",
                "metric": "holdout",
                "n": len(values),
                "mean_difference_percentage_points": float(values.mean()),
                "ci_low": float(low),
                "ci_high": float(high),
                "positive_cases": int(np.sum(values > 0.0)),
            }
        )

    variable_summary: dict[str, Any] = {}
    for window in WINDOWS:
        selected = records_for(records, window)
        variable_summary[str(window)] = {
            variable: {
                str(lead): float(
                    np.mean([record["variable_impact"][variable][lead] for record in selected])
                )
                for lead in HEADLINE_LEADS
            }
            for variable in VARIABLES
        }

    first = records[0]
    return {
        "experiment": "2026 independent-case assimilation-window sensitivity",
        "manifest": str(args.manifest),
        "input_root": str(args.input_root),
        "background": args.background,
        "control": args.control,
        "windows_hours": list(WINDOWS),
        "forecast_leads_hours": list(range(25)),
        "case_count": len(case_ids),
        "case_counts_by_season": dict(Counter(record["season"] for record in records if record["window_hours"] == 1)),
        "paired_design": True,
        "checkpoint": first["checkpoint"],
        "background_stats": first["background_stats"],
        "observation_seed": first["seed"],
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.seed,
        "overall_bootstrap": "season-stratified paired case bootstrap",
        "groups": groups,
        "paired_comparisons": comparisons,
        "variable_impact_percent": variable_summary,
    }


def write_case_csv(path: Path, records: list[dict[str, Any]]) -> None:
    fieldnames = [
        "case_id", "season", "init_time_utc", "window_hours",
        "scalar_observations", "validation_scalar_observations",
        "cost_reduction_percent", "holdout_ob_normalized_rms",
        "holdout_oa_normalized_rms", "holdout_improvement_percent",
        "forecast_impact_t0_percent", "forecast_impact_t6_percent",
        "forecast_impact_t12_percent", "forecast_impact_t24_percent",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "case_id": record["case_id"],
                    "season": record["season"],
                    "init_time_utc": record["init_time_utc"],
                    "window_hours": record["window_hours"],
                    "scalar_observations": record["scalar_observations"],
                    "validation_scalar_observations": record["validation_scalar_observations"],
                    "cost_reduction_percent": f"{record['cost_reduction_percent']:.8f}",
                    "holdout_ob_normalized_rms": f"{record['holdout_ob']:.8f}",
                    "holdout_oa_normalized_rms": f"{record['holdout_oa']:.8f}",
                    "holdout_improvement_percent": f"{record['holdout_improvement']:.8f}",
                    **{
                        f"forecast_impact_t{lead}_percent": f"{record['forecast_impact'][lead]:.8f}"
                        for lead in HEADLINE_LEADS
                    },
                }
            )


def write_comparison_csv(path: Path, comparisons: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(comparisons[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(comparisons)


def plot_overall(summary: dict[str, Any], output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    leads = np.asarray(summary["forecast_leads_hours"])
    overall = summary["groups"]["overall"]
    for window in WINDOWS:
        item = overall[str(window)]["forecast_impact_percent"]
        mean = np.asarray(item["mean"])
        low = np.asarray(item["ci_low"])
        high = np.asarray(item["ci_high"])
        color = WINDOW_COLORS[window]
        axes[0].fill_between(leads, low, high, color=color, alpha=0.12, linewidth=0)
        axes[0].plot(
            leads, mean, color=color, marker=WINDOW_MARKERS[window], markevery=6,
            markerfacecolor="white", linewidth=2, label=f"{window} h window",
        )
    axes[0].axhline(0, color="#222222", linewidth=0.8)
    axes[0].set(xlabel="Forecast lead time (h)", ylabel="RMSE improvement (%)")
    axes[0].set_xticks([0, 6, 12, 18, 24])
    axes[0].grid(axis="y", color="#d7d9de", linewidth=0.6)
    axes[0].legend(frameon=False)

    means, lows, highs = [], [], []
    for window in WINDOWS:
        item = overall[str(window)]["holdout_normalized_rms_improvement_percent"]
        means.append(float(item["mean"]))
        lows.append(float(item["ci_low"]))
        highs.append(float(item["ci_high"]))
    axes[1].bar(
        [str(window) for window in WINDOWS], means,
        color=[WINDOW_COLORS[window] for window in WINDOWS], alpha=0.8,
    )
    axes[1].errorbar(
        range(len(WINDOWS)), means,
        yerr=[np.asarray(means) - np.asarray(lows), np.asarray(highs) - np.asarray(means)],
        fmt="none", ecolor="#222222", capsize=4, linewidth=1,
    )
    axes[1].axhline(0, color="#222222", linewidth=0.8)
    axes[1].set(xlabel="Assimilation window (h)", ylabel="Withheld O−A improvement (%)")
    axes[1].grid(axis="y", color="#d7d9de", linewidth=0.6)
    figure.suptitle("2026 independent cases: 4D-Var window sensitivity (n=24)")
    figure.text(
        0.5, 0.01,
        "Mean and season-stratified case-bootstrap 95% interval; "
        "forecast-error B and z,t,q,u,v control fixed.",
        ha="center", fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.94))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_seasons(summary: dict[str, Any], output: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(13.2, 4.8), sharex=True, sharey=True)
    leads = np.asarray(summary["forecast_leads_hours"])
    for axis, season in zip(axes, SEASONS):
        for window in WINDOWS:
            item = summary["groups"][season][str(window)]["forecast_impact_percent"]
            mean = np.asarray(item["mean"])
            low = np.asarray(item["ci_low"])
            high = np.asarray(item["ci_high"])
            color = WINDOW_COLORS[window]
            axis.fill_between(leads, low, high, color=color, alpha=0.1, linewidth=0)
            axis.plot(
                leads, mean, color=color, marker=WINDOW_MARKERS[window], markevery=6,
                markerfacecolor="white", linewidth=1.8, label=f"{window} h",
            )
        axis.axhline(0, color="#222222", linewidth=0.8)
        axis.set_title(SEASON_LABELS[season])
        axis.set_xlabel("Forecast lead time (h)")
        axis.set_xticks([0, 6, 12, 18, 24])
        axis.grid(axis="y", color="#d7d9de", linewidth=0.6)
    axes[0].set_ylabel("RMSE improvement (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
    )
    figure.suptitle("Window sensitivity by season", y=0.99)
    figure.tight_layout(rect=(0, 0, 1, 0.82))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.bootstrap_samples <= 0:
        raise ValueError("--bootstrap-samples must be positive")
    records = load_results(args)
    summary = build_summary(args, records)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_case_csv(args.case_csv, records)
    write_comparison_csv(args.comparison_csv, summary["paired_comparisons"])
    plot_overall(summary, args.plot)
    plot_seasons(summary, args.seasonal_plot)
    for path in (
        args.summary_json, args.case_csv, args.comparison_csv,
        args.plot, args.seasonal_plot,
    ):
        print(f"saved={path}")


if __name__ == "__main__":
    main()
