#!/usr/bin/env python3
"""Select reproducible, month-balanced ordinary forecast cases.

Dependencies:
  Runtime:
    - Python 3.9+
  Python packages:
    - numpy
    - xarray
    - zarr
  External commands:
    - none
  Suggested environment modules:
    - module load python (site-dependent)
  Preflight checks:
    - python3 -c "import numpy, xarray, zarr"
  Example:
    - PYTHONPATH=src python3 -m kim_da.experiments.select_balanced_final_cases
    - PYTHONPATH=src python3 -m kim_da.experiments.select_balanced_final_cases --profile independent_summer_2026 --output configs/independent_summer_cases_2026.csv

The selector takes three cases from every calendar month in each meteorological
season. It removes the upper 20% of a within-month synoptic-impact composite,
then performs seeded stratified random sampling with a minimum time separation.
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr


CSV_HEADER = [
    "case_id",
    "init_time_utc",
    "season",
    "dataset_path",
    "split",
    "case_type",
    "locked",
    "selection_seed",
    "random_draw_order",
    "utc_hour",
    "min_separation_hours",
    "screening_score",
    "screening_cutoff",
    "high_impact_excluded",
    "high_impact_policy",
    "screening_rule",
    "screen_grid_stride",
    "background_lead_hours",
    "assimilation_window_hours",
    "forecast_lead_hours",
    "availability_note",
]


@dataclass(frozen=True)
class MonthSpec:
    season: str
    season_code: str
    case_year: int
    year: int
    month: int
    dataset_path: Path
    availability_note: str


MONTH_SPECS = (
    MonthSpec("spring", "SPR", 26, 2026, 3, Path("east_asia_1h_2026.zarr"), "spring_march_may_2026_balanced_3_per_month"),
    MonthSpec("spring", "SPR", 26, 2026, 4, Path("east_asia_1h_2026.zarr"), "spring_march_may_2026_balanced_3_per_month"),
    MonthSpec("spring", "SPR", 26, 2026, 5, Path("east_asia_1h_2026.zarr"), "spring_march_may_2026_balanced_3_per_month"),
    MonthSpec("summer", "SUM", 25, 2025, 6, Path("east_asia_1h_2025.zarr"), "summer_june_august_2025_balanced_3_per_month"),
    MonthSpec("summer", "SUM", 25, 2025, 7, Path("east_asia_1h_2025.zarr"), "summer_june_august_2025_balanced_3_per_month"),
    MonthSpec("summer", "SUM", 25, 2025, 8, Path("east_asia_1h_2025.zarr"), "summer_june_august_2025_balanced_3_per_month"),
    MonthSpec("autumn", "AUT", 25, 2025, 9, Path("east_asia_1h_2025.zarr"), "autumn_september_november_2025_balanced_3_per_month"),
    MonthSpec("autumn", "AUT", 25, 2025, 10, Path("east_asia_1h_2025.zarr"), "autumn_september_november_2025_balanced_3_per_month"),
    MonthSpec("autumn", "AUT", 25, 2025, 11, Path("east_asia_1h_2025.zarr"), "autumn_september_november_2025_balanced_3_per_month"),
    MonthSpec("winter", "WIN", 25, 2025, 12, Path("east_asia_1h_2025.zarr"), "winter_december_2025_february_2026_balanced_3_per_month"),
    MonthSpec("winter", "WIN", 25, 2026, 1, Path("east_asia_1h_2026.zarr"), "winter_december_2025_february_2026_balanced_3_per_month"),
    MonthSpec("winter", "WIN", 25, 2026, 2, Path("east_asia_1h_2026.zarr"), "winter_december_2025_february_2026_balanced_3_per_month"),
)

INDEPENDENT_SUMMER_2026_SPECS = (
    MonthSpec("summer", "SUM", 26, 2026, 6, Path("east_asia_1h_2026.zarr"), "independent_summer_june_august_2026_3_per_month"),
    MonthSpec("summer", "SUM", 26, 2026, 7, Path("east_asia_1h_2026.zarr"), "independent_summer_june_august_2026_3_per_month"),
    MonthSpec("summer", "SUM", 26, 2026, 8, Path("east_asia_1h_2026.zarr"), "independent_summer_june_august_2026_3_per_month"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=("mixed_v2", "independent_summer_2026"),
        default="mixed_v2",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20_260_822)
    parser.add_argument("--cases-per-month", type=int, default=3)
    parser.add_argument("--min-separation-hours", type=int, default=72)
    parser.add_argument("--screen-grid-stride", type=int, default=4)
    parser.add_argument("--high-impact-fraction", type=float, default=0.20)
    return parser.parse_args()


def percentile_rank(values: np.ndarray) -> np.ndarray:
    """Return deterministic ranks in (0, 1], using stable order for ties."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = (np.arange(values.size, dtype=np.float64) + 1.0) / values.size
    return ranks


def available_candidates(
    dataset: xr.Dataset,
    spec: MonthSpec,
    *,
    background_hours: int,
    forecast_hours: int,
) -> np.ndarray:
    times = dataset.time.values.astype("datetime64[h]")
    time_set = set(times.astype(np.int64).tolist())
    month_start = np.datetime64(f"{spec.year:04d}-{spec.month:02d}-01T00", "h")
    if spec.month == 12:
        month_end = np.datetime64(f"{spec.year + 1:04d}-01-01T00", "h")
    else:
        month_end = np.datetime64(f"{spec.year:04d}-{spec.month + 1:02d}-01T00", "h")
    in_month = times[(times >= month_start) & (times < month_end)]
    candidates = []
    for time in in_month:
        hour = int(str(time).split("T")[1][:2])
        if hour not in (0, 12):
            continue
        if (
            int((time - np.timedelta64(background_hours, "h")).astype(np.int64)) in time_set
            and int((time + np.timedelta64(forecast_hours, "h")).astype(np.int64)) in time_set
        ):
            candidates.append(time)
    return np.asarray(candidates, dtype="datetime64[h]")


def screening_scores(
    dataset: xr.Dataset,
    candidates: np.ndarray,
    *,
    stride: int,
    background_hours: int,
) -> np.ndarray:
    indexers = {"latitude": slice(None, None, stride), "longitude": slice(None, None, stride)}
    current = dataset[["u10", "v10", "msl", "tcwv", "t2m"]].sel(time=candidates).isel(**indexers).load()
    previous_t2m = (
        dataset["t2m"]
        .sel(time=candidates - np.timedelta64(background_hours, "h"))
        .isel(**indexers)
        .load()
        .values
    )
    axes = (-2, -1)
    wind_speed = np.hypot(current["u10"].values, current["v10"].values)
    msl = current["msl"].values
    metrics = np.column_stack(
        [
            np.nanpercentile(wind_speed, 99.0, axis=axes),
            np.nanpercentile(msl, 95.0, axis=axes) - np.nanpercentile(msl, 5.0, axis=axes),
            np.nanpercentile(current["tcwv"].values, 99.0, axis=axes),
            np.nanpercentile(np.abs(current["t2m"].values - previous_t2m), 99.0, axis=axes),
        ]
    )
    component_ranks = np.column_stack([percentile_rank(metrics[:, index]) for index in range(metrics.shape[1])])
    return percentile_rank(component_ranks.mean(axis=1))


def select_month(
    candidates: np.ndarray,
    scores: np.ndarray,
    *,
    cutoff: float,
    count: int,
    first_hour: int,
    prior_season_times: list[np.datetime64],
    min_separation_hours: int,
    rng: np.random.Generator,
) -> list[tuple[np.datetime64, float]]:
    ordinary = [(time, float(score)) for time, score in zip(candidates, scores) if score <= cutoff]
    permutation = rng.permutation(len(ordinary))
    hour_quota = {first_hour: (count + 1) // 2, 12 - first_hour: count // 2}
    accepted: list[tuple[np.datetime64, float]] = []
    separation = np.timedelta64(min_separation_hours, "h")
    for index in permutation:
        time, score = ordinary[int(index)]
        hour = int(str(time).split("T")[1][:2])
        if hour_quota.get(hour, 0) <= 0:
            continue
        if any(abs(time - other) < separation for other in prior_season_times):
            continue
        if any(abs(time - other) < separation for other, _ in accepted):
            continue
        accepted.append((time, score))
        hour_quota[hour] -= 1
        if len(accepted) == count:
            return accepted
    raise RuntimeError(
        f"Unable to select {count} separated cases; accepted={len(accepted)}, quotas={hour_quota}"
    )


def main() -> None:
    args = parse_args()
    if args.cases_per_month <= 0:
        raise ValueError("--cases-per-month must be positive")
    if not 0.0 < args.high_impact_fraction < 1.0:
        raise ValueError("--high-impact-fraction must be between 0 and 1")
    cutoff = 1.0 - args.high_impact_fraction

    month_specs = (
        MONTH_SPECS
        if args.profile == "mixed_v2"
        else INDEPENDENT_SUMMER_2026_SPECS
    )
    datasets: dict[Path, xr.Dataset] = {}
    selected_by_season: dict[str, list[tuple[MonthSpec, np.datetime64, float, int]]] = {}
    for spec_index, spec in enumerate(month_specs):
        dataset = datasets.setdefault(spec.dataset_path, xr.open_zarr(spec.dataset_path, consolidated=False))
        candidates = available_candidates(dataset, spec, background_hours=6, forecast_hours=24)
        scores = screening_scores(dataset, candidates, stride=args.screen_grid_stride, background_hours=6)
        prior = [row[1] for row in selected_by_season.get(spec.season, [])]
        rng = np.random.default_rng(args.seed + spec_index)
        first_hour = 0 if spec_index % 2 == 0 else 12
        accepted = select_month(
            candidates,
            scores,
            cutoff=cutoff,
            count=args.cases_per_month,
            first_hour=first_hour,
            prior_season_times=prior,
            min_separation_hours=args.min_separation_hours,
            rng=rng,
        )
        season_rows = selected_by_season.setdefault(spec.season, [])
        first_draw_order = len(season_rows) + 1
        season_rows.extend(
            (spec, time, score, first_draw_order + offset)
            for offset, (time, score) in enumerate(accepted)
        )

    output_stream = sys.stdout
    close_output = False
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output_stream = args.output.open("w", newline="", encoding="utf-8")
        close_output = True
    extra_header = (
        ["evaluation_role", "model_selection_independent", "source_manifest"]
        if args.profile == "independent_summer_2026"
        else []
    )
    writer = csv.writer(output_stream, lineterminator="\n")
    writer.writerow(CSV_HEADER + extra_header)
    try:
        for spec in month_specs[::3]:
            rows = sorted(selected_by_season[spec.season], key=lambda row: row[1])
            for case_index, (row_spec, time, score, draw_order) in enumerate(rows, start=1):
                timestamp = np.datetime_as_string(time.astype("datetime64[s]"), unit="s") + "Z"
                hour = int(str(time).split("T")[1][:2])
                independent = args.profile == "independent_summer_2026"
                row = [
                    f"{row_spec.season_code}{row_spec.case_year:02d}{'I' if independent else 'B'}{case_index:02d}",
                    timestamp,
                    row_spec.season,
                    str(row_spec.dataset_path),
                    "independent_test_2026_v1" if independent else "final_locked_v2",
                    "ordinary_stratified_random",
                    "true",
                    args.seed,
                    draw_order,
                    hour,
                    args.min_separation_hours,
                    f"{score:.6f}",
                    f"{cutoff:.6f}",
                    "true",
                    "separate_high_impact_stratum",
                    "monthly_top20pct_synoptic_composite_excluded",
                    args.screen_grid_stride,
                    6,
                    1,
                    24,
                    row_spec.availability_note,
                ]
                if independent:
                    row.extend(
                        [
                            "independent_test",
                            "true",
                            "generated:independent_summer_2026",
                        ]
                    )
                writer.writerow(row)
    finally:
        if close_output:
            output_stream.close()


if __name__ == "__main__":
    main()
