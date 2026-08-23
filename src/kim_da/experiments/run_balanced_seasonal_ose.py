#!/usr/bin/env python3
"""Run the balanced four-season 4D-Var OSE matrix with resumable outputs.

Dependencies:
  Runtime:
    - Python 3.9+
  Python packages:
    - torch
    - numpy
    - xarray
    - zarr
    - PyYAML
  External commands:
    - none
  Suggested environment modules:
    - module load python (site-dependent)
  Preflight checks:
    - PYTHONPATH=src python3 -c "import torch, numpy, xarray, zarr, yaml"
  Example:
    - PYTHONPATH=src python3 -m kim_da.experiments.run_balanced_seasonal_ose
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CONTROL_CONFIGS = {
    "ztquv": ["z", "t", "q", "u", "v"],
    "tq": ["t", "q"],
}
BACKGROUND_TYPES = ("diagonal", "forecast_error")
SEASONS = ("spring", "summer", "autumn", "winter")


@dataclass(frozen=True)
class Case:
    case_id: str
    analysis_time: str
    season: str
    data: Path
    background_lead: int
    window_steps: int
    forecast_steps: int
    evaluation_role: str


@dataclass(frozen=True)
class Task:
    case: Case
    window_steps: int
    background: str
    control_name: str
    control_variables: list[str]
    output: Path
    log: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run diagonal and independent forecast-error B experiments for balanced "
            "seasonal cases and ztquv/tq control sets."
        )
    )
    parser.add_argument("--cases", type=Path, default=Path("configs/final_test_cases.csv"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("strict_split_explicit/best_checkpoint.pt"),
    )
    parser.add_argument(
        "--background-error-stats",
        type=Path,
        default=Path(
            "forecasts/background_error/convergence/"
            "forecast_error_stats_6h_n180_2024_independent.npz"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("forecasts/final_cases_balanced_b2024"),
    )
    parser.add_argument("--summary-name", default="run_summary.json")
    parser.add_argument(
        "--seasons",
        nargs="+",
        choices=SEASONS,
        default=None,
        help="Defaults to every season present in the selected case manifest.",
    )
    parser.add_argument(
        "--backgrounds",
        nargs="+",
        choices=BACKGROUND_TYPES,
        default=list(BACKGROUND_TYPES),
    )
    parser.add_argument(
        "--controls",
        nargs="+",
        choices=tuple(CONTROL_CONFIGS),
        default=list(CONTROL_CONFIGS),
    )
    parser.add_argument("--diagonal-std", type=float, default=0.35)
    parser.add_argument("--outer-steps", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.25)
    parser.add_argument(
        "--window-steps",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Optional assimilation-window overrides. Multiple values add a window "
            "dimension such as window_01h, window_03h, and window_06h."
        ),
    )
    parser.add_argument("--obs-points", type=int, default=100)
    parser.add_argument(
        "--validation-obs-points",
        type=int,
        default=100,
        help="Disjoint locations per time reserved for O-B/O-A validation only.",
    )
    parser.add_argument("--observation-noise-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20_260_818)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="cpu")
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    return parser.parse_args()


def load_cases(path: Path, selected_seasons: set[str] | None) -> list[Case]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    cases = [
        Case(
            case_id=row["case_id"],
            analysis_time=row["init_time_utc"].removesuffix("Z"),
            season=row["season"],
            data=Path(row["dataset_path"]),
            background_lead=int(row["background_lead_hours"]),
            window_steps=int(row["assimilation_window_hours"]),
            forecast_steps=int(row["forecast_lead_hours"]),
            evaluation_role=row.get("evaluation_role") or "legacy_mixed",
        )
        for row in rows
        if selected_seasons is None or row["season"] in selected_seasons
    ]
    if not cases:
        raise ValueError("No cases matched the requested manifest and seasons.")
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Case IDs must be unique.")
    return cases


def build_tasks(args: argparse.Namespace, cases: list[Case]) -> list[Task]:
    tasks: list[Task] = []
    for case in cases:
        windows = args.window_steps or [case.window_steps]
        for window_steps in windows:
            for background in args.backgrounds:
                for control_name in args.controls:
                    stem = f"{case.case_id}_{control_name}_{background}"
                    directory = args.output_root / case.season / background / control_name
                    if args.window_steps is not None:
                        stem = f"{stem}_w{window_steps:02d}h"
                        directory = (
                            args.output_root
                            / f"window_{window_steps:02d}h"
                            / case.season
                            / background
                            / control_name
                        )
                    tasks.append(
                        Task(
                            case=case,
                            window_steps=window_steps,
                            background=background,
                            control_name=control_name,
                            control_variables=CONTROL_CONFIGS[control_name],
                            output=directory / f"{stem}.json",
                            log=directory / f"{stem}.log",
                        )
                    )
    if args.max_tasks is not None:
        if args.max_tasks < 0:
            raise ValueError("--max-tasks cannot be negative.")
        tasks = tasks[: args.max_tasks]
    return tasks


def require_inputs(args: argparse.Namespace, cases: list[Case]) -> None:
    required = [args.cases, args.checkpoint]
    if "forecast_error" in args.backgrounds:
        required.append(args.background_error_stats)
    required.extend(sorted({case.data for case in cases}, key=str))
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Required inputs are missing: {missing}")
    if args.diagonal_std <= 0:
        raise ValueError("--diagonal-std must be positive.")
    if args.window_steps is not None:
        if len(set(args.window_steps)) != len(args.window_steps):
            raise ValueError("--window-steps values must be unique.")
        if any(window < 1 for window in args.window_steps):
            raise ValueError("--window-steps values must be positive.")
        invalid = [
            (case.case_id, window)
            for case in cases
            for window in args.window_steps
            if window > case.forecast_steps
        ]
        if invalid:
            raise ValueError(f"Assimilation windows exceed forecast length: {invalid}")
    if args.validation_obs_points < 0:
        raise ValueError("--validation-obs-points cannot be negative.")


def finite_tree(value: Any) -> bool:
    if isinstance(value, dict):
        return all(finite_tree(item) for item in value.values())
    if isinstance(value, list):
        return all(finite_tree(item) for item in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def validate_result(task: Task, args: argparse.Namespace) -> tuple[bool, str]:
    if not task.output.exists():
        return False, "missing"
    try:
        result = json.loads(task.output.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return False, f"unreadable: {error}"
    expected_time = task.case.analysis_time + ".000000000"
    checks = {
        "analysis_time": result.get("analysis_time") == expected_time,
        "case_id": result.get("case_id") == task.case.case_id,
        "evaluation_role": result.get("evaluation_role") == task.case.evaluation_role,
        "data": result.get("data") == str(task.case.data),
        "checkpoint": result.get("checkpoint") == str(args.checkpoint),
        "control_variables": result.get("control_variables") == task.control_variables,
        "forecast_steps": result.get("forecast_steps") == task.case.forecast_steps,
        "window_steps": result.get("window_steps") == task.window_steps,
        "metric_count": len(result.get("metrics", [])) == task.case.forecast_steps + 1,
        "validation_obs_points": result.get("validation_obs_points_per_time")
        == args.validation_obs_points,
        "finite": finite_tree(result),
    }
    if args.validation_obs_points:
        withheld = result.get("observation_departures", {}).get("withheld")
        checks["withheld_departures"] = isinstance(withheld, dict)
        checks["observation_partition_seed"] = (
            result.get("observation_partition", {}).get("seed") == args.seed
        )
        checks["withheld_not_in_cost"] = (
            result.get("observation_partition", {}).get("withheld_used_in_cost_function")
            is False
        )
    background = result.get("background_error", {})
    checks["background_type"] = background.get("type") == task.background
    if task.background == "diagonal":
        checks["diagonal_std"] = math.isclose(
            float(background.get("diagonal_std", math.nan)),
            args.diagonal_std,
            rel_tol=0,
            abs_tol=1e-12,
        )
    else:
        checks["statistics_path"] = background.get("statistics_path") == str(
            args.background_error_stats
        )
    costs = result.get("cost_history", [])
    checks["cost_decreased"] = len(costs) >= 2 and costs[-1] < costs[0]
    failed = [name for name, passed in checks.items() if not passed]
    return not failed, "ok" if not failed else f"failed checks: {failed}"


def command_for(task: Task, args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        "-B",
        "-m",
        "kim_da.experiments.assimilate_graph_ose",
        "--data",
        str(task.case.data),
        "--checkpoint",
        str(args.checkpoint),
        "--analysis-time",
        task.case.analysis_time,
        "--background-lead",
        str(task.case.background_lead),
        "--window-steps",
        str(task.window_steps),
        "--forecast-steps",
        str(task.case.forecast_steps),
        "--outer-steps",
        str(args.outer_steps),
        "--lr",
        str(args.learning_rate),
        "--obs-points",
        str(args.obs_points),
        "--validation-obs-points",
        str(args.validation_obs_points),
        "--instrument",
        "amsua",
        "--case-id",
        task.case.case_id,
        "--evaluation-role",
        task.case.evaluation_role,
        "--observation-noise-scale",
        str(args.observation_noise_scale),
        "--control-variables",
        *task.control_variables,
        "--background-error",
        task.background,
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--output",
        str(task.output),
    ]
    if task.background == "diagonal":
        command.extend(["--background-std", str(args.diagonal_std)])
    else:
        command.extend(["--background-error-stats", str(args.background_error_stats)])
    return command


def write_summary(
    args: argparse.Namespace,
    tasks: list[Task],
    completed: int,
    skipped: int,
    failed: list[dict[str, str]],
    elapsed_seconds: float,
) -> None:
    summary = {
        "cases_file": str(args.cases),
        "checkpoint": str(args.checkpoint),
        "forecast_error_stats": str(args.background_error_stats),
        "diagonal_std": args.diagonal_std,
        "seasons": sorted({task.case.season for task in tasks}),
        "case_counts_by_season": {
            season: len(
                {task.case.case_id for task in tasks if task.case.season == season}
            )
            for season in sorted({task.case.season for task in tasks})
        },
        "evaluation_roles": sorted({task.case.evaluation_role for task in tasks}),
        "window_steps": sorted({task.window_steps for task in tasks}),
        "backgrounds": args.backgrounds,
        "controls": {name: CONTROL_CONFIGS[name] for name in args.controls},
        "seed": args.seed,
        "obs_points_per_time": args.obs_points,
        "validation_obs_points_per_time": args.validation_obs_points,
        "task_count": len(tasks),
        "completed_this_run": completed,
        "valid_skipped": skipped,
        "failed": failed,
        "elapsed_seconds": elapsed_seconds,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / args.summary_name).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    started = time.monotonic()
    selected_seasons = set(args.seasons) if args.seasons is not None else None
    cases = load_cases(args.cases, selected_seasons)
    require_inputs(args, cases)
    tasks = build_tasks(args, cases)
    print(
        f"preflight cases={len(cases)} tasks={len(tasks)} "
        f"seasons={','.join(sorted({case.season for case in cases}))} "
        f"backgrounds={','.join(args.backgrounds)} controls={','.join(args.controls)}",
        flush=True,
    )
    if args.dry_run:
        for task in tasks:
            print(" ".join(command_for(task, args)))
        return

    completed = 0
    skipped = 0
    durations: list[float] = []
    failed: list[dict[str, str]] = []
    child_environment = os.environ.copy()
    for index, task in enumerate(tasks, start=1):
        valid, reason = validate_result(task, args)
        if valid:
            skipped += 1
            print(f"[{index:03d}/{len(tasks):03d}] skip valid {task.output}", flush=True)
            continue
        task.output.parent.mkdir(parents=True, exist_ok=True)
        command = command_for(task, args)
        task_started = time.monotonic()
        print(
            f"[{index:03d}/{len(tasks):03d}] start {task.case.case_id} "
            f"{task.background}/{task.control_name} prior={reason}",
            flush=True,
        )
        with task.log.open("w", encoding="utf-8") as log_stream:
            process = subprocess.run(
                command,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                env=child_environment,
                check=False,
            )
        duration = time.monotonic() - task_started
        durations.append(duration)
        valid, reason = validate_result(task, args)
        if process.returncode == 0 and valid:
            completed += 1
            remaining = len(tasks) - index
            mean_seconds = sum(durations) / len(durations)
            print(
                f"[{index:03d}/{len(tasks):03d}] done {duration:.1f}s "
                f"eta={remaining * mean_seconds / 60:.1f}min output={task.output}",
                flush=True,
            )
        else:
            failure = {
                "task": f"{task.case.case_id}/{task.background}/{task.control_name}",
                "returncode": str(process.returncode),
                "reason": reason,
                "log": str(task.log),
            }
            failed.append(failure)
            print(f"[{index:03d}/{len(tasks):03d}] FAILED {failure}", flush=True)
            if not args.continue_on_error:
                write_summary(
                    args,
                    tasks,
                    completed,
                    skipped,
                    failed,
                    time.monotonic() - started,
                )
                raise SystemExit(process.returncode or 1)

    write_summary(
        args,
        tasks,
        completed,
        skipped,
        failed,
        time.monotonic() - started,
    )
    print(
        f"complete tasks={len(tasks)} completed={completed} skipped={skipped} "
        f"failed={len(failed)} summary={args.output_root / args.summary_name}",
        flush=True,
    )


if __name__ == "__main__":
    main()
