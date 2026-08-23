#!/usr/bin/env python3
"""Split a locked case manifest into development and independent-test files.

Dependencies:
  Runtime:
    - Python 3.9+
  Python packages:
    - none; uses only the Python standard library
  External commands:
    - none
  Suggested environment modules:
    - module load python (site-dependent)
  Preflight checks:
    - python3 --version
  Example:
    - PYTHONPATH=src python3 -m kim_da.experiments.split_case_manifests --additional-independent configs/independent_summer_cases_2026.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


ADDED_COLUMNS = (
    "evaluation_role",
    "model_selection_independent",
    "source_manifest",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("configs/final_test_cases.csv"),
    )
    parser.add_argument(
        "--development-output",
        type=Path,
        default=Path("configs/development_cases_2025.csv"),
    )
    parser.add_argument(
        "--independent-output",
        type=Path,
        default=Path("configs/independent_test_cases_2026.csv"),
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=Path("configs/case_manifest_split_v3.json"),
    )
    parser.add_argument(
        "--additional-independent",
        type=Path,
        nargs="*",
        default=[],
        help="Additional preselected independent-test CSV files to merge.",
    )
    parser.add_argument(
        "--independent-start",
        default="2026-01-01T00:00:00Z",
        help="Cases at or after this UTC time are assigned to independent_test.",
    )
    return parser.parse_args()


def parse_utc(value: str) -> datetime:
    normalized = value.removesuffix("Z") + "+00:00"
    timestamp = datetime.fromisoformat(normalized)
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(timezone.utc)


def split_rows(
    rows: Iterable[dict[str, str]],
    *,
    independent_start: datetime,
    source_manifest: str,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    development: list[dict[str, str]] = []
    independent: list[dict[str, str]] = []
    for original in rows:
        row = dict(original)
        timestamp = parse_utc(row["init_time_utc"])
        if timestamp < independent_start:
            row["split"] = "development_2025_v1"
            row["evaluation_role"] = "development"
            row["model_selection_independent"] = "false"
            development.append(row)
        else:
            row["split"] = "independent_test_2026_v1"
            row["evaluation_role"] = "independent_test"
            row["model_selection_independent"] = "true"
            independent.append(row)
        row["source_manifest"] = source_manifest
    return development, independent


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def count_by(rows: list[dict[str, str]], key: str) -> dict[str, int]:
    return dict(sorted(Counter(row[key] for row in rows).items()))


def main() -> None:
    args = parse_args()
    with args.input.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"Missing CSV header in {args.input}")
        original_fields = list(reader.fieldnames)
        rows = list(reader)
    if not rows:
        raise ValueError(f"No cases found in {args.input}")
    if len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("case_id values must be unique")

    independent_start = parse_utc(args.independent_start)
    development, independent = split_rows(
        rows,
        independent_start=independent_start,
        source_manifest=str(args.input),
    )
    for additional_path in args.additional_independent:
        with additional_path.open(newline="", encoding="utf-8") as stream:
            additional_rows = list(csv.DictReader(stream))
        for original in additional_rows:
            row = dict(original)
            if parse_utc(row["init_time_utc"]) < independent_start:
                raise ValueError(
                    f"Additional independent case {row['case_id']} predates the cutoff"
                )
            row["split"] = "independent_test_2026_v1"
            row["evaluation_role"] = "independent_test"
            row["model_selection_independent"] = "true"
            row["source_manifest"] = str(additional_path)
            independent.append(row)
    all_case_ids = [row["case_id"] for row in development + independent]
    if len(set(all_case_ids)) != len(all_case_ids):
        raise ValueError("Merged case manifests contain duplicate case_id values")
    independent.sort(key=lambda row: row["init_time_utc"])
    if not development or not independent:
        raise ValueError("Both development and independent-test manifests must be non-empty")

    fieldnames = original_fields + [name for name in ADDED_COLUMNS if name not in original_fields]
    write_csv(args.development_output, fieldnames, development)
    write_csv(args.independent_output, fieldnames, independent)

    summary = {
        "source_manifest": str(args.input),
        "independent_start_utc": args.independent_start,
        "development": {
            "path": str(args.development_output),
            "case_count": len(development),
            "by_season": count_by(development, "season"),
            "by_year": count_by(
                [{**row, "year": row["init_time_utc"][:4]} for row in development],
                "year",
            ),
        },
        "independent_test": {
            "path": str(args.independent_output),
            "case_count": len(independent),
            "by_season": count_by(independent, "season"),
            "by_year": count_by(
                [{**row, "year": row["init_time_utc"][:4]} for row in independent],
                "year",
            ),
            "missing_seasons": sorted(
                {"spring", "summer", "autumn", "winter"}
                - {row["season"] for row in independent}
            ),
        },
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
