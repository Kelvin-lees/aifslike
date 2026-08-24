from __future__ import annotations

from datetime import datetime, timezone

from kim_da.experiments.split_case_manifests import split_rows


def test_case_manifest_split_marks_model_selection_independence() -> None:
    rows = [
        {
            "case_id": "DEV25",
            "init_time_utc": "2025-12-31T12:00:00Z",
            "split": "final_locked_v2",
        },
        {
            "case_id": "TEST26",
            "init_time_utc": "2026-01-01T00:00:00Z",
            "split": "final_locked_v2",
        },
    ]

    development, independent = split_rows(
        rows,
        independent_start=datetime(2026, 1, 1, tzinfo=timezone.utc),
        source_manifest="configs/final_test_cases.csv",
    )

    assert [row["case_id"] for row in development] == ["DEV25"]
    assert development[0]["evaluation_role"] == "development"
    assert development[0]["model_selection_independent"] == "false"
    assert development[0]["split"] == "development_2025_v1"
    assert [row["case_id"] for row in independent] == ["TEST26"]
    assert independent[0]["evaluation_role"] == "independent_test"
    assert independent[0]["model_selection_independent"] == "true"
    assert independent[0]["source_manifest"] == "configs/final_test_cases.csv"
