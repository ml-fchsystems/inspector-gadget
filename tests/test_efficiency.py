import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from code_inspector.adapters.efficiency_io import write_efficiency_summary_json
from code_inspector.core.efficiency import (
    EfficiencyMetrics,
    compute_batch_efficiency,
)


def test_compute_batch_efficiency_zero_rows() -> None:
    metrics = compute_batch_efficiency([], [], duration_seconds=1.5)

    assert metrics == EfficiencyMetrics(
        total_rows=0,
        valid_row_count=0,
        quarantined_row_count=0,
        total_cells=0,
        valid_yield_ratio=0.0,
        avg_cells_per_row=0.0,
        rows_per_second=0.0,
    )


def test_compute_batch_efficiency_mixed_batch() -> None:
    metrics = compute_batch_efficiency(
        valid_rows=[["Alice", "a@example.com"], ["Bob", "b@example.com"]],
        quarantined=[
            (3, ["", ""], "empty_row"),
            (4, ["only_one"], "column_count_mismatch"),
        ],
        duration_seconds=2.0,
    )

    assert metrics == EfficiencyMetrics(
        total_rows=4,
        valid_row_count=2,
        quarantined_row_count=2,
        total_cells=7,
        valid_yield_ratio=0.5,
        avg_cells_per_row=1.75,
        rows_per_second=2.0,
    )

    zero_duration_metrics = compute_batch_efficiency(
        valid_rows=[["Alice", "a@example.com"]],
        quarantined=[],
    )
    assert zero_duration_metrics.rows_per_second == 0.0


def test_compute_batch_efficiency_rejects_invalid_duration() -> None:
    with pytest.raises(ValueError, match="duration_seconds"):
        compute_batch_efficiency([], [], duration_seconds=-0.1)

    with pytest.raises(ValueError, match="duration_seconds"):
        compute_batch_efficiency([], [], duration_seconds=float("nan"))


def test_efficiency_metrics_is_immutable() -> None:
    metrics = compute_batch_efficiency([], [])
    field_name = "total_rows"
    with pytest.raises(FrozenInstanceError):
        setattr(metrics, field_name, 1)


def test_write_efficiency_summary_json(tmp_path: Path) -> None:
    metrics = compute_batch_efficiency(
        valid_rows=[["Alice", "a@example.com"]],
        quarantined=[(2, ["", ""], "empty_row")],
        duration_seconds=0.5,
    )
    target = tmp_path / "reports" / "efficiency.json"

    result_path = write_efficiency_summary_json(target, metrics)

    assert result_path == target
    with open(result_path, encoding="utf-8") as fh:
        data = json.loads(fh.read())

    assert data == {
        "avg_cells_per_row": 2.0,
        "quarantined_row_count": 1,
        "rows_per_second": 4.0,
        "total_cells": 4,
        "total_rows": 2,
        "valid_row_count": 1,
        "valid_yield_ratio": 0.5,
    }
