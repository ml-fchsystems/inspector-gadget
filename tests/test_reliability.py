import json
from pathlib import Path

from code_inspector.adapters.reliability_io import write_quarantine_jsonl
from code_inspector.core.reliability import (
    ReliabilityReport,
    evaluate_batch_reliability,
)


def test_evaluate_batch_reliability_passing() -> None:
    report = evaluate_batch_reliability(
        headers=["name", "email"],
        valid_rows=[["Alice", "alice@example.com"], ["Bob", "bob@example.com"]],
        quarantined=[(3, ["", ""], "empty_row")],
        max_quarantine_ratio=0.5,
    )

    assert report == ReliabilityReport(
        ok=True,
        violations=(),
        quarantined_count=1,
    )


def test_evaluate_batch_reliability_empty_batch_passes() -> None:
    report = evaluate_batch_reliability(
        headers=["name", "email"],
        valid_rows=[],
        quarantined=[],
    )
    assert report == ReliabilityReport(
        ok=True,
        violations=(),
        quarantined_count=0,
    )


def test_evaluate_batch_reliability_header_and_width_violations() -> None:
    empty_header_report = evaluate_batch_reliability(
        headers=[],
        valid_rows=[["a"], ["b", "c"]],
        quarantined=[],
    )
    assert empty_header_report.ok is False
    assert empty_header_report.violations == ("empty_headers", "row_width_mismatch")

    blank_header_report = evaluate_batch_reliability(
        headers=["name", "   "],
        valid_rows=[["Alice", "x"]],
        quarantined=[],
    )
    assert blank_header_report.ok is False
    assert blank_header_report.violations == ("blank_header",)

    bad_header_report = evaluate_batch_reliability(
        headers=["First Name", "First Name"],
        valid_rows=[["Alice"]],
        quarantined=[],
    )
    assert bad_header_report.ok is False
    assert bad_header_report.violations == (
        "unnormalized_header",
        "duplicate_headers",
        "row_width_mismatch",
    )


def test_evaluate_batch_reliability_quarantine_ratio_and_tuple_validation() -> None:
    breach_report = evaluate_batch_reliability(
        headers=["name", "email"],
        valid_rows=[["Alice", "alice@example.com"]],
        quarantined=[
            (2, ["", ""], "empty_row"),
            (3, ["only_one"], "column_count_mismatch"),
        ],
        max_quarantine_ratio=0.5,
    )
    assert breach_report.ok is False
    assert breach_report.violations == ("quarantine_ratio_exceeded",)
    assert breach_report.quarantined_count == 2

    invalid_quarantine_report = evaluate_batch_reliability(
        headers=["name", "email"],
        valid_rows=[["Alice", "alice@example.com"]],
        quarantined=[(0, ["bad"], "unknown_reason")],
    )
    assert invalid_quarantine_report.ok is False
    assert invalid_quarantine_report.violations == ("invalid_quarantine_record",)

    for bad_ratio in (-0.1, 1.5, float("nan")):
        bad_ratio_report = evaluate_batch_reliability(
            headers=["name", "email"],
            valid_rows=[["Alice", "alice@example.com"]],
            quarantined=[],
            max_quarantine_ratio=bad_ratio,
        )
        assert bad_ratio_report.ok is False
        assert bad_ratio_report.violations == ("invalid_max_quarantine_ratio",)


def test_write_quarantine_jsonl(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "quarantine.jsonl"
    quarantined: list[tuple[int, list[str], str]] = [
        (2, ["", ""], "empty_row"),
        (3, ["only_one"], "column_count_mismatch"),
    ]

    result_path = write_quarantine_jsonl(target, quarantined)

    assert result_path == target
    with open(result_path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()

    assert len(lines) == 2
    assert json.loads(lines[0]) == {
        "cells": ["", ""],
        "reason": "empty_row",
        "row_index": 2,
    }
    assert json.loads(lines[1]) == {
        "cells": ["only_one"],
        "reason": "column_count_mismatch",
        "row_index": 3,
    }
