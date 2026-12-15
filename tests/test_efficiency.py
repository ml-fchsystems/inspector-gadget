import json
import math
import sys
from dataclasses import FrozenInstanceError, dataclass
from pathlib import Path

import pytest

from code_inspector.adapters.efficiency_io import (
    collect_efficiency_input,
    deep_sizeof,
    write_efficiency_report_json,
)
from code_inspector.core.efficiency import (
    EfficiencyInput,
    EfficiencyMetrics,
    EfficiencyReport,
    EfficiencyThresholds,
    EfficiencyViolation,
    EfficiencyViolationCode,
    ViolationSeverity,
    evaluate_efficiency,
)


@dataclass(frozen=True, slots=True)
class EfficiencyFixture:
    name: str
    telemetry: EfficiencyInput
    expected_passed: bool
    expected_metrics: EfficiencyMetrics
    expected_violation_codes: tuple[EfficiencyViolationCode, ...]


FIXTURES: tuple[EfficiencyFixture, ...] = (
    EfficiencyFixture(
        name="fx-01-nominal",
        telemetry=EfficiencyInput(
            batch_id="fx-01-nominal",
            total_rows=1_000,
            valid_rows=950,
            quarantined_rows=50,
            total_cells=10_000,
            raw_input_bytes=640_000,
            peak_object_bytes=1_520_000,
            operation_count=80_000,
            pass_count=1,
            retained_raw_buffer_bytes=0,
        ),
        expected_passed=True,
        expected_metrics=EfficiencyMetrics(
            yield_ratio=0.95,
            quarantine_overhead_ratio=50 / 950,
            bytes_per_valid_record=640_000 / 950,
            cells_per_valid_record=10_000 / 950,
            memory_bytes_per_valid_record=1_600.0,
            ops_per_cell=8.0,
            peak_object_bytes=1_520_000,
            operation_count=80_000,
            pass_count=1,
            retained_raw_buffer_bytes=0,
        ),
        expected_violation_codes=(),
    ),
    EfficiencyFixture(
        name="fx-02-empty",
        telemetry=EfficiencyInput(
            batch_id="fx-02-empty",
            total_rows=0,
            valid_rows=0,
            quarantined_rows=0,
            total_cells=0,
            raw_input_bytes=0,
            peak_object_bytes=64,
            operation_count=0,
            pass_count=1,
            retained_raw_buffer_bytes=0,
        ),
        expected_passed=True,
        expected_metrics=EfficiencyMetrics(
            yield_ratio=1.0,
            quarantine_overhead_ratio=0.0,
            bytes_per_valid_record=0.0,
            cells_per_valid_record=0.0,
            memory_bytes_per_valid_record=0.0,
            ops_per_cell=0.0,
            peak_object_bytes=64,
            operation_count=0,
            pass_count=1,
            retained_raw_buffer_bytes=0,
        ),
        expected_violation_codes=(),
    ),
    EfficiencyFixture(
        name="fx-03-all-quarantined",
        telemetry=EfficiencyInput(
            batch_id="fx-03-all-quarantined",
            total_rows=100,
            valid_rows=0,
            quarantined_rows=100,
            total_cells=500,
            raw_input_bytes=32_000,
            peak_object_bytes=128_000,
            operation_count=6_000,
            pass_count=1,
            retained_raw_buffer_bytes=0,
        ),
        expected_passed=False,
        expected_metrics=EfficiencyMetrics(
            yield_ratio=0.0,
            quarantine_overhead_ratio=math.inf,
            bytes_per_valid_record=math.inf,
            cells_per_valid_record=math.inf,
            memory_bytes_per_valid_record=math.inf,
            ops_per_cell=12.0,
            peak_object_bytes=128_000,
            operation_count=6_000,
            pass_count=1,
            retained_raw_buffer_bytes=0,
        ),
        expected_violation_codes=(EfficiencyViolationCode.ZERO_YIELD,),
    ),
    EfficiencyFixture(
        name="fx-04-mem-amp-breach",
        telemetry=EfficiencyInput(
            batch_id="fx-04-mem-amp-breach",
            total_rows=500,
            valid_rows=450,
            quarantined_rows=50,
            total_cells=5_000,
            raw_input_bytes=5_400_000,
            peak_object_bytes=600_000_000,
            operation_count=50_000,
            pass_count=2,
            retained_raw_buffer_bytes=1_048_576,
        ),
        expected_passed=False,
        expected_metrics=EfficiencyMetrics(
            yield_ratio=0.9,
            quarantine_overhead_ratio=50 / 450,
            bytes_per_valid_record=12_000.0,
            cells_per_valid_record=5_000 / 450,
            memory_bytes_per_valid_record=600_000_000 / 450,
            ops_per_cell=10.0,
            peak_object_bytes=600_000_000,
            operation_count=50_000,
            pass_count=2,
            retained_raw_buffer_bytes=1_048_576,
        ),
        expected_violation_codes=(
            EfficiencyViolationCode.EXCESS_BYTES_PER_VALID,
            EfficiencyViolationCode.EXCESS_MEMORY_PER_VALID,
            EfficiencyViolationCode.BATCH_MEMORY_LIMIT,
            EfficiencyViolationCode.NON_STREAMING_MULTIPASS,
            EfficiencyViolationCode.RETAINED_RAW_BUFFER,
        ),
    ),
    EfficiencyFixture(
        name="fx-05-op-overflow",
        telemetry=EfficiencyInput(
            batch_id="fx-05-op-overflow",
            total_rows=1_000,
            valid_rows=900,
            quarantined_rows=100,
            total_cells=5_000,
            raw_input_bytes=250_000,
            peak_object_bytes=900_000,
            operation_count=60_000_000,
            pass_count=1,
            retained_raw_buffer_bytes=0,
        ),
        expected_passed=False,
        expected_metrics=EfficiencyMetrics(
            yield_ratio=0.9,
            quarantine_overhead_ratio=100 / 900,
            bytes_per_valid_record=250_000 / 900,
            cells_per_valid_record=5_000 / 900,
            memory_bytes_per_valid_record=1_000.0,
            ops_per_cell=12_000.0,
            peak_object_bytes=900_000,
            operation_count=60_000_000,
            pass_count=1,
            retained_raw_buffer_bytes=0,
        ),
        expected_violation_codes=(
            EfficiencyViolationCode.EXCESS_OPS_PER_CELL,
            EfficiencyViolationCode.OP_BUDGET_EXCEEDED,
        ),
    ),
)


@pytest.mark.parametrize("fx", FIXTURES, ids=[fx.name for fx in FIXTURES])
def test_doc4_golden_fixtures(fx: EfficiencyFixture) -> None:
    report: EfficiencyReport = evaluate_efficiency(
        fx.telemetry,
        EfficiencyThresholds(),
    )
    assert report.batch_id == fx.telemetry.batch_id
    assert report.passed is fx.expected_passed
    assert report.metrics == fx.expected_metrics
    assert (
        tuple(v.code for v in report.violations) == fx.expected_violation_codes
    )
    assert all(
        isinstance(v, EfficiencyViolation)
        and v.severity is ViolationSeverity.ERROR
        for v in report.violations
    )


def test_invalid_input_invariants_short_circuit() -> None:
    report = evaluate_efficiency(
        EfficiencyInput(
            batch_id="bad-accounting",
            total_rows=10,
            valid_rows=8,
            quarantined_rows=3,
            total_cells=-1,
            raw_input_bytes=100,
            peak_object_bytes=100,
            operation_count=10,
            pass_count=1,
        )
    )
    assert report.passed is False
    assert tuple(v.code for v in report.violations) == (
        EfficiencyViolationCode.INVALID_INPUT,
        EfficiencyViolationCode.INVALID_INPUT,
    )
    assert report.metrics.yield_ratio == 0.0


def test_low_yield_high_quarantine_and_excess_cells() -> None:
    report = evaluate_efficiency(
        EfficiencyInput(
            batch_id="wide-low-yield",
            total_rows=100,
            valid_rows=50,
            quarantined_rows=50,
            total_cells=10_000,
            raw_input_bytes=100_000,
            peak_object_bytes=200_000,
            operation_count=50_000,
            pass_count=1,
        )
    )
    assert report.passed is False
    assert tuple(v.code for v in report.violations) == (
        EfficiencyViolationCode.LOW_YIELD,
        EfficiencyViolationCode.HIGH_QUARANTINE_OVERHEAD,
        EfficiencyViolationCode.EXCESS_CELLS_PER_VALID,
    )


def test_valid_rows_with_zero_cells_avoids_zero_division() -> None:
    report = evaluate_efficiency(
        EfficiencyInput(
            batch_id="zero-cells",
            total_rows=10,
            valid_rows=10,
            quarantined_rows=0,
            total_cells=0,
            raw_input_bytes=0,
            peak_object_bytes=256,
            operation_count=60_000_000,
            pass_count=1,
        )
    )
    assert report.metrics.ops_per_cell == 0.0
    assert report.passed is False
    assert tuple(v.code for v in report.violations) == (
        EfficiencyViolationCode.OP_BUDGET_EXCEEDED,
    )


def test_streaming_toggle_and_float_tolerance() -> None:
    cfg = EfficiencyThresholds(
        min_yield_ratio=0.80,
        require_single_pass_streaming=False,
        float_abs_tol=1e-9,
    )
    report = evaluate_efficiency(
        EfficiencyInput(
            batch_id="non-streaming-allowed",
            total_rows=1_000,
            valid_rows=800,
            quarantined_rows=200,
            total_cells=4_000,
            raw_input_bytes=100_000,
            peak_object_bytes=200_000,
            operation_count=4_000,
            pass_count=3,
            retained_raw_buffer_bytes=4_096,
        ),
        cfg,
    )
    assert report.passed is True
    assert report.violations == ()


def test_thresholds_validation_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="min_yield_ratio"):
        EfficiencyThresholds(min_yield_ratio=1.1)
    with pytest.raises(ValueError, match="min_yield_ratio"):
        EfficiencyThresholds(min_yield_ratio=float("nan"))
    with pytest.raises(ValueError, match="max_quarantine_overhead_ratio"):
        EfficiencyThresholds(max_quarantine_overhead_ratio=-0.01)
    with pytest.raises(ValueError, match="max_batch_memory_bytes"):
        EfficiencyThresholds(max_batch_memory_bytes=-1)
    with pytest.raises(ValueError, match="max_total_ops"):
        EfficiencyThresholds(max_total_ops=-1)
    with pytest.raises(ValueError, match="float_abs_tol"):
        EfficiencyThresholds(float_abs_tol=float("inf"))


def test_efficiency_models_are_immutable() -> None:
    report = evaluate_efficiency(FIXTURES[0].telemetry)
    field_name = "passed"
    with pytest.raises(FrozenInstanceError):
        setattr(report, field_name, False)


def test_deep_sizeof_traverses_deduplicates_and_handles_cycles() -> None:
    shared_payload = "x" * 200
    rows = [("alpha", shared_payload), ("beta", shared_payload)]
    assert deep_sizeof(rows) > sys.getsizeof(rows)

    single_ref = deep_sizeof([shared_payload])
    double_ref = deep_sizeof([shared_payload, shared_payload])
    assert double_ref < single_ref + sys.getsizeof(shared_payload)

    cycle: list[object] = []
    cycle.append(cycle)
    assert deep_sizeof(cycle) == sys.getsizeof(cycle)

    for leaf in (
        "atomic",
        b"bytes",
        bytearray(b"buf"),
        memoryview(b"view"),
        range(100),
    ):
        assert deep_sizeof(leaf) == sys.getsizeof(leaf)

    @dataclass(frozen=True, slots=True)
    class SlottedRecord:
        payload: str

    class DictRecord:
        def __init__(self, payload: str) -> None:
            self.payload = payload

    slotted = SlottedRecord(payload=shared_payload)
    regular = DictRecord(payload=shared_payload)
    assert deep_sizeof(slotted) >= sys.getsizeof(slotted) + sys.getsizeof(
        shared_payload
    )
    assert deep_sizeof(regular) >= sys.getsizeof(regular) + sys.getsizeof(
        shared_payload
    )

    items = iter([1, 2, 3])
    assert deep_sizeof(items) == sys.getsizeof(items)
    assert list(items) == [1, 2, 3]


def test_collect_efficiency_input_and_write_report_json(tmp_path: Path) -> None:
    live_rows = [["Alice", "alice@example.com"]]
    telemetry = collect_efficiency_input(
        batch_id="batch-json",
        total_rows=1,
        valid_rows=1,
        quarantined_rows=0,
        total_cells=2,
        raw_input_bytes=24,
        live_objects=live_rows,
        operation_count=4,
        pass_count=1,
    )
    assert telemetry.peak_object_bytes == deep_sizeof(live_rows)

    inf_report = evaluate_efficiency(FIXTURES[2].telemetry)
    target = tmp_path / "reports" / "efficiency_report.json"
    result_path = write_efficiency_report_json(target, inf_report)

    assert result_path == target
    data = json.loads(result_path.read_text(encoding="utf-8"))
    assert data["batch_id"] == "fx-03-all-quarantined"
    assert data["passed"] is False
    assert data["metrics"]["quarantine_overhead_ratio"] == "inf"
    assert data["violations"] == [
        {
            "code": "EFF_ZERO_YIELD",
            "limit": 0.8,
            "message": (
                "Batch produced 0 valid rows; "
                "100% of records were quarantined."
            ),
            "metric_name": "yield_ratio",
            "observed": 0.0,
            "severity": "ERROR",
        }
    ]


def test_deep_sizeof_private_slots_and_module_guard() -> None:
    payload = "z" * 300

    class PrivateSlotted:
        __slots__ = ("__hidden",)

        def __init__(self, data: str) -> None:
            self.__hidden = data

    obj = PrivateSlotted(payload)
    assert deep_sizeof(obj) >= sys.getsizeof(obj) + sys.getsizeof(payload)
    assert deep_sizeof(sys) == sys.getsizeof(sys)
