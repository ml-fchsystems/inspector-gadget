import math
from dataclasses import dataclass
from enum import StrEnum


class ViolationSeverity(StrEnum):
    ERROR = "ERROR"
    WARNING = "WARNING"


class EfficiencyViolationCode(StrEnum):
    INVALID_INPUT = "EFF_INVALID_INPUT"
    ZERO_YIELD = "EFF_ZERO_YIELD"
    LOW_YIELD = "EFF_LOW_YIELD"
    HIGH_QUARANTINE_OVERHEAD = "EFF_HIGH_QUARANTINE_OVERHEAD"
    EXCESS_BYTES_PER_VALID = "EFF_EXCESS_BYTES_PER_VALID"
    EXCESS_CELLS_PER_VALID = "EFF_EXCESS_CELLS_PER_VALID"
    BATCH_MEMORY_LIMIT = "EFF_BATCH_MEMORY_LIMIT"
    EXCESS_MEMORY_PER_VALID = "EFF_EXCESS_MEMORY_PER_VALID"
    EXCESS_OPS_PER_CELL = "EFF_EXCESS_OPS_PER_CELL"
    OP_BUDGET_EXCEEDED = "EFF_OP_BUDGET_EXCEEDED"
    NON_STREAMING_MULTIPASS = "EFF_NON_STREAMING_MULTIPASS"
    RETAINED_RAW_BUFFER = "EFF_RETAINED_RAW_BUFFER"


@dataclass(frozen=True, slots=True)
class EfficiencyThresholds:
    min_yield_ratio: float = 0.80
    max_quarantine_overhead_ratio: float = 0.25
    max_bytes_per_valid_record: float = 8_192.0
    max_cells_per_valid_record: float = 128.0
    max_batch_memory_bytes: int = 536_870_912
    max_memory_bytes_per_valid_record: float = 16_384.0
    max_ops_per_cell: float = 25.0
    max_total_ops: int = 50_000_000
    require_single_pass_streaming: bool = True
    float_abs_tol: float = 1e-9

    def __post_init__(self) -> None:
        if not (0.0 <= self.min_yield_ratio <= 1.0):
            raise ValueError("min_yield_ratio must be in [0.0, 1.0]")
        if (
            math.isnan(self.max_quarantine_overhead_ratio)
            or self.max_quarantine_overhead_ratio < 0.0
        ):
            raise ValueError("max_quarantine_overhead_ratio must be >= 0.0")
        if (
            math.isnan(self.max_bytes_per_valid_record)
            or self.max_bytes_per_valid_record < 0.0
        ):
            raise ValueError("max_bytes_per_valid_record must be >= 0.0")
        if (
            math.isnan(self.max_cells_per_valid_record)
            or self.max_cells_per_valid_record < 0.0
        ):
            raise ValueError("max_cells_per_valid_record must be >= 0.0")
        if self.max_batch_memory_bytes < 0:
            raise ValueError("max_batch_memory_bytes must be >= 0")
        if (
            math.isnan(self.max_memory_bytes_per_valid_record)
            or self.max_memory_bytes_per_valid_record < 0.0
        ):
            raise ValueError("max_memory_bytes_per_valid_record must be >= 0.0")
        if math.isnan(self.max_ops_per_cell) or self.max_ops_per_cell < 0.0:
            raise ValueError("max_ops_per_cell must be >= 0.0")
        if self.max_total_ops < 0:
            raise ValueError("max_total_ops must be >= 0")
        if not math.isfinite(self.float_abs_tol) or self.float_abs_tol < 0.0:
            raise ValueError("float_abs_tol must be >= 0.0")


@dataclass(frozen=True, slots=True)
class EfficiencyInput:
    batch_id: str
    total_rows: int
    valid_rows: int
    quarantined_rows: int
    total_cells: int
    raw_input_bytes: int
    peak_object_bytes: int
    operation_count: int
    pass_count: int
    retained_raw_buffer_bytes: int = 0


@dataclass(frozen=True, slots=True)
class EfficiencyMetrics:
    yield_ratio: float
    quarantine_overhead_ratio: float
    bytes_per_valid_record: float
    cells_per_valid_record: float
    memory_bytes_per_valid_record: float
    ops_per_cell: float
    peak_object_bytes: int
    operation_count: int
    pass_count: int
    retained_raw_buffer_bytes: int


@dataclass(frozen=True, slots=True)
class EfficiencyViolation:
    code: EfficiencyViolationCode
    severity: ViolationSeverity
    metric_name: str
    observed: float
    limit: float
    message: str


@dataclass(frozen=True, slots=True)
class EfficiencyReport:
    batch_id: str
    passed: bool
    metrics: EfficiencyMetrics
    violations: tuple[EfficiencyViolation, ...]


def compute_efficiency_metrics(telemetry: EfficiencyInput) -> EfficiencyMetrics:
    if telemetry.total_rows == 0:
        yield_ratio = 1.0
    else:
        yield_ratio = telemetry.valid_rows / telemetry.total_rows

    if telemetry.valid_rows == 0:
        if telemetry.quarantined_rows == 0:
            quarantine_overhead_ratio = 0.0
            bytes_per_valid_record = 0.0
            cells_per_valid_record = 0.0
            memory_bytes_per_valid_record = 0.0
        else:
            quarantine_overhead_ratio = math.inf
            bytes_per_valid_record = (
                math.inf if telemetry.raw_input_bytes > 0 else 0.0
            )
            cells_per_valid_record = (
                math.inf if telemetry.total_cells > 0 else 0.0
            )
            memory_bytes_per_valid_record = (
                math.inf if telemetry.peak_object_bytes > 0 else 0.0
            )
    else:
        quarantine_overhead_ratio = (
            telemetry.quarantined_rows / telemetry.valid_rows
        )
        bytes_per_valid_record = (
            telemetry.raw_input_bytes / telemetry.valid_rows
        )
        cells_per_valid_record = telemetry.total_cells / telemetry.valid_rows
        memory_bytes_per_valid_record = (
            telemetry.peak_object_bytes / telemetry.valid_rows
        )

    ops_per_cell = (
        telemetry.operation_count / telemetry.total_cells
        if telemetry.total_cells > 0
        else 0.0
    )

    return EfficiencyMetrics(
        yield_ratio=yield_ratio,
        quarantine_overhead_ratio=quarantine_overhead_ratio,
        bytes_per_valid_record=bytes_per_valid_record,
        cells_per_valid_record=cells_per_valid_record,
        memory_bytes_per_valid_record=memory_bytes_per_valid_record,
        ops_per_cell=ops_per_cell,
        peak_object_bytes=telemetry.peak_object_bytes,
        operation_count=telemetry.operation_count,
        pass_count=telemetry.pass_count,
        retained_raw_buffer_bytes=telemetry.retained_raw_buffer_bytes,
    )


def _validate_input_invariants(
    telemetry: EfficiencyInput,
) -> tuple[EfficiencyViolation, ...]:
    issues: list[EfficiencyViolation] = []
    non_negative_fields = (
        ("total_rows", telemetry.total_rows),
        ("valid_rows", telemetry.valid_rows),
        ("quarantined_rows", telemetry.quarantined_rows),
        ("total_cells", telemetry.total_cells),
        ("raw_input_bytes", telemetry.raw_input_bytes),
        ("peak_object_bytes", telemetry.peak_object_bytes),
        ("operation_count", telemetry.operation_count),
        ("pass_count", telemetry.pass_count),
        ("retained_raw_buffer_bytes", telemetry.retained_raw_buffer_bytes),
    )
    for name, value in non_negative_fields:
        if value < 0:
            issues.append(
                EfficiencyViolation(
                    code=EfficiencyViolationCode.INVALID_INPUT,
                    severity=ViolationSeverity.ERROR,
                    metric_name=name,
                    observed=float(value),
                    limit=0.0,
                    message=f"{name} must be non-negative (got {value})",
                )
            )
    if telemetry.valid_rows + telemetry.quarantined_rows != telemetry.total_rows:
        issues.append(
            EfficiencyViolation(
                code=EfficiencyViolationCode.INVALID_INPUT,
                severity=ViolationSeverity.ERROR,
                metric_name="total_rows",
                observed=float(
                    telemetry.valid_rows + telemetry.quarantined_rows
                ),
                limit=float(telemetry.total_rows),
                message=(
                    "valid_rows + quarantined_rows must equal total_rows "
                    f"({telemetry.valid_rows} + {telemetry.quarantined_rows} "
                    f"!= {telemetry.total_rows})"
                ),
            )
        )
    return tuple(issues)


def evaluate_efficiency(
    telemetry: EfficiencyInput,
    thresholds: EfficiencyThresholds | None = None,
) -> EfficiencyReport:
    cfg = thresholds if thresholds is not None else EfficiencyThresholds()
    input_violations = _validate_input_invariants(telemetry)
    if input_violations:
        zero_metrics = EfficiencyMetrics(
            yield_ratio=0.0,
            quarantine_overhead_ratio=0.0,
            bytes_per_valid_record=0.0,
            cells_per_valid_record=0.0,
            memory_bytes_per_valid_record=0.0,
            ops_per_cell=0.0,
            peak_object_bytes=telemetry.peak_object_bytes,
            operation_count=telemetry.operation_count,
            pass_count=telemetry.pass_count,
            retained_raw_buffer_bytes=telemetry.retained_raw_buffer_bytes,
        )
        return EfficiencyReport(
            batch_id=telemetry.batch_id,
            passed=False,
            metrics=zero_metrics,
            violations=input_violations,
        )

    metrics = compute_efficiency_metrics(telemetry)
    tol = cfg.float_abs_tol
    violations: list[EfficiencyViolation] = []

    if telemetry.total_rows > 0 and telemetry.valid_rows == 0:
        violations.append(
            EfficiencyViolation(
                code=EfficiencyViolationCode.ZERO_YIELD,
                severity=ViolationSeverity.ERROR,
                metric_name="yield_ratio",
                observed=0.0,
                limit=cfg.min_yield_ratio,
                message=(
                    "Batch produced 0 valid rows; "
                    "100% of records were quarantined."
                ),
            )
        )
    elif telemetry.total_rows > 0:
        if metrics.yield_ratio + tol < cfg.min_yield_ratio:
            violations.append(
                EfficiencyViolation(
                    code=EfficiencyViolationCode.LOW_YIELD,
                    severity=ViolationSeverity.ERROR,
                    metric_name="yield_ratio",
                    observed=metrics.yield_ratio,
                    limit=cfg.min_yield_ratio,
                    message=(
                        f"yield_ratio {metrics.yield_ratio:.6f} is below "
                        f"minimum {cfg.min_yield_ratio:.6f}."
                    ),
                )
            )
        if (
            metrics.quarantine_overhead_ratio - tol
            > cfg.max_quarantine_overhead_ratio
        ):
            violations.append(
                EfficiencyViolation(
                    code=EfficiencyViolationCode.HIGH_QUARANTINE_OVERHEAD,
                    severity=ViolationSeverity.ERROR,
                    metric_name="quarantine_overhead_ratio",
                    observed=metrics.quarantine_overhead_ratio,
                    limit=cfg.max_quarantine_overhead_ratio,
                    message=(
                        "quarantine_overhead_ratio "
                        f"{metrics.quarantine_overhead_ratio:.6f} "
                        "exceeds maximum "
                        f"{cfg.max_quarantine_overhead_ratio:.6f}."
                    ),
                )
            )
        if (
            metrics.bytes_per_valid_record - tol
            > cfg.max_bytes_per_valid_record
        ):
            violations.append(
                EfficiencyViolation(
                    code=EfficiencyViolationCode.EXCESS_BYTES_PER_VALID,
                    severity=ViolationSeverity.ERROR,
                    metric_name="bytes_per_valid_record",
                    observed=metrics.bytes_per_valid_record,
                    limit=cfg.max_bytes_per_valid_record,
                    message=(
                        "bytes_per_valid_record "
                        f"{metrics.bytes_per_valid_record:.2f} "
                        f"exceeds maximum {cfg.max_bytes_per_valid_record:.2f}."
                    ),
                )
            )
        if (
            metrics.cells_per_valid_record - tol
            > cfg.max_cells_per_valid_record
        ):
            violations.append(
                EfficiencyViolation(
                    code=EfficiencyViolationCode.EXCESS_CELLS_PER_VALID,
                    severity=ViolationSeverity.ERROR,
                    metric_name="cells_per_valid_record",
                    observed=metrics.cells_per_valid_record,
                    limit=cfg.max_cells_per_valid_record,
                    message=(
                        "cells_per_valid_record "
                        f"{metrics.cells_per_valid_record:.2f} "
                        f"exceeds maximum {cfg.max_cells_per_valid_record:.2f}."
                    ),
                )
            )
        if (
            metrics.memory_bytes_per_valid_record - tol
            > cfg.max_memory_bytes_per_valid_record
        ):
            violations.append(
                EfficiencyViolation(
                    code=EfficiencyViolationCode.EXCESS_MEMORY_PER_VALID,
                    severity=ViolationSeverity.ERROR,
                    metric_name="memory_bytes_per_valid_record",
                    observed=metrics.memory_bytes_per_valid_record,
                    limit=cfg.max_memory_bytes_per_valid_record,
                    message=(
                        "memory_bytes_per_valid_record "
                        f"{metrics.memory_bytes_per_valid_record:.2f} "
                        "exceeds maximum "
                        f"{cfg.max_memory_bytes_per_valid_record:.2f}."
                    ),
                )
            )

    if metrics.peak_object_bytes > cfg.max_batch_memory_bytes:
        violations.append(
            EfficiencyViolation(
                code=EfficiencyViolationCode.BATCH_MEMORY_LIMIT,
                severity=ViolationSeverity.ERROR,
                metric_name="peak_object_bytes",
                observed=float(metrics.peak_object_bytes),
                limit=float(cfg.max_batch_memory_bytes),
                message=(
                    f"peak_object_bytes {metrics.peak_object_bytes} "
                    f"exceeds batch limit {cfg.max_batch_memory_bytes}."
                ),
            )
        )

    if metrics.ops_per_cell - tol > cfg.max_ops_per_cell:
        violations.append(
            EfficiencyViolation(
                code=EfficiencyViolationCode.EXCESS_OPS_PER_CELL,
                severity=ViolationSeverity.ERROR,
                metric_name="ops_per_cell",
                observed=metrics.ops_per_cell,
                limit=cfg.max_ops_per_cell,
                message=(
                    f"ops_per_cell {metrics.ops_per_cell:.2f} "
                    f"exceeds maximum {cfg.max_ops_per_cell:.2f}."
                ),
            )
        )

    if metrics.operation_count > cfg.max_total_ops:
        violations.append(
            EfficiencyViolation(
                code=EfficiencyViolationCode.OP_BUDGET_EXCEEDED,
                severity=ViolationSeverity.ERROR,
                metric_name="operation_count",
                observed=float(metrics.operation_count),
                limit=float(cfg.max_total_ops),
                message=(
                    f"operation_count {metrics.operation_count} "
                    f"exceeds budget {cfg.max_total_ops}."
                ),
            )
        )

    if cfg.require_single_pass_streaming:
        if metrics.pass_count > 1:
            violations.append(
                EfficiencyViolation(
                    code=EfficiencyViolationCode.NON_STREAMING_MULTIPASS,
                    severity=ViolationSeverity.ERROR,
                    metric_name="pass_count",
                    observed=float(metrics.pass_count),
                    limit=1.0,
                    message=(
                        f"pass_count {metrics.pass_count} violates single-pass "
                        "streaming invariant (limit 1)."
                    ),
                )
            )
        if metrics.retained_raw_buffer_bytes > 0:
            violations.append(
                EfficiencyViolation(
                    code=EfficiencyViolationCode.RETAINED_RAW_BUFFER,
                    severity=ViolationSeverity.ERROR,
                    metric_name="retained_raw_buffer_bytes",
                    observed=float(metrics.retained_raw_buffer_bytes),
                    limit=0.0,
                    message=(
                        "retained_raw_buffer_bytes "
                        f"{metrics.retained_raw_buffer_bytes} "
                        "violates zero-retention streaming invariant."
                    ),
                )
            )

    has_error = any(v.severity is ViolationSeverity.ERROR for v in violations)
    return EfficiencyReport(
        batch_id=telemetry.batch_id,
        passed=not has_error,
        metrics=metrics,
        violations=tuple(violations),
    )
