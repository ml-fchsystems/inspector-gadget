import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from types import MappingProxyType
from typing import NewType, Protocol

RowId = NewType("RowId", str)
DefectClass = NewType("DefectClass", str)
FixtureId = NewType("FixtureId", str)

FieldValue = str | int | float | bool | Decimal | None
RowFields = Mapping[str, FieldValue]

QUANT_6 = Decimal("0.000001")
DEC_ONE = Decimal("1.000000")
DEC_ZERO = Decimal("0.000000")


class ViolationCode(StrEnum):
    EFF_MISSED_DEFECT = "EFF_MISSED_DEFECT"
    EFF_FALSE_QUARANTINE = "EFF_FALSE_QUARANTINE"
    EFF_SEMANTIC_CORRUPTION = "EFF_SEMANTIC_CORRUPTION"
    EFF_ROW_MISSING = "EFF_ROW_MISSING"
    EFF_ROW_UNEXPECTED = "EFF_ROW_UNEXPECTED"
    EFF_ROW_DUPLICATE = "EFF_ROW_DUPLICATE"
    EFF_RECALL_BELOW_THRESHOLD = "EFF_RECALL_BELOW_THRESHOLD"
    EFF_PRECISION_BELOW_THRESHOLD = "EFF_PRECISION_BELOW_THRESHOLD"
    EFF_FQR_EXCEEDED = "EFF_FQR_EXCEEDED"
    EFF_SEMANTIC_BELOW_THRESHOLD = "EFF_SEMANTIC_BELOW_THRESHOLD"
    EFF_COVERAGE_INCOMPLETE = "EFF_COVERAGE_INCOMPLETE"
    EFF_EMPTY_GOLDEN_REFERENCE = "EFF_EMPTY_GOLDEN_REFERENCE"


class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"


def _freeze_fields(raw: RowFields) -> MappingProxyType[str, FieldValue]:
    return MappingProxyType(dict(raw))


@dataclass(frozen=True, slots=True)
class GoldenValidRow:
    row_id: RowId
    fields: RowFields

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", _freeze_fields(self.fields))


@dataclass(frozen=True, slots=True)
class GoldenDefectRow:
    row_id: RowId
    defect_class: DefectClass
    raw_fields: RowFields = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_fields", _freeze_fields(self.raw_fields))


@dataclass(frozen=True, slots=True)
class ActualValidRow:
    row_id: RowId
    fields: RowFields

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", _freeze_fields(self.fields))


@dataclass(frozen=True, slots=True)
class GoldenFixture:
    fixture_id: FixtureId
    expected_valid: tuple[GoldenValidRow, ...]
    expected_quarantined: tuple[GoldenDefectRow, ...]


@dataclass(frozen=True, slots=True)
class PipelineOutput:
    fixture_id: FixtureId
    actual_valid: tuple[ActualValidRow, ...]
    actual_quarantined: tuple[RowId, ...]


@dataclass(frozen=True, slots=True)
class EffectivenessThresholds:
    min_defect_detection_rate: Decimal = DEC_ONE
    min_precision: Decimal = DEC_ONE
    max_false_quarantine_rate: Decimal = DEC_ZERO
    min_semantic_preservation_passed: Decimal = DEC_ONE
    min_semantic_preservation_expected: Decimal = DEC_ONE
    min_invariant_coverage: Decimal = DEC_ONE
    allow_empty_golden_reference: bool = False
    strict_class_coverage: bool = False

    def __post_init__(self) -> None:
        ratio_fields = (
            ("min_defect_detection_rate", self.min_defect_detection_rate),
            ("min_precision", self.min_precision),
            ("max_false_quarantine_rate", self.max_false_quarantine_rate),
            (
                "min_semantic_preservation_passed",
                self.min_semantic_preservation_passed,
            ),
            (
                "min_semantic_preservation_expected",
                self.min_semantic_preservation_expected,
            ),
            ("min_invariant_coverage", self.min_invariant_coverage),
        )
        for name, value in ratio_fields:
            if not value.is_finite() or not (DEC_ZERO <= value <= DEC_ONE):
                raise ValueError(f"{name} must be finite and in [0, 1]")


DEFAULT_THRESHOLDS = EffectivenessThresholds()


@dataclass(frozen=True, slots=True)
class EffectivenessViolation:
    code: ViolationCode
    severity: Severity
    message: str
    row_id: RowId | None = None
    defect_class: DefectClass | None = None


@dataclass(frozen=True, slots=True)
class ConfusionCounts:
    expected_valid_count: int
    expected_defect_count: int
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    missing_count: int
    unexpected_count: int
    duplicate_count: int
    semantically_preserved_count: int
    semantically_corrupted_count: int


@dataclass(frozen=True, slots=True)
class EffectivenessMetrics:
    defect_detection_rate: Decimal
    defect_miss_rate: Decimal
    precision: Decimal
    false_quarantine_rate: Decimal
    f1_score: Decimal
    semantic_preservation_passed: Decimal
    semantic_preservation_expected: Decimal
    invariant_coverage: Decimal


@dataclass(frozen=True, slots=True)
class EffectivenessReport:
    fixture_id: FixtureId
    passed: bool
    counts: ConfusionCounts
    metrics: EffectivenessMetrics
    violations: tuple[EffectivenessViolation, ...]
    corrupted_fields_by_row: Mapping[RowId, tuple[str, ...]]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "corrupted_fields_by_row",
            MappingProxyType(dict(self.corrupted_fields_by_row)),
        )


@dataclass(frozen=True, slots=True)
class SuiteRegressionReport:
    total_fixtures: int
    passed_fixtures: int
    failed_fixtures: int
    regression_pass_rate: Decimal
    passed: bool
    fixture_reports: tuple[EffectivenessReport, ...]
    violations: tuple[EffectivenessViolation, ...]


class GoldenFixtureLoader(Protocol):
    """Port implemented in adapters/ (e.g., JSON/YAML/Parquet fixture readers)."""

    def load_fixture(self, fixture_id: FixtureId) -> GoldenFixture: ...


def safe_ratio(
    numerator: int,
    denominator: int,
    *,
    zero_den_value: Decimal,
) -> Decimal:
    if denominator == 0:
        return zero_den_value
    return (Decimal(numerator) / Decimal(denominator)).quantize(
        QUANT_6,
        rounding=ROUND_HALF_UP,
    )


def _field_values_equal(expected: FieldValue, actual: FieldValue) -> bool:
    if type(expected) is not type(actual):
        return False
    if (
        isinstance(expected, float)
        and isinstance(actual, float)
        and math.isnan(expected)
        and math.isnan(actual)
    ):
        return True
    if (
        isinstance(expected, Decimal)
        and isinstance(actual, Decimal)
        and (expected.is_nan() or actual.is_nan())
    ):
        return expected.is_nan() and actual.is_nan()
    return expected == actual


def _diff_fields(
    expected: RowFields,
    actual: RowFields,
) -> tuple[str, ...]:
    corrupted: list[str] = []
    for key in sorted(set(expected) | set(actual)):
        if (
            key not in expected
            or key not in actual
            or not _field_values_equal(expected[key], actual[key])
        ):
            corrupted.append(key)
    return tuple(corrupted)


def evaluate_effectiveness(
    golden: GoldenFixture,
    actual: PipelineOutput,
    *,
    thresholds: EffectivenessThresholds = DEFAULT_THRESHOLDS,
) -> EffectivenessReport:
    """Pure, deterministic evaluation of pipeline outputs against golden truth."""
    if golden.fixture_id != actual.fixture_id:
        raise ValueError(
            f"Fixture ID mismatch: golden={golden.fixture_id!r} "
            f"!= actual={actual.fixture_id!r}"
        )
    expected_valid_by_id: dict[RowId, GoldenValidRow] = {}
    for valid_row in golden.expected_valid:
        if valid_row.row_id in expected_valid_by_id:
            raise ValueError(
                f"Duplicate expected_valid row_id: {valid_row.row_id}"
            )
        expected_valid_by_id[valid_row.row_id] = valid_row

    expected_defect_by_id: dict[RowId, GoldenDefectRow] = {}
    for defect_row in golden.expected_quarantined:
        if defect_row.row_id in expected_defect_by_id:
            raise ValueError(
                f"Duplicate expected_quarantined row_id: {defect_row.row_id}"
            )
        if defect_row.row_id in expected_valid_by_id:
            raise ValueError(
                f"RowId appears in both expected buckets: {defect_row.row_id}"
            )
        expected_defect_by_id[defect_row.row_id] = defect_row

    v_exp = set(expected_valid_by_id)
    d_exp = set(expected_defect_by_id)
    g_all = v_exp | d_exp

    actual_valid_by_id: dict[RowId, ActualValidRow] = {}
    valid_counts: dict[RowId, int] = {}
    for actual_row in actual.actual_valid:
        valid_counts[actual_row.row_id] = (
            valid_counts.get(actual_row.row_id, 0) + 1
        )
        if actual_row.row_id not in actual_valid_by_id:
            actual_valid_by_id[actual_row.row_id] = actual_row

    quar_counts: dict[RowId, int] = {}
    for quar_id in actual.actual_quarantined:
        quar_counts[quar_id] = quar_counts.get(quar_id, 0) + 1

    v_raw = set(valid_counts)
    q_raw = set(quar_counts)
    cross_overlap = v_raw & q_raw
    dup_ids = (
        {rid for rid, count in valid_counts.items() if count > 1}
        | {rid for rid, count in quar_counts.items() if count > 1}
        | cross_overlap
    )

    v_act = v_raw - cross_overlap
    q_act = q_raw - cross_overlap
    a_all = v_raw | q_raw

    tp_ids = d_exp & q_act
    fn_ids = d_exp & v_act
    fp_ids = v_exp & q_act
    tn_ids = v_exp & v_act
    missing_ids = g_all - a_all
    unexpected_ids = a_all - g_all

    corrupted_fields_by_row: dict[RowId, tuple[str, ...]] = {}
    preserved_count = 0
    for valid_row in golden.expected_valid:
        rid = valid_row.row_id
        if rid not in tn_ids:
            continue
        diff = _diff_fields(valid_row.fields, actual_valid_by_id[rid].fields)
        if diff:
            corrupted_fields_by_row[rid] = diff
        else:
            preserved_count += 1
    corrupted_count = len(corrupted_fields_by_row)

    expected_valid_count = len(v_exp)
    expected_defect_count = len(d_exp)
    tp = len(tp_ids)
    fp = len(fp_ids)
    fn = len(fn_ids)
    tn = len(tn_ids)
    missing_count = len(missing_ids)
    unexpected_count = len(unexpected_ids)
    duplicate_count = len(dup_ids)

    ddr = safe_ratio(tp, expected_defect_count, zero_den_value=DEC_ONE)
    fnr = safe_ratio(
        expected_defect_count - tp,
        expected_defect_count,
        zero_den_value=DEC_ZERO,
    )
    precision = safe_ratio(
        tp,
        len(q_act),
        zero_den_value=DEC_ONE if expected_defect_count == 0 else DEC_ZERO,
    )
    fqr = safe_ratio(fp, expected_valid_count, zero_den_value=DEC_ZERO)
    f1_zero_den = (
        DEC_ONE
        if (
            expected_defect_count == 0
            and len(g_all) == len(a_all)
            and missing_count == 0
            and duplicate_count == 0
        )
        else DEC_ZERO
    )
    f1 = safe_ratio(2 * tp, 2 * tp + fp + fn, zero_den_value=f1_zero_den)
    sps_passed = safe_ratio(
        preserved_count,
        tn,
        zero_den_value=DEC_ONE if expected_valid_count == 0 else DEC_ZERO,
    )
    sps_expected = safe_ratio(
        preserved_count,
        expected_valid_count,
        zero_den_value=DEC_ONE,
    )

    rows_by_class: dict[DefectClass, list[RowId]] = {}
    for defect_row in golden.expected_quarantined:
        rows_by_class.setdefault(defect_row.defect_class, []).append(
            defect_row.row_id
        )
    if thresholds.strict_class_coverage:
        covered_classes = sum(
            1
            for rids in rows_by_class.values()
            if all(rid in tp_ids for rid in rids)
        )
    else:
        covered_classes = sum(
            1
            for rids in rows_by_class.values()
            if any(rid in tp_ids for rid in rids)
        )
    inv_cov = safe_ratio(
        covered_classes,
        len(rows_by_class),
        zero_den_value=DEC_ONE,
    )

    counts = ConfusionCounts(
        expected_valid_count=expected_valid_count,
        expected_defect_count=expected_defect_count,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        true_negatives=tn,
        missing_count=missing_count,
        unexpected_count=unexpected_count,
        duplicate_count=duplicate_count,
        semantically_preserved_count=preserved_count,
        semantically_corrupted_count=corrupted_count,
    )
    metrics = EffectivenessMetrics(
        defect_detection_rate=ddr,
        defect_miss_rate=fnr,
        precision=precision,
        false_quarantine_rate=fqr,
        f1_score=f1,
        semantic_preservation_passed=sps_passed,
        semantic_preservation_expected=sps_expected,
        invariant_coverage=inv_cov,
    )

    violations: list[EffectivenessViolation] = []

    if len(g_all) == 0 and not thresholds.allow_empty_golden_reference:
        violations.append(
            EffectivenessViolation(
                code=ViolationCode.EFF_EMPTY_GOLDEN_REFERENCE,
                severity=Severity.ERROR,
                message="Golden fixture contains zero reference rows.",
            )
        )

    for defect_row in golden.expected_quarantined:
        if defect_row.row_id in fn_ids:
            violations.append(
                EffectivenessViolation(
                    code=ViolationCode.EFF_MISSED_DEFECT,
                    severity=Severity.ERROR,
                    message=(
                        f"Defective row {defect_row.row_id} "
                        f"({defect_row.defect_class}) escaped into valid_rows."
                    ),
                    row_id=defect_row.row_id,
                    defect_class=defect_row.defect_class,
                )
            )

    for valid_row in golden.expected_valid:
        if valid_row.row_id in fp_ids:
            violations.append(
                EffectivenessViolation(
                    code=ViolationCode.EFF_FALSE_QUARANTINE,
                    severity=Severity.ERROR,
                    message=(
                        f"Valid row {valid_row.row_id} was falsely quarantined."
                    ),
                    row_id=valid_row.row_id,
                )
            )

    for valid_row in golden.expected_valid:
        rid = valid_row.row_id
        if rid in corrupted_fields_by_row:
            bad_fields = ", ".join(corrupted_fields_by_row[rid])
            violations.append(
                EffectivenessViolation(
                    code=ViolationCode.EFF_SEMANTIC_CORRUPTION,
                    severity=Severity.ERROR,
                    message=(
                        f"Valid row {rid} had corrupted fields: {bad_fields}."
                    ),
                    row_id=rid,
                )
            )

    for valid_row in golden.expected_valid:
        if valid_row.row_id in missing_ids:
            violations.append(
                EffectivenessViolation(
                    code=ViolationCode.EFF_ROW_MISSING,
                    severity=Severity.ERROR,
                    message=f"Expected valid row {valid_row.row_id} is missing.",
                    row_id=valid_row.row_id,
                )
            )
    for defect_row in golden.expected_quarantined:
        if defect_row.row_id in missing_ids:
            violations.append(
                EffectivenessViolation(
                    code=ViolationCode.EFF_ROW_MISSING,
                    severity=Severity.ERROR,
                    message=(
                        f"Expected defect row {defect_row.row_id} is missing."
                    ),
                    row_id=defect_row.row_id,
                    defect_class=defect_row.defect_class,
                )
            )

    for rid in sorted(unexpected_ids):
        violations.append(
            EffectivenessViolation(
                code=ViolationCode.EFF_ROW_UNEXPECTED,
                severity=Severity.ERROR,
                message=f"Unexpected output row {rid} not in golden fixture.",
                row_id=rid,
            )
        )

    for rid in sorted(dup_ids):
        violations.append(
            EffectivenessViolation(
                code=ViolationCode.EFF_ROW_DUPLICATE,
                severity=Severity.ERROR,
                message=(
                    f"Duplicate or cross-bucket overlapping output row {rid}."
                ),
                row_id=rid,
            )
        )

    if ddr < thresholds.min_defect_detection_rate:
        violations.append(
            EffectivenessViolation(
                code=ViolationCode.EFF_RECALL_BELOW_THRESHOLD,
                severity=Severity.ERROR,
                message=(
                    f"defect_detection_rate {ddr} is below "
                    f"minimum {thresholds.min_defect_detection_rate}."
                ),
            )
        )

    if precision < thresholds.min_precision:
        violations.append(
            EffectivenessViolation(
                code=ViolationCode.EFF_PRECISION_BELOW_THRESHOLD,
                severity=Severity.ERROR,
                message=(
                    f"precision {precision} is below "
                    f"minimum {thresholds.min_precision}."
                ),
            )
        )

    if fqr > thresholds.max_false_quarantine_rate:
        violations.append(
            EffectivenessViolation(
                code=ViolationCode.EFF_FQR_EXCEEDED,
                severity=Severity.ERROR,
                message=(
                    f"false_quarantine_rate {fqr} exceeds "
                    f"maximum {thresholds.max_false_quarantine_rate}."
                ),
            )
        )

    if (
        sps_passed < thresholds.min_semantic_preservation_passed
        or sps_expected < thresholds.min_semantic_preservation_expected
    ):
        violations.append(
            EffectivenessViolation(
                code=ViolationCode.EFF_SEMANTIC_BELOW_THRESHOLD,
                severity=Severity.ERROR,
                message=(
                    f"Semantic preservation (passed={sps_passed}, "
                    f"expected={sps_expected}) fell below threshold."
                ),
            )
        )

    if inv_cov < thresholds.min_invariant_coverage:
        violations.append(
            EffectivenessViolation(
                code=ViolationCode.EFF_COVERAGE_INCOMPLETE,
                severity=Severity.ERROR,
                message=(
                    f"invariant_coverage {inv_cov} is below "
                    f"minimum {thresholds.min_invariant_coverage}."
                ),
            )
        )

    has_error = any(v.severity is Severity.ERROR for v in violations)
    return EffectivenessReport(
        fixture_id=golden.fixture_id,
        passed=not has_error,
        counts=counts,
        metrics=metrics,
        violations=tuple(violations),
        corrupted_fields_by_row=corrupted_fields_by_row,
    )


def evaluate_suite_regression(
    pairs: Sequence[tuple[GoldenFixture, PipelineOutput]],
    *,
    thresholds: EffectivenessThresholds = DEFAULT_THRESHOLDS,
    min_regression_pass_rate: Decimal = DEC_ONE,
) -> SuiteRegressionReport:
    """Pure suite-level aggregation returning Regression Pass Rate and gate."""
    if not min_regression_pass_rate.is_finite() or not (
        DEC_ZERO <= min_regression_pass_rate <= DEC_ONE
    ):
        raise ValueError("min_regression_pass_rate must be finite and in [0, 1]")

    total_fixtures = len(pairs)
    if total_fixtures == 0:
        return SuiteRegressionReport(
            total_fixtures=0,
            passed_fixtures=0,
            failed_fixtures=0,
            regression_pass_rate=DEC_ZERO,
            passed=False,
            fixture_reports=(),
            violations=(
                EffectivenessViolation(
                    code=ViolationCode.EFF_EMPTY_GOLDEN_REFERENCE,
                    severity=Severity.ERROR,
                    message="Empty test suite cannot pass verification.",
                ),
            ),
        )

    fixture_reports = tuple(
        evaluate_effectiveness(golden, actual, thresholds=thresholds)
        for golden, actual in pairs
    )
    passed_fixtures = sum(1 for report in fixture_reports if report.passed)
    failed_fixtures = total_fixtures - passed_fixtures
    regression_pass_rate = safe_ratio(
        passed_fixtures,
        total_fixtures,
        zero_den_value=DEC_ZERO,
    )

    return SuiteRegressionReport(
        total_fixtures=total_fixtures,
        passed_fixtures=passed_fixtures,
        failed_fixtures=failed_fixtures,
        regression_pass_rate=regression_pass_rate,
        passed=regression_pass_rate >= min_regression_pass_rate,
        fixture_reports=fixture_reports,
        violations=(),
    )
