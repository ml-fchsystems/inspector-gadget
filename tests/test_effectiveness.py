import json
from dataclasses import FrozenInstanceError
from decimal import Decimal
from pathlib import Path

import pytest

from code_inspector.adapters.effectiveness_io import (
    JsonGoldenFixtureLoader,
    write_effectiveness_report_json,
)
from code_inspector.core.effectiveness import (
    DEC_ONE,
    DEC_ZERO,
    ActualValidRow,
    ConfusionCounts,
    DefectClass,
    EffectivenessMetrics,
    EffectivenessThresholds,
    FixtureId,
    GoldenDefectRow,
    GoldenFixture,
    GoldenFixtureLoader,
    GoldenValidRow,
    PipelineOutput,
    RowId,
    ViolationCode,
    evaluate_effectiveness,
    evaluate_suite_regression,
)

FIXTURE_1_GOLDEN = GoldenFixture(
    fixture_id=FixtureId("fix_01_nominal_zero_defect"),
    expected_valid=(
        GoldenValidRow(
            RowId("r1"), {"id": 1, "sku": "A-100", "amount_cents": 1250}
        ),
        GoldenValidRow(
            RowId("r2"), {"id": 2, "sku": "B-200", "amount_cents": 3000}
        ),
        GoldenValidRow(
            RowId("r3"), {"id": 3, "sku": "C-300", "amount_cents": 0}
        ),
        GoldenValidRow(
            RowId("r4"), {"id": 4, "sku": "D-400", "amount_cents": 9900}
        ),
    ),
    expected_quarantined=(),
)
FIXTURE_1_ACTUAL = PipelineOutput(
    fixture_id=FixtureId("fix_01_nominal_zero_defect"),
    actual_valid=(
        ActualValidRow(
            RowId("r1"), {"id": 1, "sku": "A-100", "amount_cents": 1250}
        ),
        ActualValidRow(
            RowId("r2"), {"id": 2, "sku": "B-200", "amount_cents": 3000}
        ),
        ActualValidRow(
            RowId("r3"), {"id": 3, "sku": "C-300", "amount_cents": 0}
        ),
        ActualValidRow(
            RowId("r4"), {"id": 4, "sku": "D-400", "amount_cents": 9900}
        ),
    ),
    actual_quarantined=(),
)

FIXTURE_2_GOLDEN = GoldenFixture(
    fixture_id=FixtureId("fix_02_clean_defect_catch"),
    expected_valid=(
        GoldenValidRow(
            RowId("r1"), {"id": 1, "email": "alice@example.com", "age": 30}
        ),
        GoldenValidRow(
            RowId("r2"), {"id": 2, "email": "bob@example.com", "age": 42}
        ),
        GoldenValidRow(
            RowId("r3"), {"id": 3, "email": "carol@example.com", "age": 25}
        ),
    ),
    expected_quarantined=(
        GoldenDefectRow(
            RowId("r4"),
            DefectClass("INVALID_EMAIL"),
            {"id": 4, "email": "bad", "age": 20},
        ),
        GoldenDefectRow(
            RowId("r5"),
            DefectClass("NEGATIVE_AGE"),
            {"id": 5, "email": "dan@example.com", "age": -1},
        ),
        GoldenDefectRow(
            RowId("r6"),
            DefectClass("NEGATIVE_AGE"),
            {"id": 6, "email": "eve@example.com", "age": -99},
        ),
    ),
)
FIXTURE_2_ACTUAL = PipelineOutput(
    fixture_id=FixtureId("fix_02_clean_defect_catch"),
    actual_valid=(
        ActualValidRow(
            RowId("r1"), {"id": 1, "email": "alice@example.com", "age": 30}
        ),
        ActualValidRow(
            RowId("r2"), {"id": 2, "email": "bob@example.com", "age": 42}
        ),
        ActualValidRow(
            RowId("r3"), {"id": 3, "email": "carol@example.com", "age": 25}
        ),
    ),
    actual_quarantined=(RowId("r4"), RowId("r5"), RowId("r6")),
)

FIXTURE_3_GOLDEN = GoldenFixture(
    fixture_id=FixtureId("fix_03_fq_and_missed_defect"),
    expected_valid=(
        GoldenValidRow(RowId("r1"), {"id": 1, "country": "US", "amount": 100}),
        GoldenValidRow(RowId("r2"), {"id": 2, "country": "PH", "amount": 250}),
        GoldenValidRow(RowId("r3"), {"id": 3, "country": "JP", "amount": 400}),
        GoldenValidRow(RowId("r4"), {"id": 4, "country": "DE", "amount": 500}),
    ),
    expected_quarantined=(
        GoldenDefectRow(
            RowId("r5"),
            DefectClass("NULL_KEY"),
            {"id": None, "country": "US", "amount": 10},
        ),
        GoldenDefectRow(
            RowId("r6"),
            DefectClass("CURRENCY_MISMATCH"),
            {"id": 6, "country": "XX", "amount": -10},
        ),
    ),
)
FIXTURE_3_ACTUAL = PipelineOutput(
    fixture_id=FixtureId("fix_03_fq_and_missed_defect"),
    actual_valid=(
        ActualValidRow(RowId("r1"), {"id": 1, "country": "US", "amount": 100}),
        ActualValidRow(RowId("r2"), {"id": 2, "country": "PH", "amount": 250}),
        ActualValidRow(RowId("r4"), {"id": 4, "country": "DE", "amount": 500}),
        ActualValidRow(RowId("r6"), {"id": 6, "country": "XX", "amount": -10}),
    ),
    actual_quarantined=(RowId("r3"), RowId("r5")),
)

FIXTURE_4_GOLDEN = GoldenFixture(
    fixture_id=FixtureId("fix_04_silent_semantic_corruption"),
    expected_valid=(
        GoldenValidRow(
            RowId("r1"), {"id": 1, "price": "19.99", "currency": "USD"}
        ),
        GoldenValidRow(
            RowId("r2"), {"id": 2, "price": "45.00", "currency": "EUR"}
        ),
        GoldenValidRow(
            RowId("r3"), {"id": 3, "price": "12.50", "currency": "USD"}
        ),
        GoldenValidRow(
            RowId("r4"), {"id": 4, "price": "8.75", "currency": "GBP"}
        ),
    ),
    expected_quarantined=(
        GoldenDefectRow(
            RowId("r5"),
            DefectClass("NEGATIVE_PRICE"),
            {"id": 5, "price": "-5.00", "currency": "USD"},
        ),
    ),
)
FIXTURE_4_ACTUAL = PipelineOutput(
    fixture_id=FixtureId("fix_04_silent_semantic_corruption"),
    actual_valid=(
        ActualValidRow(
            RowId("r1"), {"id": 1, "price": "19.99", "currency": "USD"}
        ),
        ActualValidRow(
            RowId("r2"), {"id": 2, "price": "45.00", "currency": "USD"}
        ),
        ActualValidRow(
            RowId("r3"), {"id": 3, "price": "12.5", "currency": "USD"}
        ),
        ActualValidRow(
            RowId("r4"), {"id": 4, "price": "8.75", "currency": "GBP"}
        ),
    ),
    actual_quarantined=(RowId("r5"),),
)

FIXTURE_5A_GOLDEN = GoldenFixture(
    fixture_id=FixtureId("fix_05a_empty_batch_boundary"),
    expected_valid=(),
    expected_quarantined=(),
)
FIXTURE_5A_ACTUAL = PipelineOutput(
    fixture_id=FixtureId("fix_05a_empty_batch_boundary"),
    actual_valid=(),
    actual_quarantined=(),
)

FIXTURE_5B_GOLDEN = GoldenFixture(
    fixture_id=FixtureId("fix_05b_zero_defects_with_fp"),
    expected_valid=(
        GoldenValidRow(RowId("r1"), {"id": 1, "val": 10}),
        GoldenValidRow(RowId("r2"), {"id": 2, "val": 20}),
        GoldenValidRow(RowId("r3"), {"id": 3, "val": 30}),
    ),
    expected_quarantined=(),
)
FIXTURE_5B_ACTUAL = PipelineOutput(
    fixture_id=FixtureId("fix_05b_zero_defects_with_fp"),
    actual_valid=(
        ActualValidRow(RowId("r1"), {"id": 1, "val": 10}),
        ActualValidRow(RowId("r2"), {"id": 2, "val": 20}),
    ),
    actual_quarantined=(RowId("r3"),),
)


def test_fixture_1_nominal_zero_defect() -> None:
    report = evaluate_effectiveness(FIXTURE_1_GOLDEN, FIXTURE_1_ACTUAL)
    assert report.passed is True
    assert report.violations == ()
    assert report.counts == ConfusionCounts(
        expected_valid_count=4,
        expected_defect_count=0,
        true_positives=0,
        false_positives=0,
        false_negatives=0,
        true_negatives=4,
        missing_count=0,
        unexpected_count=0,
        duplicate_count=0,
        semantically_preserved_count=4,
        semantically_corrupted_count=0,
    )
    assert report.metrics == EffectivenessMetrics(
        defect_detection_rate=DEC_ONE,
        defect_miss_rate=DEC_ZERO,
        precision=DEC_ONE,
        false_quarantine_rate=DEC_ZERO,
        f1_score=DEC_ONE,
        semantic_preservation_passed=DEC_ONE,
        semantic_preservation_expected=DEC_ONE,
        invariant_coverage=DEC_ONE,
    )


def test_fixture_2_clean_defect_catch() -> None:
    report = evaluate_effectiveness(FIXTURE_2_GOLDEN, FIXTURE_2_ACTUAL)
    assert report.passed is True
    assert report.violations == ()
    assert report.counts == ConfusionCounts(
        expected_valid_count=3,
        expected_defect_count=3,
        true_positives=3,
        false_positives=0,
        false_negatives=0,
        true_negatives=3,
        missing_count=0,
        unexpected_count=0,
        duplicate_count=0,
        semantically_preserved_count=3,
        semantically_corrupted_count=0,
    )
    assert report.metrics == EffectivenessMetrics(
        defect_detection_rate=DEC_ONE,
        defect_miss_rate=DEC_ZERO,
        precision=DEC_ONE,
        false_quarantine_rate=DEC_ZERO,
        f1_score=DEC_ONE,
        semantic_preservation_passed=DEC_ONE,
        semantic_preservation_expected=DEC_ONE,
        invariant_coverage=DEC_ONE,
    )


def test_fixture_3_false_quarantine_and_missed_defect() -> None:
    report = evaluate_effectiveness(FIXTURE_3_GOLDEN, FIXTURE_3_ACTUAL)
    assert report.passed is False
    assert report.counts == ConfusionCounts(
        expected_valid_count=4,
        expected_defect_count=2,
        true_positives=1,
        false_positives=1,
        false_negatives=1,
        true_negatives=3,
        missing_count=0,
        unexpected_count=0,
        duplicate_count=0,
        semantically_preserved_count=3,
        semantically_corrupted_count=0,
    )
    assert report.metrics == EffectivenessMetrics(
        defect_detection_rate=Decimal("0.500000"),
        defect_miss_rate=Decimal("0.500000"),
        precision=Decimal("0.500000"),
        false_quarantine_rate=Decimal("0.250000"),
        f1_score=Decimal("0.500000"),
        semantic_preservation_passed=DEC_ONE,
        semantic_preservation_expected=Decimal("0.750000"),
        invariant_coverage=Decimal("0.500000"),
    )
    assert tuple(v.code for v in report.violations) == (
        ViolationCode.EFF_MISSED_DEFECT,
        ViolationCode.EFF_FALSE_QUARANTINE,
        ViolationCode.EFF_RECALL_BELOW_THRESHOLD,
        ViolationCode.EFF_PRECISION_BELOW_THRESHOLD,
        ViolationCode.EFF_FQR_EXCEEDED,
        ViolationCode.EFF_SEMANTIC_BELOW_THRESHOLD,
        ViolationCode.EFF_COVERAGE_INCOMPLETE,
    )
    assert report.violations[0].row_id == RowId("r6")
    assert report.violations[0].defect_class == DefectClass("CURRENCY_MISMATCH")
    assert report.violations[1].row_id == RowId("r3")


def test_fixture_4_silent_semantic_corruption() -> None:
    report = evaluate_effectiveness(FIXTURE_4_GOLDEN, FIXTURE_4_ACTUAL)
    assert report.passed is False
    assert report.counts == ConfusionCounts(
        expected_valid_count=4,
        expected_defect_count=1,
        true_positives=1,
        false_positives=0,
        false_negatives=0,
        true_negatives=4,
        missing_count=0,
        unexpected_count=0,
        duplicate_count=0,
        semantically_preserved_count=2,
        semantically_corrupted_count=2,
    )
    assert report.metrics == EffectivenessMetrics(
        defect_detection_rate=DEC_ONE,
        defect_miss_rate=DEC_ZERO,
        precision=DEC_ONE,
        false_quarantine_rate=DEC_ZERO,
        f1_score=DEC_ONE,
        semantic_preservation_passed=Decimal("0.500000"),
        semantic_preservation_expected=Decimal("0.500000"),
        invariant_coverage=DEC_ONE,
    )
    assert dict(report.corrupted_fields_by_row) == {
        RowId("r2"): ("currency",),
        RowId("r3"): ("price",),
    }
    assert tuple(v.code for v in report.violations) == (
        ViolationCode.EFF_SEMANTIC_CORRUPTION,
        ViolationCode.EFF_SEMANTIC_CORRUPTION,
        ViolationCode.EFF_SEMANTIC_BELOW_THRESHOLD,
    )
    assert report.violations[0].row_id == RowId("r2")
    assert report.violations[1].row_id == RowId("r3")


def test_fixture_5a_empty_batch_boundary() -> None:
    strict_report = evaluate_effectiveness(FIXTURE_5A_GOLDEN, FIXTURE_5A_ACTUAL)
    assert strict_report.passed is False
    assert tuple(v.code for v in strict_report.violations) == (
        ViolationCode.EFF_EMPTY_GOLDEN_REFERENCE,
    )
    assert strict_report.metrics == EffectivenessMetrics(
        defect_detection_rate=DEC_ONE,
        defect_miss_rate=DEC_ZERO,
        precision=DEC_ONE,
        false_quarantine_rate=DEC_ZERO,
        f1_score=DEC_ONE,
        semantic_preservation_passed=DEC_ONE,
        semantic_preservation_expected=DEC_ONE,
        invariant_coverage=DEC_ONE,
    )

    permissive = EffectivenessThresholds(allow_empty_golden_reference=True)
    allowed_report = evaluate_effectiveness(
        FIXTURE_5A_GOLDEN,
        FIXTURE_5A_ACTUAL,
        thresholds=permissive,
    )
    assert allowed_report.passed is True
    assert allowed_report.violations == ()


def test_fixture_5b_zero_defects_with_false_positive() -> None:
    report = evaluate_effectiveness(FIXTURE_5B_GOLDEN, FIXTURE_5B_ACTUAL)
    assert report.passed is False
    assert report.counts == ConfusionCounts(
        expected_valid_count=3,
        expected_defect_count=0,
        true_positives=0,
        false_positives=1,
        false_negatives=0,
        true_negatives=2,
        missing_count=0,
        unexpected_count=0,
        duplicate_count=0,
        semantically_preserved_count=2,
        semantically_corrupted_count=0,
    )
    assert report.metrics == EffectivenessMetrics(
        defect_detection_rate=DEC_ONE,
        defect_miss_rate=DEC_ZERO,
        precision=DEC_ZERO,
        false_quarantine_rate=Decimal("0.333333"),
        f1_score=DEC_ZERO,
        semantic_preservation_passed=DEC_ONE,
        semantic_preservation_expected=Decimal("0.666667"),
        invariant_coverage=DEC_ONE,
    )
    assert tuple(v.code for v in report.violations) == (
        ViolationCode.EFF_FALSE_QUARANTINE,
        ViolationCode.EFF_PRECISION_BELOW_THRESHOLD,
        ViolationCode.EFF_FQR_EXCEEDED,
        ViolationCode.EFF_SEMANTIC_BELOW_THRESHOLD,
    )
    assert report.violations[0].row_id == RowId("r3")


def test_missing_unexpected_duplicate_and_zero_division_guards() -> None:
    golden = GoldenFixture(
        fixture_id=FixtureId("fix_accounting"),
        expected_valid=(
            GoldenValidRow(RowId("r1"), {"v": 1}),
            GoldenValidRow(RowId("r2"), {"v": 2}),
        ),
        expected_quarantined=(
            GoldenDefectRow(RowId("r3"), DefectClass("BAD_ROW")),
        ),
    )
    actual = PipelineOutput(
        fixture_id=FixtureId("fix_accounting"),
        actual_valid=(
            ActualValidRow(RowId("r1"), {"v": True}),
            ActualValidRow(RowId("r1"), {"v": True}),
            ActualValidRow(RowId("r9"), {"v": 9}),
        ),
        actual_quarantined=(RowId("r2"),),
    )
    report = evaluate_effectiveness(golden, actual)
    assert report.passed is False
    assert report.counts.missing_count == 1
    assert report.counts.unexpected_count == 1
    assert report.counts.duplicate_count == 1
    assert report.metrics.defect_detection_rate == DEC_ZERO
    assert report.metrics.defect_miss_rate == DEC_ONE
    assert dict(report.corrupted_fields_by_row) == {RowId("r1"): ("v",)}
    codes = {v.code for v in report.violations}
    assert {
        ViolationCode.EFF_FALSE_QUARANTINE,
        ViolationCode.EFF_SEMANTIC_CORRUPTION,
        ViolationCode.EFF_ROW_MISSING,
        ViolationCode.EFF_ROW_UNEXPECTED,
        ViolationCode.EFF_ROW_DUPLICATE,
        ViolationCode.EFF_RECALL_BELOW_THRESHOLD,
        ViolationCode.EFF_PRECISION_BELOW_THRESHOLD,
        ViolationCode.EFF_FQR_EXCEEDED,
        ViolationCode.EFF_SEMANTIC_BELOW_THRESHOLD,
        ViolationCode.EFF_COVERAGE_INCOMPLETE,
    }.issubset(codes)

    dropped_defect_only = evaluate_effectiveness(
        GoldenFixture(
            fixture_id=FixtureId("dropped_defect"),
            expected_valid=(GoldenValidRow(RowId("r1"), {"v": 1}),),
            expected_quarantined=(
                GoldenDefectRow(RowId("r2"), DefectClass("BAD")),
            ),
        ),
        PipelineOutput(
            fixture_id=FixtureId("dropped_defect"),
            actual_valid=(),
            actual_quarantined=(),
        ),
    )
    assert dropped_defect_only.metrics.precision == DEC_ZERO
    assert dropped_defect_only.metrics.f1_score == DEC_ZERO
    assert dropped_defect_only.metrics.semantic_preservation_passed == DEC_ZERO


def test_strict_class_coverage_and_defensive_immutability() -> None:
    partial_actual = PipelineOutput(
        fixture_id=FIXTURE_2_GOLDEN.fixture_id,
        actual_valid=(
            *FIXTURE_2_ACTUAL.actual_valid,
            ActualValidRow(
                RowId("r6"),
                {"id": 6, "email": "eve@example.com", "age": -99},
            ),
        ),
        actual_quarantined=(RowId("r4"), RowId("r5")),
    )
    loose_report = evaluate_effectiveness(
        FIXTURE_2_GOLDEN,
        partial_actual,
        thresholds=EffectivenessThresholds(strict_class_coverage=False),
    )
    strict_report = evaluate_effectiveness(
        FIXTURE_2_GOLDEN,
        partial_actual,
        thresholds=EffectivenessThresholds(strict_class_coverage=True),
    )
    assert loose_report.metrics.invariant_coverage == DEC_ONE
    assert strict_report.metrics.invariant_coverage == Decimal("0.500000")
    assert ViolationCode.EFF_COVERAGE_INCOMPLETE in {
        v.code for v in strict_report.violations
    }

    source_dict: dict[str, str | int | float | bool | Decimal | None] = {
        "k": "orig"
    }
    row = GoldenValidRow(RowId("r1"), source_dict)
    source_dict["k"] = "mutated"
    assert row.fields["k"] == "orig"
    field_name = "row_id"
    with pytest.raises(FrozenInstanceError):
        setattr(row, field_name, RowId("r2"))
    with pytest.raises(TypeError):
        hash(row)


def test_suite_regression_empty_and_mixed() -> None:
    empty_suite = evaluate_suite_regression(())
    assert empty_suite.passed is False
    assert empty_suite.regression_pass_rate == DEC_ZERO
    assert tuple(v.code for v in empty_suite.violations) == (
        ViolationCode.EFF_EMPTY_GOLDEN_REFERENCE,
    )

    mixed_suite = evaluate_suite_regression(
        (
            (FIXTURE_1_GOLDEN, FIXTURE_1_ACTUAL),
            (FIXTURE_2_GOLDEN, FIXTURE_2_ACTUAL),
            (FIXTURE_3_GOLDEN, FIXTURE_3_ACTUAL),
        ),
        min_regression_pass_rate=Decimal("0.666667"),
    )
    assert mixed_suite.total_fixtures == 3
    assert mixed_suite.passed_fixtures == 2
    assert mixed_suite.failed_fixtures == 1
    assert mixed_suite.regression_pass_rate == Decimal("0.666667")
    assert mixed_suite.passed is True


def test_json_loader_protocol_and_atomic_report_writer(tmp_path: Path) -> None:
    fixture_file = tmp_path / "fix_02_clean_defect_catch.json"
    fixture_file.write_text(
        json.dumps(
            {
                "expected_valid": [
                    {
                        "row_id": "r1",
                        "fields": {
                            "id": 1,
                            "email": "alice@example.com",
                            "age": 30,
                        },
                    }
                ],
                "expected_quarantined": [
                    {
                        "row_id": "r2",
                        "defect_class": "INVALID_EMAIL",
                        "raw_fields": {"id": 2, "email": "bad"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    loader: GoldenFixtureLoader = JsonGoldenFixtureLoader(tmp_path)
    loaded = loader.load_fixture(FixtureId("fix_02_clean_defect_catch"))
    assert len(loaded.expected_valid) == 1
    assert len(loaded.expected_quarantined) == 1
    assert loaded.expected_quarantined[0].defect_class == DefectClass(
        "INVALID_EMAIL"
    )

    with pytest.raises(ValueError, match="Unsafe fixture_id"):
        loader.load_fixture(FixtureId("../escape"))

    report = evaluate_effectiveness(FIXTURE_4_GOLDEN, FIXTURE_4_ACTUAL)
    out_path = tmp_path / "reports" / "effectiveness.json"
    written = write_effectiveness_report_json(out_path, report)
    assert written == out_path
    parsed = json.loads(written.read_text(encoding="utf-8"))
    assert parsed["passed"] is False
    assert parsed["metrics"]["semantic_preservation_passed"] == "0.500000"
    assert parsed["corrupted_fields_by_row"] == {
        "r2": ["currency"],
        "r3": ["price"],
    }


def test_fixture_id_mismatch_snan_and_cross_bucket_overlap() -> None:
    with pytest.raises(ValueError, match="Fixture ID mismatch"):
        evaluate_effectiveness(FIXTURE_1_GOLDEN, FIXTURE_2_ACTUAL)

    snan_golden = GoldenFixture(
        fixture_id=FixtureId("fix_snan"),
        expected_valid=(GoldenValidRow(RowId("r1"), {"v": Decimal("sNaN")}),),
        expected_quarantined=(),
    )
    snan_actual = PipelineOutput(
        fixture_id=FixtureId("fix_snan"),
        actual_valid=(ActualValidRow(RowId("r1"), {"v": Decimal("NaN")}),),
        actual_quarantined=(),
    )
    assert evaluate_effectiveness(snan_golden, snan_actual).passed is True

    overlap_golden = GoldenFixture(
        fixture_id=FixtureId("fix_overlap"),
        expected_valid=(GoldenValidRow(RowId("r1"), {"v": 1}),),
        expected_quarantined=(),
    )
    overlap_actual = PipelineOutput(
        fixture_id=FixtureId("fix_overlap"),
        actual_valid=(ActualValidRow(RowId("r1"), {"v": 1}),),
        actual_quarantined=(RowId("r1"),),
    )
    overlap_report = evaluate_effectiveness(overlap_golden, overlap_actual)
    assert overlap_report.passed is False
    assert overlap_report.metrics.f1_score == DEC_ZERO
    assert ViolationCode.EFF_ROW_DUPLICATE in {
        v.code for v in overlap_report.violations
    }


def test_json_loader_rejects_mismatched_id_and_nan(tmp_path: Path) -> None:
    loader = JsonGoldenFixtureLoader(tmp_path)
    (tmp_path / "mismatched.json").write_text(
        json.dumps({"fixture_id": "other", "expected_valid": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Embedded fixture_id"):
        loader.load_fixture(FixtureId("mismatched"))

    (tmp_path / "has_nan.json").write_text(
        '{"expected_valid": [{"row_id": "r1", "fields": {"x": NaN}}]}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        loader.load_fixture(FixtureId("has_nan"))
