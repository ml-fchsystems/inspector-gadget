import json
import os
import tempfile
from pathlib import Path
from typing import NoReturn

from code_inspector.core.effectiveness import (
    DefectClass,
    EffectivenessReport,
    FieldValue,
    FixtureId,
    GoldenDefectRow,
    GoldenFixture,
    GoldenValidRow,
    RowId,
)


def _reject_json_constant(token: str) -> NoReturn:
    raise ValueError(f"Non-standard JSON constant not permitted: {token}")


def _parse_fields(raw: object, context: str) -> dict[str, FieldValue]:
    if not isinstance(raw, dict):
        raise ValueError(f"{context} must be a JSON object")
    parsed: dict[str, FieldValue] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise ValueError(f"{context} keys must be strings")
        if value is not None and not isinstance(value, str | int | float | bool):
            raise ValueError(
                f"{context}.{key} has unsupported field value type"
            )
        parsed[key] = value
    return parsed


class JsonGoldenFixtureLoader:
    """Filesystem JSON implementation of GoldenFixtureLoader."""

    def __init__(self, fixtures_dir: Path) -> None:
        self._fixtures_dir = fixtures_dir.resolve()

    def load_fixture(self, fixture_id: FixtureId) -> GoldenFixture:
        if (
            not fixture_id
            or "/" in fixture_id
            or "\\" in fixture_id
            or ".." in fixture_id
        ):
            raise ValueError(f"Unsafe fixture_id: {fixture_id!r}")

        target = (self._fixtures_dir / f"{fixture_id}.json").resolve()
        if target.parent != self._fixtures_dir:
            raise ValueError(f"Fixture path escapes base dir: {fixture_id!r}")

        raw_data: object = json.loads(
            target.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
        if not isinstance(raw_data, dict):
            raise ValueError("Fixture JSON root must be an object")
        embedded_id = raw_data.get("fixture_id")
        if embedded_id is not None and embedded_id != str(fixture_id):
            raise ValueError(
                f"Embedded fixture_id {embedded_id!r} != requested {fixture_id!r}"
            )

        raw_valid = raw_data.get("expected_valid", [])
        raw_quar = raw_data.get("expected_quarantined", [])
        if not isinstance(raw_valid, list) or not isinstance(raw_quar, list):
            raise ValueError(
                "expected_valid and expected_quarantined must be lists"
            )

        expected_valid: list[GoldenValidRow] = []
        for idx, item in enumerate(raw_valid):
            if not isinstance(item, dict):
                raise ValueError(f"expected_valid[{idx}] must be an object")
            row_id = item.get("row_id")
            if not isinstance(row_id, str):
                raise ValueError(f"expected_valid[{idx}].row_id must be str")
            fields = _parse_fields(
                item.get("fields"), f"expected_valid[{idx}].fields"
            )
            expected_valid.append(
                GoldenValidRow(row_id=RowId(row_id), fields=fields)
            )

        expected_quarantined: list[GoldenDefectRow] = []
        for idx, item in enumerate(raw_quar):
            if not isinstance(item, dict):
                raise ValueError(
                    f"expected_quarantined[{idx}] must be an object"
                )
            row_id = item.get("row_id")
            defect_class = item.get("defect_class")
            if not isinstance(row_id, str) or not isinstance(defect_class, str):
                raise ValueError(
                    f"expected_quarantined[{idx}] requires str row_id and "
                    "defect_class"
                )
            raw_fields = _parse_fields(
                item.get("raw_fields", {}),
                f"expected_quarantined[{idx}].raw_fields",
            )
            expected_quarantined.append(
                GoldenDefectRow(
                    row_id=RowId(row_id),
                    defect_class=DefectClass(defect_class),
                    raw_fields=raw_fields,
                )
            )

        return GoldenFixture(
            fixture_id=fixture_id,
            expected_valid=tuple(expected_valid),
            expected_quarantined=tuple(expected_quarantined),
        )


def write_effectiveness_report_json(
    target_path: Path,
    report: EffectivenessReport,
) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    counts = report.counts
    metrics = report.metrics
    payload: dict[str, object] = {
        "corrupted_fields_by_row": {
            str(row_id): list(fields)
            for row_id, fields in report.corrupted_fields_by_row.items()
        },
        "counts": {
            "duplicate_count": counts.duplicate_count,
            "expected_defect_count": counts.expected_defect_count,
            "expected_valid_count": counts.expected_valid_count,
            "false_negatives": counts.false_negatives,
            "false_positives": counts.false_positives,
            "missing_count": counts.missing_count,
            "semantically_corrupted_count": counts.semantically_corrupted_count,
            "semantically_preserved_count": counts.semantically_preserved_count,
            "true_negatives": counts.true_negatives,
            "true_positives": counts.true_positives,
            "unexpected_count": counts.unexpected_count,
        },
        "fixture_id": str(report.fixture_id),
        "metrics": {
            "defect_detection_rate": str(metrics.defect_detection_rate),
            "defect_miss_rate": str(metrics.defect_miss_rate),
            "f1_score": str(metrics.f1_score),
            "false_quarantine_rate": str(metrics.false_quarantine_rate),
            "invariant_coverage": str(metrics.invariant_coverage),
            "precision": str(metrics.precision),
            "semantic_preservation_expected": str(
                metrics.semantic_preservation_expected
            ),
            "semantic_preservation_passed": str(
                metrics.semantic_preservation_passed
            ),
        },
        "passed": report.passed,
        "violations": [
            {
                "code": violation.code.value,
                "defect_class": (
                    str(violation.defect_class)
                    if violation.defect_class is not None
                    else None
                ),
                "message": violation.message,
                "row_id": (
                    str(violation.row_id)
                    if violation.row_id is not None
                    else None
                ),
                "severity": violation.severity.value,
            }
            for violation in report.violations
        ],
    }
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    )
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(f"{serialized}\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target_path
