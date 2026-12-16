from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, NewType

CheckId = NewType("CheckId", str)


class CheckOutcome(StrEnum):
    PASS = "PASS"  # noqa: S105
    FAIL = "FAIL"
    ERROR = "ERROR"
    MISSING = "MISSING"


@dataclass(frozen=True, slots=True)
class EvalCheck:
    check_id: CheckId
    outcome: CheckOutcome
    required: bool
    detail: str
    evidence_ref: str


@dataclass(frozen=True, slots=True)
class EvalMatrixInput:
    checks: tuple[EvalCheck, ...]
    pytest_exit_code: int
    pytest_collected: int
    pytest_skipped: int
    min_collected: int = 1
    max_skipped: int = 0
    junit_xml_verified: bool = True
    test_integrity_ok: bool = True


@dataclass(frozen=True, slots=True)
class ReadyVerdict:
    passed_count: int
    required_count: int
    checks: tuple[EvalCheck, ...]
    exit_code: Literal[0] = 0


@dataclass(frozen=True, slots=True)
class BlockedVerdict:
    passed_count: int
    required_count: int
    blocking_ids: tuple[CheckId, ...]
    reasons: tuple[str, ...]
    checks: tuple[EvalCheck, ...]
    exit_code: Literal[1] = 1


GateVerdict = ReadyVerdict | BlockedVerdict


def evaluate_gate(matrix: EvalMatrixInput) -> GateVerdict:
    ordered_checks = tuple(sorted(matrix.checks, key=lambda item: str(item.check_id)))
    reasons: list[str] = []
    blocking_ids: list[CheckId] = []

    if not ordered_checks:
        reasons.append("Eval matrix contains zero check records.")

    seen_ids: set[CheckId] = set()
    for check in ordered_checks:
        if not str(check.check_id).strip():
            reasons.append("EvalCheck.check_id must be non-empty.")
            blocking_ids.append(check.check_id)
            continue
        if check.check_id in seen_ids:
            reasons.append(f"Duplicate check_id detected: {check.check_id}")
            blocking_ids.append(check.check_id)
        seen_ids.add(check.check_id)

        if check.required and check.outcome is not CheckOutcome.PASS:
            blocking_ids.append(check.check_id)
            reasons.append(
                f"Required check '{check.check_id}' reported "
                f"{check.outcome.value}: {check.detail}"
            )

    if matrix.min_collected < 1:
        reasons.append(f"min_collected must be >= 1 (got {matrix.min_collected}).")
    if matrix.max_skipped < 0:
        reasons.append(f"max_skipped must be >= 0 (got {matrix.max_skipped}).")

    if matrix.pytest_exit_code != 0:
        reasons.append(f"pytest exited with non-zero code {matrix.pytest_exit_code}.")
    if matrix.pytest_collected < matrix.min_collected:
        reasons.append(
            f"pytest collected {matrix.pytest_collected} tests "
            f"(minimum required: {matrix.min_collected})."
        )
    if matrix.pytest_skipped > matrix.max_skipped:
        reasons.append(
            f"pytest skipped {matrix.pytest_skipped} tests "
            f"(maximum allowed: {matrix.max_skipped})."
        )
    if not matrix.junit_xml_verified:
        reasons.append(
            "JUnit XML verification failed (missing, stale, or count mismatch)."
        )
    if not matrix.test_integrity_ok:
        reasons.append("Test or golden-fixture integrity check detected mutation.")

    required_checks = tuple(c for c in ordered_checks if c.required)
    passed_required = sum(1 for c in required_checks if c.outcome is CheckOutcome.PASS)

    if reasons:
        unique_blocking = tuple(sorted(set(blocking_ids), key=lambda cid: str(cid)))
        return BlockedVerdict(
            passed_count=passed_required,
            required_count=len(required_checks),
            blocking_ids=unique_blocking,
            reasons=tuple(reasons),
            checks=ordered_checks,
            exit_code=1,
        )

    return ReadyVerdict(
        passed_count=passed_required,
        required_count=len(required_checks),
        checks=ordered_checks,
        exit_code=0,
    )
