import re
from dataclasses import dataclass

VALID_QUARANTINE_REASONS: frozenset[str] = frozenset(
    {"column_count_mismatch", "empty_row"}
)


def is_normalized_header(name: str) -> bool:
    stripped = name.strip()
    if not stripped:
        return False
    normalized = re.sub(r"[^a-z0-9]+", "_", stripped.lower()).strip("_")
    return bool(normalized) and name == normalized


@dataclass(frozen=True, slots=True)
class ReliabilityReport:
    ok: bool
    violations: tuple[str, ...]
    quarantined_count: int


def evaluate_batch_reliability(
    headers: list[str],
    valid_rows: list[list[str]],
    quarantined: list[tuple[int, list[str], str]],
    max_quarantine_ratio: float = 0.5,
) -> ReliabilityReport:
    violations: list[str] = []

    if not headers:
        violations.append("empty_headers")
    else:
        if any(not h.strip() for h in headers):
            violations.append("blank_header")
        elif any(not is_normalized_header(h) for h in headers):
            violations.append("unnormalized_header")
        if len(set(headers)) != len(headers):
            violations.append("duplicate_headers")

    if headers:
        expected_width = len(headers)
        if any(len(row) != expected_width for row in valid_rows):
            violations.append("row_width_mismatch")
    elif len({len(row) for row in valid_rows}) > 1:
        violations.append("row_width_mismatch")

    for row_index, _cells, reason in quarantined:
        if row_index < 1 or reason not in VALID_QUARANTINE_REASONS:
            violations.append("invalid_quarantine_record")
            break

    if not 0.0 <= max_quarantine_ratio <= 1.0:
        violations.append("invalid_max_quarantine_ratio")
    else:
        total_rows = max(1, len(valid_rows) + len(quarantined))
        if len(quarantined) / total_rows > max_quarantine_ratio:
            violations.append("quarantine_ratio_exceeded")

    return ReliabilityReport(
        ok=len(violations) == 0,
        violations=tuple(violations),
        quarantined_count=len(quarantined),
    )
