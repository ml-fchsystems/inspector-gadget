import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum, auto
from typing import Any, Protocol, runtime_checkable

SCHEMA_VERSION = "1.0.0"
_MAX_SAFE_JCS_INT = 9_007_199_254_740_991
_JCS_ESCAPES: dict[str, str] = {
    '"': '\\"',
    "\\": "\\\\",
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
}


class Verdict(StrEnum):
    @staticmethod
    def _generate_next_value_(
        name: str,
        start: int,
        count: int,
        last_values: list[str],
    ) -> str:
        return name

    PASS = auto()
    WARN = auto()
    FAIL = auto()


class ViolationSeverity(StrEnum):
    WARN = "WARN"
    FAIL = "FAIL"


class ViolationDomain(StrEnum):
    RELIABILITY = "RELIABILITY"
    EFFICIENCY = "EFFICIENCY"
    EFFECTIVENESS = "EFFECTIVENESS"
    CROSS_MODULE = "CROSS_MODULE"


class ViolationCode(StrEnum):
    UPSTREAM_RELIABILITY_FAIL = "XMI-REL-001"
    UPSTREAM_EFFICIENCY_FAIL = "XMI-EFF-001"
    UPSTREAM_EFFECTIVENESS_FAIL = "XMI-EFX-001"
    UPSTREAM_RELIABILITY_VIOLATIONS = "XMI-REL-002"
    UPSTREAM_EFFICIENCY_VIOLATIONS = "XMI-EFF-002"
    UPSTREAM_EFFECTIVENESS_VIOLATIONS = "XMI-EFX-002"
    QUARANTINE_RATE_WARN = "XMI-QRN-101"
    QUARANTINE_RATE_FAIL = "XMI-QRN-102"
    QUARANTINE_WITHOUT_CONTEXT = "XMI-QRN-103"
    EFFICIENCY_EFFECTIVENESS_GAMING = "XMI-PAR-201"
    QUARANTINE_MASKED_EFFICIENCY = "XMI-PAR-202"
    BUDGET_SURPLUS_QUALITY_COLLAPSE = "XMI-PAR-203"
    PRECISION_RECALL_SKEW_CONFLICT = "XMI-PAR-204"
    INVALID_METRIC_DOMAIN = "XMI-INV-901"


@runtime_checkable
class ReliabilityReportProtocol(Protocol):
    @property
    def ok(self) -> bool: ...
    @property
    def violations(self) -> Sequence[str]: ...
    @property
    def quarantined_count(self) -> int: ...


@runtime_checkable
class EfficiencyReportProtocol(Protocol):
    @property
    def ok(self) -> bool: ...
    @property
    def violations(self) -> Sequence[str]: ...
    @property
    def budget_utilization_ratio(self) -> float: ...
    @property
    def throughput_ratio(self) -> float: ...


@runtime_checkable
class EffectivenessReportProtocol(Protocol):
    @property
    def ok(self) -> bool: ...
    @property
    def violations(self) -> Sequence[str]: ...
    @property
    def precision(self) -> float: ...
    @property
    def recall(self) -> float: ...
    @property
    def golden_match_score(self) -> float: ...


@dataclass(frozen=True, slots=True)
class InspectorThresholds:
    max_quarantine_rate_warn: float = 0.02
    max_quarantine_rate_fail: float = 0.10
    max_quarantine_count_warn_no_total: int = 10
    max_quarantine_count_fail_no_total: int = 100

    max_budget_utilization_warn: float = 0.85
    max_budget_utilization_fail: float = 1.00
    min_throughput_ratio_warn: float = 0.90
    min_throughput_ratio_fail: float = 0.70

    min_precision_warn: float = 0.90
    min_precision_fail: float = 0.80
    min_recall_warn: float = 0.90
    min_recall_fail: float = 0.80
    min_golden_match_warn: float = 0.90
    min_golden_match_fail: float = 0.80

    gaming_efficiency_budget_ceiling: float = 0.75
    gaming_efficiency_throughput_floor: float = 1.00
    gaming_effectiveness_recall_floor: float = 0.85
    gaming_effectiveness_golden_floor: float = 0.85

    masked_eff_quarantine_rate_floor: float = 0.03
    masked_eff_budget_ceiling: float = 0.80
    masked_eff_throughput_floor: float = 0.95

    surplus_budget_ceiling: float = 0.50
    surplus_quality_floor: float = 0.88
    surplus_quality_fail_floor: float = 0.80

    max_precision_recall_gap_warn: float = 0.15
    max_precision_recall_gap_fail: float = 0.25

    weight_reliability: float = 0.35
    weight_efficiency: float = 0.25
    weight_effectiveness: float = 0.40

    def __post_init__(self) -> None:
        unit_fields = (
            ("max_quarantine_rate_warn", self.max_quarantine_rate_warn),
            ("max_quarantine_rate_fail", self.max_quarantine_rate_fail),
            ("min_precision_warn", self.min_precision_warn),
            ("min_precision_fail", self.min_precision_fail),
            ("min_recall_warn", self.min_recall_warn),
            ("min_recall_fail", self.min_recall_fail),
            ("min_golden_match_warn", self.min_golden_match_warn),
            ("min_golden_match_fail", self.min_golden_match_fail),
            (
                "gaming_effectiveness_recall_floor",
                self.gaming_effectiveness_recall_floor,
            ),
            (
                "gaming_effectiveness_golden_floor",
                self.gaming_effectiveness_golden_floor,
            ),
            (
                "masked_eff_quarantine_rate_floor",
                self.masked_eff_quarantine_rate_floor,
            ),
            ("surplus_quality_floor", self.surplus_quality_floor),
            ("surplus_quality_fail_floor", self.surplus_quality_fail_floor),
            (
                "max_precision_recall_gap_warn",
                self.max_precision_recall_gap_warn,
            ),
            (
                "max_precision_recall_gap_fail",
                self.max_precision_recall_gap_fail,
            ),
            ("weight_reliability", self.weight_reliability),
            ("weight_efficiency", self.weight_efficiency),
            ("weight_effectiveness", self.weight_effectiveness),
        )
        for name, value in unit_fields:
            if not math.isfinite(value) or not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be finite and in [0.0, 1.0]")

        non_neg_floats = (
            ("max_budget_utilization_warn", self.max_budget_utilization_warn),
            ("max_budget_utilization_fail", self.max_budget_utilization_fail),
            ("min_throughput_ratio_warn", self.min_throughput_ratio_warn),
            ("min_throughput_ratio_fail", self.min_throughput_ratio_fail),
            (
                "gaming_efficiency_budget_ceiling",
                self.gaming_efficiency_budget_ceiling,
            ),
            (
                "gaming_efficiency_throughput_floor",
                self.gaming_efficiency_throughput_floor,
            ),
            ("masked_eff_budget_ceiling", self.masked_eff_budget_ceiling),
            ("masked_eff_throughput_floor", self.masked_eff_throughput_floor),
            ("surplus_budget_ceiling", self.surplus_budget_ceiling),
        )
        for name, value in non_neg_floats:
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and >= 0.0")

        if (
            self.max_quarantine_count_warn_no_total < 0
            or self.max_quarantine_count_fail_no_total < 0
        ):
            raise ValueError("quarantine count thresholds must be >= 0")

        order_checks = (
            (
                self.max_quarantine_rate_warn <= self.max_quarantine_rate_fail,
                "max_quarantine_rate_warn must be <= max_quarantine_rate_fail",
            ),
            (
                self.max_quarantine_count_warn_no_total
                <= self.max_quarantine_count_fail_no_total,
                "max_quarantine_count_warn_no_total must be <= fail threshold",
            ),
            (
                self.max_budget_utilization_warn
                <= self.max_budget_utilization_fail,
                "max_budget_utilization_warn must be <= fail threshold",
            ),
            (
                self.min_throughput_ratio_fail
                <= self.min_throughput_ratio_warn,
                "min_throughput_ratio_fail must be <= warn threshold",
            ),
            (
                self.min_precision_fail <= self.min_precision_warn,
                "min_precision_fail must be <= min_precision_warn",
            ),
            (
                self.min_recall_fail <= self.min_recall_warn,
                "min_recall_fail must be <= min_recall_warn",
            ),
            (
                self.min_golden_match_fail <= self.min_golden_match_warn,
                "min_golden_match_fail must be <= min_golden_match_warn",
            ),
            (
                self.surplus_quality_fail_floor <= self.surplus_quality_floor,
                "surplus_quality_fail_floor must be <= surplus_quality_floor",
            ),
            (
                self.max_precision_recall_gap_warn
                <= self.max_precision_recall_gap_fail,
                "max_precision_recall_gap_warn must be <= fail threshold",
            ),
        )
        for ok, msg in order_checks:
            if not ok:
                raise ValueError(msg)

        weight_sum = (
            self.weight_reliability
            + self.weight_efficiency
            + self.weight_effectiveness
        )
        if not math.isclose(weight_sum, 1.0, abs_tol=1e-9):
            raise ValueError("Inspector weights must sum to 1.0")


DEFAULT_THRESHOLDS = InspectorThresholds()


@dataclass(frozen=True, slots=True)
class InspectionContext:
    run_id: str
    total_records: int | None = None
    policy_version: str = "1.0.0"

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ValueError("run_id must be non-empty")
        if not self.policy_version.strip():
            raise ValueError("policy_version must be non-empty")


@dataclass(frozen=True, slots=True)
class NormalizedInputs:
    reliability_ok: bool
    reliability_violations: tuple[str, ...]
    quarantined_count: int
    efficiency_ok: bool
    efficiency_violations: tuple[str, ...]
    budget_utilization_ratio: float
    throughput_ratio: float
    effectiveness_ok: bool
    effectiveness_violations: tuple[str, ...]
    precision: float
    recall: float
    golden_match_score: float
    total_records: int | None
    quarantine_rate: float | None


@dataclass(frozen=True, slots=True)
class InspectorViolation:
    code: ViolationCode
    severity: ViolationSeverity
    domain: ViolationDomain
    message: str
    evidence: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class ConflictFinding:
    code: ViolationCode
    severity: ViolationSeverity
    title: str
    involved_domains: tuple[ViolationDomain, ...]
    rationale: str
    metrics_snapshot: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class CrossModuleVerdict:
    verdict: Verdict
    passed: bool
    hard_fail_triggered: bool
    diagnostic_score: float
    input_digest: str
    verdict_digest: str
    violations: tuple[InspectorViolation, ...]
    conflicts: tuple[ConflictFinding, ...]
    normalized_inputs: NormalizedInputs
    policy_version: str
    run_id: str


@dataclass(frozen=True, slots=True)
class AuditVerificationResult:
    valid: bool
    event_count: int
    head_hash: str
    first_corrupt_seq: int | None = None
    error_reason: str | None = None


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _sanitize_float(value: float) -> float | str:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return value


def _sanitize_int(value: int) -> int | str:
    if not (-_MAX_SAFE_JCS_INT <= value <= _MAX_SAFE_JCS_INT):
        return str(value)
    return value


def _encode_jcs_string(value: str) -> str:
    out: list[str] = ['"']
    for ch in value:
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF:
            raise ValueError("Lone UTF-16 surrogate not permitted in JCS")
        escaped = _JCS_ESCAPES.get(ch)
        if escaped is not None:
            out.append(escaped)
        elif code < 0x20:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _format_ecma_number(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("Non-finite float not permitted in RFC 8785 JCS")
    if value == 0.0:
        return "0"

    sign = "-" if value < 0.0 else ""
    text = repr(abs(value))
    if "e" in text or "E" in text:
        mantissa, exp_part = text.lower().split("e", 1)
        exp = int(exp_part)
    else:
        mantissa = text
        exp = 0

    if "." in mantissa:
        int_part, frac_part = mantissa.split(".", 1)
        digits_raw = int_part + frac_part
        exp -= len(frac_part)
    else:
        digits_raw = mantissa

    digits = digits_raw.lstrip("0")
    stripped = digits.rstrip("0")
    exp += len(digits) - len(stripped)
    digits = stripped

    k = len(digits)
    n = exp + k

    if k <= n <= 21:
        body = digits + ("0" * (n - k))
    elif 0 < n <= 21:
        body = f"{digits[:n]}.{digits[n:]}"
    elif -6 < n <= 0:
        body = f"0.{'0' * (-n)}{digits}"
    else:
        exp_val = n - 1
        exp_sign = "+" if exp_val >= 0 else "-"
        exp_str = f"e{exp_sign}{abs(exp_val)}"
        body = (
            f"{digits}{exp_str}"
            if k == 1
            else f"{digits[0]}.{digits[1:]}{exp_str}"
        )

    return f"{sign}{body}"


def _encode_jcs_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        if not (-_MAX_SAFE_JCS_INT <= value <= _MAX_SAFE_JCS_INT):
            raise ValueError(
                f"Integer {value} exceeds RFC 8785 IEEE 754 safe range"
            )
        return str(value)
    if isinstance(value, float):
        return _format_ecma_number(value)
    if isinstance(value, str):
        return _encode_jcs_string(value)
    if isinstance(value, bytes | bytearray | memoryview | set | frozenset):
        raise ValueError(
            f"Unsupported type for RFC 8785 JCS: {type(value).__name__}"
        )
    if isinstance(value, list | tuple):
        return "[" + ",".join(_encode_jcs_value(item) for item in value) + "]"
    if isinstance(value, Mapping):
        entries: list[tuple[bytes, str, Any]] = []
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(
                    f"JCS object keys must be str, got {type(key).__name__}"
                )
            try:
                sort_key = key.encode("utf-16-be")
            except UnicodeEncodeError as exc:
                raise ValueError(
                    "Lone UTF-16 surrogate in JCS object key"
                ) from exc
            entries.append((sort_key, key, item))
        entries.sort(key=lambda pair: pair[0])
        parts = [
            f"{_encode_jcs_string(key)}:{_encode_jcs_value(item)}"
            for _, key, item in entries
        ]
        return "{" + ",".join(parts) + "}"
    raise ValueError(
        f"Unsupported type for RFC 8785 JCS: {type(value).__name__}"
    )


def canonicalize_jcs(value: Any) -> bytes:
    return _encode_jcs_value(value).encode("utf-8")


def sha256_jcs_digest(payload: Mapping[str, Any]) -> str:
    digest = hashlib.sha256(canonicalize_jcs(payload)).hexdigest()
    return f"jcs-sha256-v1:{digest}"


def _serialize_normalized_inputs(inputs: NormalizedInputs) -> dict[str, Any]:
    return {
        "reliability_ok": inputs.reliability_ok,
        "reliability_violations": list(inputs.reliability_violations),
        "quarantined_count": _sanitize_int(inputs.quarantined_count),
        "efficiency_ok": inputs.efficiency_ok,
        "efficiency_violations": list(inputs.efficiency_violations),
        "budget_utilization_ratio": _sanitize_float(
            inputs.budget_utilization_ratio
        ),
        "throughput_ratio": _sanitize_float(inputs.throughput_ratio),
        "effectiveness_ok": inputs.effectiveness_ok,
        "effectiveness_violations": list(inputs.effectiveness_violations),
        "precision": _sanitize_float(inputs.precision),
        "recall": _sanitize_float(inputs.recall),
        "golden_match_score": _sanitize_float(inputs.golden_match_score),
        "total_records": (
            _sanitize_int(inputs.total_records)
            if inputs.total_records is not None
            else None
        ),
        "quarantine_rate": (
            _sanitize_float(inputs.quarantine_rate)
            if inputs.quarantine_rate is not None
            else None
        ),
    }


def _serialize_violations(
    violations: tuple[InspectorViolation, ...],
) -> list[dict[str, Any]]:
    return [
        {
            "code": v.code.value,
            "severity": v.severity.value,
            "domain": v.domain.value,
            "message": v.message,
            "evidence": dict(v.evidence),
        }
        for v in violations
    ]


def _serialize_conflicts(
    conflicts: tuple[ConflictFinding, ...],
) -> list[dict[str, Any]]:
    return [
        {
            "code": c.code.value,
            "severity": c.severity.value,
            "title": c.title,
            "involved_domains": [d.value for d in c.involved_domains],
            "rationale": c.rationale,
            "metrics_snapshot": dict(c.metrics_snapshot),
        }
        for c in conflicts
    ]


def serialize_verdict_payload(verdict: CrossModuleVerdict) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": verdict.run_id,
        "policy_version": verdict.policy_version,
        "verdict": verdict.verdict.value,
        "passed": verdict.passed,
        "hard_fail_triggered": verdict.hard_fail_triggered,
        "diagnostic_score": verdict.diagnostic_score,
        "input_digest": verdict.input_digest,
        "verdict_digest": verdict.verdict_digest,
        "normalized_inputs": _serialize_normalized_inputs(
            verdict.normalized_inputs
        ),
        "violations": _serialize_violations(verdict.violations),
        "conflicts": _serialize_conflicts(verdict.conflicts),
    }


def normalize_inputs(
    reliability: ReliabilityReportProtocol,
    efficiency: EfficiencyReportProtocol,
    effectiveness: EffectivenessReportProtocol,
    context: InspectionContext,
) -> NormalizedInputs:
    quarantined_count = reliability.quarantined_count
    total_records = context.total_records

    quarantine_rate: float | None
    if total_records is None:
        quarantine_rate = None
    elif total_records == 0 and quarantined_count == 0:
        quarantine_rate = 0.0
    elif total_records > 0 and 0 <= quarantined_count <= total_records:
        quarantine_rate = quarantined_count / total_records
    else:
        quarantine_rate = None

    return NormalizedInputs(
        reliability_ok=bool(reliability.ok),
        reliability_violations=tuple(str(v) for v in reliability.violations),
        quarantined_count=quarantined_count,
        efficiency_ok=bool(efficiency.ok),
        efficiency_violations=tuple(str(v) for v in efficiency.violations),
        budget_utilization_ratio=float(efficiency.budget_utilization_ratio),
        throughput_ratio=float(efficiency.throughput_ratio),
        effectiveness_ok=bool(effectiveness.ok),
        effectiveness_violations=tuple(
            str(v) for v in effectiveness.violations
        ),
        precision=float(effectiveness.precision),
        recall=float(effectiveness.recall),
        golden_match_score=float(effectiveness.golden_match_score),
        total_records=total_records,
        quarantine_rate=quarantine_rate,
    )


def validate_domain_invariants(
    inputs: NormalizedInputs,
) -> tuple[InspectorViolation, ...]:
    issues: list[InspectorViolation] = []

    if (
        inputs.quarantined_count < 0
        or inputs.quarantined_count > _MAX_SAFE_JCS_INT
    ):
        issues.append(
            InspectorViolation(
                code=ViolationCode.INVALID_METRIC_DOMAIN,
                severity=ViolationSeverity.FAIL,
                domain=ViolationDomain.CROSS_MODULE,
                message=(
                    "quarantined_count must be in "
                    f"[0, {_MAX_SAFE_JCS_INT}]."
                ),
                evidence=(("quarantined_count", str(inputs.quarantined_count)),),
            )
        )

    if inputs.total_records is not None:
        if (
            inputs.total_records < 0
            or inputs.total_records > _MAX_SAFE_JCS_INT
        ):
            issues.append(
                InspectorViolation(
                    code=ViolationCode.INVALID_METRIC_DOMAIN,
                    severity=ViolationSeverity.FAIL,
                    domain=ViolationDomain.CROSS_MODULE,
                    message=(
                        "total_records must be in "
                        f"[0, {_MAX_SAFE_JCS_INT}]."
                    ),
                    evidence=(("total_records", str(inputs.total_records)),),
                )
            )
        elif inputs.quarantined_count > inputs.total_records:
            issues.append(
                InspectorViolation(
                    code=ViolationCode.INVALID_METRIC_DOMAIN,
                    severity=ViolationSeverity.FAIL,
                    domain=ViolationDomain.CROSS_MODULE,
                    message="quarantined_count cannot exceed total_records.",
                    evidence=(
                        ("quarantined_count", str(inputs.quarantined_count)),
                        ("total_records", str(inputs.total_records)),
                    ),
                )
            )

    for name, value in (
        ("budget_utilization_ratio", inputs.budget_utilization_ratio),
        ("throughput_ratio", inputs.throughput_ratio),
    ):
        if not math.isfinite(value) or value < 0.0:
            issues.append(
                InspectorViolation(
                    code=ViolationCode.INVALID_METRIC_DOMAIN,
                    severity=ViolationSeverity.FAIL,
                    domain=ViolationDomain.CROSS_MODULE,
                    message=f"{name} must be finite and non-negative.",
                    evidence=((name, str(_sanitize_float(value))),),
                )
            )

    for name, value in (
        ("precision", inputs.precision),
        ("recall", inputs.recall),
        ("golden_match_score", inputs.golden_match_score),
    ):
        if not math.isfinite(value) or not (0.0 <= value <= 1.0):
            issues.append(
                InspectorViolation(
                    code=ViolationCode.INVALID_METRIC_DOMAIN,
                    severity=ViolationSeverity.FAIL,
                    domain=ViolationDomain.CROSS_MODULE,
                    message=f"{name} must be finite and in [0.0, 1.0].",
                    evidence=((name, str(_sanitize_float(value))),),
                )
            )

    return tuple(issues)


def detect_cross_module_conflicts(
    inputs: NormalizedInputs,
    thresholds: InspectorThresholds,
) -> tuple[ConflictFinding, ...]:
    conflicts: list[ConflictFinding] = []

    if (
        inputs.budget_utilization_ratio
        <= thresholds.gaming_efficiency_budget_ceiling
        and inputs.throughput_ratio
        >= thresholds.gaming_efficiency_throughput_floor
        and (
            inputs.recall < thresholds.gaming_effectiveness_recall_floor
            or inputs.golden_match_score
            < thresholds.gaming_effectiveness_golden_floor
        )
    ):
        conflicts.append(
            ConflictFinding(
                code=ViolationCode.EFFICIENCY_EFFECTIVENESS_GAMING,
                severity=ViolationSeverity.FAIL,
                title="Efficiency-Effectiveness Gaming",
                involved_domains=(
                    ViolationDomain.EFFICIENCY,
                    ViolationDomain.EFFECTIVENESS,
                ),
                rationale=(
                    "Low budget utilization and high throughput coincided with "
                    "degraded recall or golden-match quality."
                ),
                metrics_snapshot=(
                    (
                        "budget_utilization_ratio",
                        inputs.budget_utilization_ratio,
                    ),
                    ("throughput_ratio", inputs.throughput_ratio),
                    ("recall", inputs.recall),
                    ("golden_match_score", inputs.golden_match_score),
                ),
            )
        )

    if (
        inputs.quarantine_rate is not None
        and inputs.quarantine_rate >= thresholds.masked_eff_quarantine_rate_floor
        and inputs.budget_utilization_ratio
        <= thresholds.masked_eff_budget_ceiling
        and inputs.throughput_ratio >= thresholds.masked_eff_throughput_floor
    ):
        conflicts.append(
            ConflictFinding(
                code=ViolationCode.QUARANTINE_MASKED_EFFICIENCY,
                severity=ViolationSeverity.FAIL,
                title="Quarantine-Masked Efficiency",
                involved_domains=(
                    ViolationDomain.RELIABILITY,
                    ViolationDomain.EFFICIENCY,
                ),
                rationale=(
                    "Elevated quarantine rate masked efficiency budget and "
                    "throughput gains."
                ),
                metrics_snapshot=(
                    ("quarantine_rate", inputs.quarantine_rate),
                    (
                        "budget_utilization_ratio",
                        inputs.budget_utilization_ratio,
                    ),
                    ("throughput_ratio", inputs.throughput_ratio),
                ),
            )
        )

    min_quality = min(inputs.recall, inputs.golden_match_score)
    if (
        inputs.budget_utilization_ratio <= thresholds.surplus_budget_ceiling
        and min_quality < thresholds.surplus_quality_floor
    ):
        severity = (
            ViolationSeverity.FAIL
            if min_quality < thresholds.surplus_quality_fail_floor
            else ViolationSeverity.WARN
        )
        conflicts.append(
            ConflictFinding(
                code=ViolationCode.BUDGET_SURPLUS_QUALITY_COLLAPSE,
                severity=severity,
                title="Budget Surplus Quality Collapse",
                involved_domains=(
                    ViolationDomain.EFFICIENCY,
                    ViolationDomain.EFFECTIVENESS,
                ),
                rationale=(
                    "Significant unused budget coincided with dropped recall "
                    "or golden-match quality."
                ),
                metrics_snapshot=(
                    (
                        "budget_utilization_ratio",
                        inputs.budget_utilization_ratio,
                    ),
                    ("recall", inputs.recall),
                    ("golden_match_score", inputs.golden_match_score),
                ),
            )
        )

    pr_gap = round(abs(inputs.precision - inputs.recall), 12)
    if pr_gap >= thresholds.max_precision_recall_gap_warn:
        severity = (
            ViolationSeverity.FAIL
            if pr_gap >= thresholds.max_precision_recall_gap_fail
            else ViolationSeverity.WARN
        )
        conflicts.append(
            ConflictFinding(
                code=ViolationCode.PRECISION_RECALL_SKEW_CONFLICT,
                severity=severity,
                title="Precision-Recall Skew Conflict",
                involved_domains=(ViolationDomain.EFFECTIVENESS,),
                rationale=(
                    "Excessive divergence between precision and recall "
                    "indicates threshold skew."
                ),
                metrics_snapshot=(
                    ("precision", inputs.precision),
                    ("recall", inputs.recall),
                    ("precision_recall_gap", pr_gap),
                ),
            )
        )

    return tuple(conflicts)


def compute_diagnostic_score(
    inputs: NormalizedInputs,
    thresholds: InspectorThresholds,
) -> float:
    if (
        inputs.total_records is not None
        and inputs.total_records > 0
        and inputs.quarantine_rate is not None
    ):
        q_penalty = inputs.quarantine_rate
    else:
        q_penalty = min(1.0, inputs.quarantined_count / 100.0)

    rel_score = _clamp01(
        (1.0 - q_penalty) * (1.0 if inputs.reliability_ok else 0.5)
        - 0.05 * min(4, len(inputs.reliability_violations))
    )
    eff_score = _clamp01(
        (
            0.5 * min(1.0, inputs.throughput_ratio)
            + 0.5
            * max(
                0.0,
                1.0 - max(0.0, inputs.budget_utilization_ratio - 0.85),
            )
        )
        * (1.0 if inputs.efficiency_ok else 0.5)
    )
    efx_score = _clamp01(
        ((inputs.precision + inputs.recall + inputs.golden_match_score) / 3.0)
        * (1.0 if inputs.effectiveness_ok else 0.5)
    )

    return round(
        thresholds.weight_reliability * rel_score
        + thresholds.weight_efficiency * eff_score
        + thresholds.weight_effectiveness * efx_score,
        6,
    )


def _build_verdict(
    *,
    verdict: Verdict,
    passed: bool,
    hard_fail_triggered: bool,
    diagnostic_score: float,
    violations: tuple[InspectorViolation, ...],
    conflicts: tuple[ConflictFinding, ...],
    normalized_inputs: NormalizedInputs,
    context: InspectionContext,
) -> CrossModuleVerdict:
    normalized_payload = _serialize_normalized_inputs(normalized_inputs)
    input_digest = sha256_jcs_digest(normalized_payload)
    verdict_body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": context.run_id,
        "policy_version": context.policy_version,
        "verdict": verdict.value,
        "passed": passed,
        "hard_fail_triggered": hard_fail_triggered,
        "diagnostic_score": diagnostic_score,
        "input_digest": input_digest,
        "normalized_inputs": normalized_payload,
        "violations": _serialize_violations(violations),
        "conflicts": _serialize_conflicts(conflicts),
    }
    verdict_digest = sha256_jcs_digest(verdict_body)
    return CrossModuleVerdict(
        verdict=verdict,
        passed=passed,
        hard_fail_triggered=hard_fail_triggered,
        diagnostic_score=diagnostic_score,
        input_digest=input_digest,
        verdict_digest=verdict_digest,
        violations=violations,
        conflicts=conflicts,
        normalized_inputs=normalized_inputs,
        policy_version=context.policy_version,
        run_id=context.run_id,
    )


def inspect_cross_module(
    reliability: ReliabilityReportProtocol,
    efficiency: EfficiencyReportProtocol,
    effectiveness: EffectivenessReportProtocol,
    context: InspectionContext,
    thresholds: InspectorThresholds = DEFAULT_THRESHOLDS,
) -> CrossModuleVerdict:
    normalized = normalize_inputs(
        reliability=reliability,
        efficiency=efficiency,
        effectiveness=effectiveness,
        context=context,
    )

    domain_issues = validate_domain_invariants(normalized)
    if domain_issues:
        return _build_verdict(
            verdict=Verdict.FAIL,
            passed=False,
            hard_fail_triggered=True,
            diagnostic_score=0.0,
            violations=domain_issues,
            conflicts=(),
            normalized_inputs=normalized,
            context=context,
        )

    violations: list[InspectorViolation] = []

    if not normalized.reliability_ok:
        violations.append(
            InspectorViolation(
                code=ViolationCode.UPSTREAM_RELIABILITY_FAIL,
                severity=ViolationSeverity.FAIL,
                domain=ViolationDomain.RELIABILITY,
                message="Upstream reliability module reported ok=False.",
                evidence=(
                    ("violation_count", str(len(normalized.reliability_violations))),
                ),
            )
        )
    elif normalized.reliability_violations:
        violations.append(
            InspectorViolation(
                code=ViolationCode.UPSTREAM_RELIABILITY_VIOLATIONS,
                severity=ViolationSeverity.WARN,
                domain=ViolationDomain.RELIABILITY,
                message="Upstream reliability reported non-blocking violations.",
                evidence=(
                    ("violation_count", str(len(normalized.reliability_violations))),
                ),
            )
        )

    if normalized.total_records is not None:
        if normalized.quarantine_rate is not None:
            if normalized.quarantine_rate > thresholds.max_quarantine_rate_fail:
                violations.append(
                    InspectorViolation(
                        code=ViolationCode.QUARANTINE_RATE_FAIL,
                        severity=ViolationSeverity.FAIL,
                        domain=ViolationDomain.RELIABILITY,
                        message="Quarantine rate exceeded fail threshold.",
                        evidence=(
                            ("quarantine_rate", f"{normalized.quarantine_rate:.6f}"),
                            ("limit", f"{thresholds.max_quarantine_rate_fail:.6f}"),
                        ),
                    )
                )
            elif normalized.quarantine_rate > thresholds.max_quarantine_rate_warn:
                violations.append(
                    InspectorViolation(
                        code=ViolationCode.QUARANTINE_RATE_WARN,
                        severity=ViolationSeverity.WARN,
                        domain=ViolationDomain.RELIABILITY,
                        message="Quarantine rate exceeded warn threshold.",
                        evidence=(
                            ("quarantine_rate", f"{normalized.quarantine_rate:.6f}"),
                            ("limit", f"{thresholds.max_quarantine_rate_warn:.6f}"),
                        ),
                    )
                )
    else:
        if (
            normalized.quarantined_count
            > thresholds.max_quarantine_count_fail_no_total
        ):
            violations.append(
                InspectorViolation(
                    code=ViolationCode.QUARANTINE_RATE_FAIL,
                    severity=ViolationSeverity.FAIL,
                    domain=ViolationDomain.RELIABILITY,
                    message=(
                        "Quarantined count exceeded fail threshold without "
                        "total_records."
                    ),
                    evidence=(
                        ("quarantined_count", str(normalized.quarantined_count)),
                        (
                            "limit",
                            str(thresholds.max_quarantine_count_fail_no_total),
                        ),
                    ),
                )
            )
        elif (
            normalized.quarantined_count
            > thresholds.max_quarantine_count_warn_no_total
        ):
            violations.append(
                InspectorViolation(
                    code=ViolationCode.QUARANTINE_RATE_WARN,
                    severity=ViolationSeverity.WARN,
                    domain=ViolationDomain.RELIABILITY,
                    message=(
                        "Quarantined count exceeded warn threshold without "
                        "total_records."
                    ),
                    evidence=(
                        ("quarantined_count", str(normalized.quarantined_count)),
                        (
                            "limit",
                            str(thresholds.max_quarantine_count_warn_no_total),
                        ),
                    ),
                )
            )
        if normalized.quarantined_count > 0:
            violations.append(
                InspectorViolation(
                    code=ViolationCode.QUARANTINE_WITHOUT_CONTEXT,
                    severity=ViolationSeverity.WARN,
                    domain=ViolationDomain.CROSS_MODULE,
                    message=(
                        "quarantined_count > 0 without total_records denominator."
                    ),
                    evidence=(
                        ("quarantined_count", str(normalized.quarantined_count)),
                    ),
                )
            )

    eff_fail = (
        not normalized.efficiency_ok
        or normalized.budget_utilization_ratio
        > thresholds.max_budget_utilization_fail
        or normalized.throughput_ratio < thresholds.min_throughput_ratio_fail
    )
    eff_warn = (
        bool(normalized.efficiency_violations)
        or normalized.budget_utilization_ratio
        > thresholds.max_budget_utilization_warn
        or normalized.throughput_ratio < thresholds.min_throughput_ratio_warn
    )
    if eff_fail:
        violations.append(
            InspectorViolation(
                code=ViolationCode.UPSTREAM_EFFICIENCY_FAIL,
                severity=ViolationSeverity.FAIL,
                domain=ViolationDomain.EFFICIENCY,
                message="Efficiency failed upstream gate or fail threshold.",
                evidence=(
                    (
                        "budget_utilization_ratio",
                        f"{normalized.budget_utilization_ratio:.6f}",
                    ),
                    ("throughput_ratio", f"{normalized.throughput_ratio:.6f}"),
                ),
            )
        )
    elif eff_warn:
        violations.append(
            InspectorViolation(
                code=ViolationCode.UPSTREAM_EFFICIENCY_VIOLATIONS,
                severity=ViolationSeverity.WARN,
                domain=ViolationDomain.EFFICIENCY,
                message="Efficiency triggered advisory warning threshold.",
                evidence=(
                    (
                        "budget_utilization_ratio",
                        f"{normalized.budget_utilization_ratio:.6f}",
                    ),
                    ("throughput_ratio", f"{normalized.throughput_ratio:.6f}"),
                ),
            )
        )

    efx_fail = (
        not normalized.effectiveness_ok
        or normalized.precision < thresholds.min_precision_fail
        or normalized.recall < thresholds.min_recall_fail
        or normalized.golden_match_score < thresholds.min_golden_match_fail
    )
    efx_warn = (
        bool(normalized.effectiveness_violations)
        or normalized.precision < thresholds.min_precision_warn
        or normalized.recall < thresholds.min_recall_warn
        or normalized.golden_match_score < thresholds.min_golden_match_warn
    )
    if efx_fail:
        violations.append(
            InspectorViolation(
                code=ViolationCode.UPSTREAM_EFFECTIVENESS_FAIL,
                severity=ViolationSeverity.FAIL,
                domain=ViolationDomain.EFFECTIVENESS,
                message="Effectiveness failed upstream gate or fail threshold.",
                evidence=(
                    ("precision", f"{normalized.precision:.6f}"),
                    ("recall", f"{normalized.recall:.6f}"),
                    (
                        "golden_match_score",
                        f"{normalized.golden_match_score:.6f}",
                    ),
                ),
            )
        )
    elif efx_warn:
        violations.append(
            InspectorViolation(
                code=ViolationCode.UPSTREAM_EFFECTIVENESS_VIOLATIONS,
                severity=ViolationSeverity.WARN,
                domain=ViolationDomain.EFFECTIVENESS,
                message="Effectiveness triggered advisory warning threshold.",
                evidence=(
                    ("precision", f"{normalized.precision:.6f}"),
                    ("recall", f"{normalized.recall:.6f}"),
                    (
                        "golden_match_score",
                        f"{normalized.golden_match_score:.6f}",
                    ),
                ),
            )
        )

    conflicts = detect_cross_module_conflicts(normalized, thresholds)
    diagnostic_score = compute_diagnostic_score(normalized, thresholds)
    violation_tuple = tuple(violations)

    has_fail = any(
        v.severity is ViolationSeverity.FAIL for v in violation_tuple
    ) or any(c.severity is ViolationSeverity.FAIL for c in conflicts)
    has_warn = any(
        v.severity is ViolationSeverity.WARN for v in violation_tuple
    ) or any(c.severity is ViolationSeverity.WARN for c in conflicts)

    if has_fail:
        terminal_verdict = Verdict.FAIL
        passed = False
        hard_fail_triggered = True
    elif has_warn:
        terminal_verdict = Verdict.WARN
        passed = True
        hard_fail_triggered = False
    else:
        terminal_verdict = Verdict.PASS
        passed = True
        hard_fail_triggered = False

    return _build_verdict(
        verdict=terminal_verdict,
        passed=passed,
        hard_fail_triggered=hard_fail_triggered,
        diagnostic_score=diagnostic_score,
        violations=violation_tuple,
        conflicts=conflicts,
        normalized_inputs=normalized,
        context=context,
    )
