import math
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from code_inspector.core.cross_module_inspector import sha256_jcs_digest

HARNESS_SCHEMA_VERSION: Literal["v3.0"] = "v3.0"
DEFAULT_MAX_ALWAYS_ON_CHARS = 24_000
DEFAULT_MAX_ALWAYS_ON_BYTES = 24_000
CODEX_MAX_ALWAYS_ON_CHARS = 8_000
CODEX_MAX_ALWAYS_ON_BYTES = 8_000

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{7,64}$")
_AT_INCLUDE_RE = re.compile(r"@\[[^\]]*\]\([^)]+\)")

_GRADER_LEAK_MARKERS: tuple[str, ...] = (
    "GRADER_VERDICT",
    "RUBRIC_SCORE",
    "ANSWER_KEY",
    "JUDGE_VERDICT",
    "<grader_verdict>",
    "</grader_verdict>",
    "<rubric_score>",
)


class HarnessTier(StrEnum):
    C1_SYSTEM_PROMPT = "C1"
    C2_GUARDRAILS = "C2"
    C3_MEMORY = "C3"
    C4_TOOL_GUIDANCE = "C4"
    C5_SUBAGENTS = "C5"
    C6_SKILLS = "C6"
    C7_SCRIPTS = "C7"
    C8_PLUGINS = "C8"


ALWAYS_ON_TIERS: frozenset[HarnessTier] = frozenset(
    {
        HarnessTier.C1_SYSTEM_PROMPT,
        HarnessTier.C2_GUARDRAILS,
        HarnessTier.C3_MEMORY,
        HarnessTier.C4_TOOL_GUIDANCE,
    }
)


class ReceiptStatus(StrEnum):
    VERIFIED = "verified"
    MISSING_ARTIFACT = "missing_artifact"
    HASH_MISMATCH = "hash_mismatch"
    DRIFT = "drift"
    LEAK_DETECTED = "leak_detected"


class LessonStatus(StrEnum):
    ACTIVE = "active"
    STALE = "stale"
    QUARANTINED = "quarantined"


class EvalState(StrEnum):
    SCORED = "scored"
    UNSCORED = "unscored"
    ERROR = "error"


class HarnessViolationCode(StrEnum):
    INVALID_PATH = "HRN-PATH-001"
    SYMLINK_REJECTED = "HRN-PATH-002"
    AT_INCLUDE_REJECTED = "HRN-PATH-003"
    DUPLICATE_COMPONENT = "HRN-REG-001"
    INVALID_SHA256 = "HRN-HASH-001"
    ALWAYS_ON_CHAR_CAP = "HRN-CAP-001"
    ALWAYS_ON_BYTE_CAP = "HRN-CAP-002"
    EXTRACTION_ISSUE = "HRN-EXT-001"
    RECEIPT_INCOMPLETE = "HRN-RCP-001"
    RECEIPT_DRIFT = "HRN-RCP-002"
    RECEIPT_HASH_MISMATCH = "HRN-RCP-003"
    GRADER_LEAK = "HRN-LEAK-001"
    INVALID_LESSON = "HRN-LES-001"
    COST_CAP_EXCEEDED = "HRN-COST-001"
    INVALID_COST_PROVENANCE = "HRN-COST-002"


@dataclass(frozen=True, slots=True)
class HarnessBudgetPolicy:
    max_always_on_chars: int = DEFAULT_MAX_ALWAYS_ON_CHARS
    max_always_on_bytes: int = DEFAULT_MAX_ALWAYS_ON_BYTES
    max_new_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.max_always_on_chars <= 0:
            raise ValueError("max_always_on_chars must be > 0")
        if self.max_always_on_bytes <= 0:
            raise ValueError("max_always_on_bytes must be > 0")
        if not math.isfinite(self.max_new_usd) or self.max_new_usd < 0.0:
            raise ValueError("max_new_usd must be finite and >= 0.0")


DEFAULT_HARNESS_POLICY = HarnessBudgetPolicy()
CODEX_HARNESS_POLICY = HarnessBudgetPolicy(
    max_always_on_chars=CODEX_MAX_ALWAYS_ON_CHARS,
    max_always_on_bytes=CODEX_MAX_ALWAYS_ON_BYTES,
    max_new_usd=0.0,
)


@dataclass(frozen=True, slots=True)
class HarnessExtractionIssue:
    rel_path: str
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class HarnessComponentEntry:
    component_id: str
    tier: HarnessTier
    rel_path: str
    sha256: str
    byte_len: int
    char_len: int
    always_on: bool
    is_symlink: bool = False
    has_at_include: bool = False


@dataclass(frozen=True, slots=True)
class HarnessViolation:
    code: HarnessViolationCode
    subject: str
    message: str


@dataclass(frozen=True, slots=True)
class HarnessSnapshot:
    snapshot_id: str
    commit_sha: str
    components: tuple[HarnessComponentEntry, ...]
    always_on_bytes: int
    always_on_chars: int
    tree_digest: str
    extraction_issues: tuple[HarnessExtractionIssue, ...] = ()


@dataclass(frozen=True, slots=True)
class HarnessEvaluation:
    status: Literal["PASS", "FAIL", "BLOCKED"]
    snapshot: HarnessSnapshot
    violations: tuple[HarnessViolation, ...]


@dataclass(frozen=True, slots=True)
class EvidenceReceipt:
    schema_version: Literal["v3.0"]
    status: ReceiptStatus
    commit_sha: str
    command: str
    input_digest: str
    verdict_digest: str
    artifact_hashes: tuple[tuple[str, str], ...]
    verified_refs: tuple[str, ...]
    issues: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ExperienceLesson:
    lesson_id: str
    domain: str
    cue: str
    lesson: str
    evidence: str
    source: Literal["deterministic", "human"]
    snapshot_id: str
    receipt_digest: str
    verdict_digest: str
    status: LessonStatus


@dataclass(frozen=True, slots=True)
class RunCostProvenance:
    run_id: str
    verdict_digest: str
    new_usd: float
    replayed_usd: float
    cache_hit: bool
    eval_state: EvalState
    score: float | None = None


def is_valid_posix_rel_path(rel_path: str) -> bool:
    if not rel_path or rel_path.startswith("/") or "\\" in rel_path:
        return False
    if "\x00" in rel_path or "\n" in rel_path or "\r" in rel_path:
        return False
    if _AT_INCLUDE_RE.search(rel_path) is not None:
        return False
    parts = rel_path.split("/")
    return all(part not in ("", ".", "..") for part in parts)


def contains_at_include(text: str) -> bool:
    return _AT_INCLUDE_RE.search(text) is not None


def is_valid_sha256_hex(digest: str) -> bool:
    return _SHA256_HEX_RE.match(digest) is not None


def is_valid_commit_sha(commit_sha: str) -> bool:
    return _COMMIT_SHA_RE.match(commit_sha) is not None


def find_grader_leak_markers(text: str) -> tuple[str, ...]:
    upper = text.upper()
    hits = [marker for marker in _GRADER_LEAK_MARKERS if marker.upper() in upper]
    return tuple(hits)


def assert_no_grader_verdicts(text: str) -> None:
    hits = find_grader_leak_markers(text)
    if hits:
        joined = ", ".join(hits)
        raise ValueError(f"Grader verdict leak marker detected: {joined}")


def compute_tree_digest(
    components: tuple[HarnessComponentEntry, ...],
) -> str:
    sorted_components = sorted(
        components,
        key=lambda item: (item.tier.value, item.rel_path),
    )
    payload: dict[str, object] = {
        "schema_version": HARNESS_SCHEMA_VERSION,
        "components": [
            {
                "always_on": item.always_on,
                "byte_len": item.byte_len,
                "char_len": item.char_len,
                "component_id": item.component_id,
                "rel_path": item.rel_path,
                "sha256": item.sha256,
                "tier": item.tier.value,
            }
            for item in sorted_components
        ],
    }
    return sha256_jcs_digest(payload)


def build_harness_snapshot(
    *,
    snapshot_id: str,
    commit_sha: str,
    components: tuple[HarnessComponentEntry, ...],
    extraction_issues: tuple[HarnessExtractionIssue, ...] = (),
) -> HarnessSnapshot:
    ordered = tuple(
        sorted(components, key=lambda item: (item.tier.value, item.rel_path))
    )
    always_on_bytes = sum(
        item.byte_len for item in ordered if item.tier in ALWAYS_ON_TIERS
    )
    always_on_chars = sum(
        item.char_len for item in ordered if item.tier in ALWAYS_ON_TIERS
    )
    tree_digest = compute_tree_digest(ordered)
    return HarnessSnapshot(
        snapshot_id=snapshot_id,
        commit_sha=commit_sha,
        components=ordered,
        always_on_bytes=always_on_bytes,
        always_on_chars=always_on_chars,
        tree_digest=tree_digest,
        extraction_issues=extraction_issues,
    )


def evaluate_harness_snapshot(
    snapshot: HarnessSnapshot,
    policy: HarnessBudgetPolicy = DEFAULT_HARNESS_POLICY,
) -> HarnessEvaluation:
    if snapshot.extraction_issues:
        issue_violations = tuple(
            HarnessViolation(
                code=HarnessViolationCode.EXTRACTION_ISSUE,
                subject=issue.rel_path,
                message=f"[{issue.code}] {issue.message}",
            )
            for issue in snapshot.extraction_issues
        )
        return HarnessEvaluation(
            status="BLOCKED",
            snapshot=snapshot,
            violations=issue_violations,
        )

    violations: list[HarnessViolation] = []
    if not snapshot.snapshot_id.strip():
        violations.append(
            HarnessViolation(
                code=HarnessViolationCode.INVALID_PATH,
                subject="snapshot_id",
                message="snapshot_id must be non-empty.",
            )
        )
    if not is_valid_commit_sha(snapshot.commit_sha):
        violations.append(
            HarnessViolation(
                code=HarnessViolationCode.INVALID_SHA256,
                subject="commit_sha",
                message="commit_sha must be 7-64 lowercase hex characters.",
            )
        )

    seen_paths: set[str] = set()
    seen_ids: set[str] = set()
    computed_chars = 0
    computed_bytes = 0

    for item in snapshot.components:
        if item.component_id in seen_ids:
            violations.append(
                HarnessViolation(
                    code=HarnessViolationCode.DUPLICATE_COMPONENT,
                    subject=item.component_id,
                    message=f"Duplicate component_id: {item.component_id}",
                )
            )
        seen_ids.add(item.component_id)

        if item.rel_path in seen_paths:
            violations.append(
                HarnessViolation(
                    code=HarnessViolationCode.DUPLICATE_COMPONENT,
                    subject=item.rel_path,
                    message=f"Duplicate component rel_path: {item.rel_path}",
                )
            )
        seen_paths.add(item.rel_path)

        if not is_valid_posix_rel_path(item.rel_path):
            violations.append(
                HarnessViolation(
                    code=HarnessViolationCode.INVALID_PATH,
                    subject=item.rel_path,
                    message=(
                        "Component rel_path must be normalized relative POSIX "
                        "without '..' or leading '/'."
                    ),
                )
            )
        if item.is_symlink:
            violations.append(
                HarnessViolation(
                    code=HarnessViolationCode.SYMLINK_REJECTED,
                    subject=item.rel_path,
                    message="Symlinks are prohibited in harness surfaces.",
                )
            )
        if item.has_at_include:
            violations.append(
                HarnessViolation(
                    code=HarnessViolationCode.AT_INCLUDE_REJECTED,
                    subject=item.rel_path,
                    message="@[label](path) includes are prohibited.",
                )
            )
        if not is_valid_sha256_hex(item.sha256):
            violations.append(
                HarnessViolation(
                    code=HarnessViolationCode.INVALID_SHA256,
                    subject=item.rel_path,
                    message="Component sha256 must be 64 lowercase hex chars.",
                )
            )
        if item.byte_len < 0 or item.char_len < 0:
            violations.append(
                HarnessViolation(
                    code=HarnessViolationCode.INVALID_PATH,
                    subject=item.rel_path,
                    message="byte_len and char_len must be non-negative.",
                )
            )
        if item.tier in ALWAYS_ON_TIERS:
            computed_chars += item.char_len
            computed_bytes += item.byte_len

    if computed_chars > policy.max_always_on_chars:
        violations.append(
            HarnessViolation(
                code=HarnessViolationCode.ALWAYS_ON_CHAR_CAP,
                subject="always_on_chars",
                message=(
                    f"C1-C4 always_on_chars {computed_chars} exceeds "
                    f"cap {policy.max_always_on_chars}."
                ),
            )
        )
    if computed_bytes > policy.max_always_on_bytes:
        violations.append(
            HarnessViolation(
                code=HarnessViolationCode.ALWAYS_ON_BYTE_CAP,
                subject="always_on_bytes",
                message=(
                    f"C1-C4 always_on_bytes {computed_bytes} exceeds "
                    f"cap {policy.max_always_on_bytes}."
                ),
            )
        )

    expected_digest = compute_tree_digest(snapshot.components)
    if snapshot.tree_digest != expected_digest:
        violations.append(
            HarnessViolation(
                code=HarnessViolationCode.RECEIPT_HASH_MISMATCH,
                subject="tree_digest",
                message="HarnessSnapshot.tree_digest does not match components.",
            )
        )

    status: Literal["PASS", "FAIL"] = "PASS" if not violations else "FAIL"
    return HarnessEvaluation(
        status=status,
        snapshot=snapshot,
        violations=tuple(violations),
    )


def verify_evidence_receipt(
    receipt: EvidenceReceipt,
    *,
    expected_commit_sha: str,
    expected_input_digest: str,
    observed_artifact_hashes: tuple[tuple[str, str], ...],
    leak_detected: bool = False,
) -> EvidenceReceipt:
    issues: list[str] = list(receipt.issues)
    status = ReceiptStatus.VERIFIED

    if leak_detected:
        issues.append("Secret or grader leak detected during verification.")
        status = ReceiptStatus.LEAK_DETECTED

    if not receipt.command.strip():
        issues.append("EvidenceReceipt.command must be non-empty.")
        status = ReceiptStatus.MISSING_ARTIFACT

    if not receipt.input_digest.strip() or not receipt.verdict_digest.strip():
        issues.append("input_digest and verdict_digest must be non-empty.")
        status = ReceiptStatus.MISSING_ARTIFACT

    if not receipt.artifact_hashes:
        issues.append("EvidenceReceipt.artifact_hashes must be non-empty.")
        status = ReceiptStatus.MISSING_ARTIFACT

    if (
        receipt.commit_sha != expected_commit_sha
        or receipt.input_digest != expected_input_digest
    ):
        issues.append("Commit SHA or input_digest drift detected against receipt.")
        if status is ReceiptStatus.VERIFIED:
            status = ReceiptStatus.DRIFT

    observed_map = dict(observed_artifact_hashes)
    for rel_path, expected_hash in receipt.artifact_hashes:
        if not is_valid_posix_rel_path(rel_path):
            issues.append(f"Invalid artifact path: {rel_path}")
            if status is ReceiptStatus.VERIFIED:
                status = ReceiptStatus.MISSING_ARTIFACT
            continue
        if not is_valid_sha256_hex(expected_hash):
            issues.append(f"Invalid SHA-256 hex for {rel_path}")
            if status is ReceiptStatus.VERIFIED:
                status = ReceiptStatus.HASH_MISMATCH
            continue
        actual_hash = observed_map.get(rel_path)
        if actual_hash is None:
            issues.append(f"Missing artifact: {rel_path}")
            if status is ReceiptStatus.VERIFIED:
                status = ReceiptStatus.MISSING_ARTIFACT
        elif actual_hash != expected_hash:
            issues.append(f"Artifact hash mismatch for {rel_path}")
            if status is ReceiptStatus.VERIFIED:
                status = ReceiptStatus.HASH_MISMATCH

    if issues and status is ReceiptStatus.VERIFIED:
        status = ReceiptStatus.DRIFT

    return EvidenceReceipt(
        schema_version=HARNESS_SCHEMA_VERSION,
        status=status,
        commit_sha=receipt.commit_sha,
        command=receipt.command,
        input_digest=receipt.input_digest,
        verdict_digest=receipt.verdict_digest,
        artifact_hashes=tuple(sorted(receipt.artifact_hashes)),
        verified_refs=receipt.verified_refs,
        issues=tuple(issues),
    )


def compute_receipt_digest(receipt: EvidenceReceipt) -> str:
    payload: dict[str, object] = {
        "artifact_hashes": [
            [path, digest] for path, digest in sorted(receipt.artifact_hashes)
        ],
        "command": receipt.command,
        "commit_sha": receipt.commit_sha,
        "input_digest": receipt.input_digest,
        "issues": list(receipt.issues),
        "schema_version": receipt.schema_version,
        "status": receipt.status.value,
        "verdict_digest": receipt.verdict_digest,
        "verified_refs": list(receipt.verified_refs),
    }
    return sha256_jcs_digest(payload)


def validate_experience_lesson(
    lesson: ExperienceLesson,
) -> tuple[HarnessViolation, ...]:
    violations: list[HarnessViolation] = []
    for field_name, raw_value in (
        ("lesson_id", lesson.lesson_id),
        ("domain", lesson.domain),
        ("cue", lesson.cue),
        ("lesson", lesson.lesson),
        ("evidence", lesson.evidence),
        ("snapshot_id", lesson.snapshot_id),
        ("receipt_digest", lesson.receipt_digest),
        ("verdict_digest", lesson.verdict_digest),
    ):
        if not raw_value.strip():
            violations.append(
                HarnessViolation(
                    code=HarnessViolationCode.INVALID_LESSON,
                    subject=field_name,
                    message=f"ExperienceLesson.{field_name} must be non-empty.",
                )
            )
        leak_hits = find_grader_leak_markers(raw_value)
        if leak_hits:
            violations.append(
                HarnessViolation(
                    code=HarnessViolationCode.GRADER_LEAK,
                    subject=field_name,
                    message=(
                        f"Grader leak markers in {field_name}: {', '.join(leak_hits)}"
                    ),
                )
            )
    return tuple(violations)


def validate_cost_provenance(
    cost: RunCostProvenance,
    policy: HarnessBudgetPolicy = DEFAULT_HARNESS_POLICY,
) -> tuple[HarnessViolation, ...]:
    violations: list[HarnessViolation] = []
    if not cost.run_id.strip() or not cost.verdict_digest.strip():
        violations.append(
            HarnessViolation(
                code=HarnessViolationCode.INVALID_COST_PROVENANCE,
                subject="run_id",
                message="run_id and verdict_digest must be non-empty.",
            )
        )
    if not math.isfinite(cost.new_usd) or cost.new_usd < 0.0:
        violations.append(
            HarnessViolation(
                code=HarnessViolationCode.INVALID_COST_PROVENANCE,
                subject="new_usd",
                message="new_usd must be finite and >= 0.0.",
            )
        )
    elif cost.new_usd > policy.max_new_usd:
        violations.append(
            HarnessViolation(
                code=HarnessViolationCode.COST_CAP_EXCEEDED,
                subject="new_usd",
                message=(
                    f"new_usd {cost.new_usd:.6f} exceeds cap {policy.max_new_usd:.6f}."
                ),
            )
        )
    if not math.isfinite(cost.replayed_usd) or cost.replayed_usd < 0.0:
        violations.append(
            HarnessViolation(
                code=HarnessViolationCode.INVALID_COST_PROVENANCE,
                subject="replayed_usd",
                message="replayed_usd must be finite and >= 0.0.",
            )
        )
    if cost.eval_state in (EvalState.UNSCORED, EvalState.ERROR) and (
        cost.score is not None
    ):
        violations.append(
            HarnessViolation(
                code=HarnessViolationCode.INVALID_COST_PROVENANCE,
                subject="score",
                message=(
                    "Unscored or errored runs must keep score=None; "
                    "never coerce unscored runs to 0.0."
                ),
            )
        )
    if cost.eval_state is EvalState.SCORED and (
        cost.score is None or not math.isfinite(cost.score)
    ):
        violations.append(
            HarnessViolation(
                code=HarnessViolationCode.INVALID_COST_PROVENANCE,
                subject="score",
                message="Scored runs must provide a finite numeric score.",
            )
        )
    return tuple(violations)
