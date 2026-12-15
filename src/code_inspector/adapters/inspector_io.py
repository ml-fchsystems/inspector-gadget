import fcntl
import hashlib
import hmac
import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from code_inspector.core.cross_module_inspector import (
    SCHEMA_VERSION,
    AuditVerificationResult,
    CrossModuleVerdict,
    canonicalize_jcs,
    serialize_verdict_payload,
    sha256_jcs_digest,
)
from code_inspector.core.effectiveness import EffectivenessReport
from code_inspector.core.efficiency import (
    EfficiencyReport,
    EfficiencyThresholds,
)

_GENESIS_PREV_HASH = "0" * 64
_DEFAULT_EFFICIENCY_THRESHOLDS = EfficiencyThresholds()


@dataclass(frozen=True, slots=True)
class AdaptedEfficiencyReport:
    ok: bool
    violations: tuple[str, ...]
    budget_utilization_ratio: float
    throughput_ratio: float


@dataclass(frozen=True, slots=True)
class AdaptedEffectivenessReport:
    ok: bool
    violations: tuple[str, ...]
    precision: float
    recall: float
    golden_match_score: float


def adapt_efficiency_report(
    report: EfficiencyReport,
    thresholds: EfficiencyThresholds = _DEFAULT_EFFICIENCY_THRESHOLDS,
) -> AdaptedEfficiencyReport:
    metrics = report.metrics
    mem_util = (
        metrics.peak_object_bytes / thresholds.max_batch_memory_bytes
        if thresholds.max_batch_memory_bytes > 0
        else 0.0
    )
    ops_util = (
        metrics.operation_count / thresholds.max_total_ops
        if thresholds.max_total_ops > 0
        else 0.0
    )
    return AdaptedEfficiencyReport(
        ok=report.passed,
        violations=tuple(v.code.value for v in report.violations),
        budget_utilization_ratio=max(mem_util, ops_util),
        throughput_ratio=metrics.yield_ratio,
    )


def adapt_effectiveness_report(
    report: EffectivenessReport,
) -> AdaptedEffectivenessReport:
    metrics = report.metrics
    return AdaptedEffectivenessReport(
        ok=report.passed,
        violations=tuple(v.code.value for v in report.violations),
        precision=float(metrics.precision),
        recall=float(metrics.defect_detection_rate),
        golden_match_score=float(metrics.semantic_preservation_expected),
    )


def _reject_json_constant(token: str) -> NoReturn:
    raise ValueError(f"Non-standard JSON constant not permitted: {token}")


def _compute_entry_hash(
    entry_without_curr_hash: Mapping[str, Any],
    hmac_key: bytes | None,
) -> str:
    canonical_bytes = canonicalize_jcs(entry_without_curr_hash)
    if hmac_key is not None:
        return hmac.new(hmac_key, canonical_bytes, hashlib.sha256).hexdigest()
    return hashlib.sha256(canonical_bytes).hexdigest()


def write_verdict_json(
    verdict: CrossModuleVerdict,
    output_path: Path,
    *,
    pretty: bool = False,
) -> str:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = serialize_verdict_payload(verdict)
    digest = sha256_jcs_digest(payload)
    if pretty:
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    else:
        serialized = canonicalize_jcs(payload).decode("utf-8")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(f"{serialized}\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, output_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return digest


def append_audit_jsonl(
    verdict: CrossModuleVerdict,
    ledger_path: Path,
    *,
    event_id: str,
    timestamp_utc: str,
    hmac_key: bytes | None = None,
) -> str:
    if len(event_id) < 16:
        raise ValueError("event_id must be at least 16 characters long")
    if not timestamp_utc.strip():
        raise ValueError("timestamp_utc must be non-empty")

    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    payload = serialize_verdict_payload(verdict)
    payload_sha256 = sha256_jcs_digest(payload)
    hash_alg = (
        "jcs-hmac-sha256-v1" if hmac_key is not None else "jcs-sha256-v1"
    )

    with open(ledger_path, "a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0)
            raw_content = fh.read()
            if raw_content and not raw_content.endswith("\n"):
                raise ValueError("Corrupt ledger: missing trailing newline")
            lines = [line for line in raw_content.splitlines() if line.strip()]
            if not lines:
                seq = 0
                prev_hash = _GENESIS_PREV_HASH
            else:
                last_obj = json.loads(
                    lines[-1], parse_constant=_reject_json_constant
                )
                if not isinstance(last_obj, dict):
                    raise ValueError("Corrupt ledger: last entry is not object")
                last_seq = last_obj.get("seq")
                last_hash = last_obj.get("curr_hash")
                if type(last_seq) is not int or not isinstance(
                    last_hash, str
                ):
                    raise ValueError("Corrupt ledger: missing seq or curr_hash")
                seq = last_seq + 1
                prev_hash = last_hash

            body: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "event_id": event_id,
                "timestamp_utc": timestamp_utc,
                "seq": seq,
                "prev_hash": prev_hash,
                "payload_sha256": payload_sha256,
                "hash_alg": hash_alg,
                "payload": payload,
            }
            curr_hash = _compute_entry_hash(body, hmac_key)
            entry = {**body, "curr_hash": curr_hash}
            serialized_entry = canonicalize_jcs(entry).decode("utf-8")

            fh.seek(0, os.SEEK_END)
            fh.write(f"{serialized_entry}\n")
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    return curr_hash


def verify_audit_jsonl(
    ledger_path: Path,
    *,
    expected_head_hash: str | None = None,
    hmac_key: bytes | None = None,
) -> AuditVerificationResult:
    if not ledger_path.exists():
        if (
            expected_head_hash is not None
            and expected_head_hash != _GENESIS_PREV_HASH
        ):
            return AuditVerificationResult(
                valid=False,
                event_count=0,
                head_hash=_GENESIS_PREV_HASH,
                first_corrupt_seq=0,
                error_reason="Ledger file does not exist.",
            )
        return AuditVerificationResult(
            valid=True,
            event_count=0,
            head_hash=_GENESIS_PREV_HASH,
        )

    expected_alg = (
        "jcs-hmac-sha256-v1" if hmac_key is not None else "jcs-sha256-v1"
    )

    with open(ledger_path, encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
        try:
            raw_lines = fh.read().splitlines()
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    lines = [line for line in raw_lines if line.strip()]
    if not lines:
        if (
            expected_head_hash is not None
            and expected_head_hash != _GENESIS_PREV_HASH
        ):
            return AuditVerificationResult(
                valid=False,
                event_count=0,
                head_hash=_GENESIS_PREV_HASH,
                first_corrupt_seq=0,
                error_reason="Ledger is empty but expected_head_hash was set.",
            )
        return AuditVerificationResult(
            valid=True,
            event_count=0,
            head_hash=_GENESIS_PREV_HASH,
        )

    expected_prev_hash = _GENESIS_PREV_HASH
    for idx, line in enumerate(lines):
        try:
            entry = json.loads(line, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            return AuditVerificationResult(
                valid=False,
                event_count=idx,
                head_hash=expected_prev_hash,
                first_corrupt_seq=idx,
                error_reason=f"Invalid JSON at seq {idx}: {exc}",
            )

        if not isinstance(entry, dict):
            return AuditVerificationResult(
                valid=False,
                event_count=idx,
                head_hash=expected_prev_hash,
                first_corrupt_seq=idx,
                error_reason=f"Entry at seq {idx} is not a JSON object.",
            )

        required_keys = {
            "schema_version",
            "event_id",
            "timestamp_utc",
            "seq",
            "prev_hash",
            "payload_sha256",
            "curr_hash",
            "hash_alg",
            "payload",
        }
        if set(entry) != required_keys:
            return AuditVerificationResult(
                valid=False,
                event_count=idx,
                head_hash=expected_prev_hash,
                first_corrupt_seq=idx,
                error_reason=f"Entry at seq {idx} has unexpected schema keys.",
            )

        if type(entry["seq"]) is not int or entry["seq"] != idx:
            return AuditVerificationResult(
                valid=False,
                event_count=idx,
                head_hash=expected_prev_hash,
                first_corrupt_seq=idx,
                error_reason=(
                    f"Sequence mismatch at index {idx}: got {entry['seq']}."
                ),
            )

        if entry["prev_hash"] != expected_prev_hash:
            return AuditVerificationResult(
                valid=False,
                event_count=idx,
                head_hash=expected_prev_hash,
                first_corrupt_seq=idx,
                error_reason=f"Broken prev_hash link at seq {idx}.",
            )

        if entry["hash_alg"] != expected_alg:
            return AuditVerificationResult(
                valid=False,
                event_count=idx,
                head_hash=expected_prev_hash,
                first_corrupt_seq=idx,
                error_reason=(
                    f"hash_alg mismatch at seq {idx}: expected {expected_alg}."
                ),
            )

        payload = entry["payload"]
        if not isinstance(payload, dict):
            return AuditVerificationResult(
                valid=False,
                event_count=idx,
                head_hash=expected_prev_hash,
                first_corrupt_seq=idx,
                error_reason=f"payload at seq {idx} is not a JSON object.",
            )

        try:
            recomputed_payload_digest = sha256_jcs_digest(payload)
        except ValueError as exc:
            return AuditVerificationResult(
                valid=False,
                event_count=idx,
                head_hash=expected_prev_hash,
                first_corrupt_seq=idx,
                error_reason=f"Payload canonicalization failed at seq {idx}: {exc}",
            )
        if not isinstance(
            entry["payload_sha256"], str
        ) or not hmac.compare_digest(
            entry["payload_sha256"], recomputed_payload_digest
        ):
            return AuditVerificationResult(
                valid=False,
                event_count=idx,
                head_hash=expected_prev_hash,
                first_corrupt_seq=idx,
                error_reason=f"payload_sha256 mismatch at seq {idx}.",
            )

        norm_inputs = payload.get("normalized_inputs")
        inner_input_digest = payload.get("input_digest")
        inner_verdict_digest = payload.get("verdict_digest")
        try:
            expected_inner_input = (
                sha256_jcs_digest(norm_inputs)
                if isinstance(norm_inputs, dict)
                else None
            )
            verdict_body = {
                k: v for k, v in payload.items() if k != "verdict_digest"
            }
            expected_inner_verdict = sha256_jcs_digest(verdict_body)
        except ValueError as exc:
            return AuditVerificationResult(
                valid=False,
                event_count=idx,
                head_hash=expected_prev_hash,
                first_corrupt_seq=idx,
                error_reason=(
                    f"Inner digest canonicalization failed at seq {idx}: {exc}"
                ),
            )
        if (
            expected_inner_input is None
            or not isinstance(inner_input_digest, str)
            or not hmac.compare_digest(inner_input_digest, expected_inner_input)
        ):
            return AuditVerificationResult(
                valid=False,
                event_count=idx,
                head_hash=expected_prev_hash,
                first_corrupt_seq=idx,
                error_reason=f"Inner input_digest mismatch at seq {idx}.",
            )
        if not isinstance(
            inner_verdict_digest, str
        ) or not hmac.compare_digest(
            inner_verdict_digest, expected_inner_verdict
        ):
            return AuditVerificationResult(
                valid=False,
                event_count=idx,
                head_hash=expected_prev_hash,
                first_corrupt_seq=idx,
                error_reason=f"Inner verdict_digest mismatch at seq {idx}.",
            )

        body = {k: v for k, v in entry.items() if k != "curr_hash"}
        try:
            recomputed_curr_hash = _compute_entry_hash(body, hmac_key)
        except ValueError as exc:
            return AuditVerificationResult(
                valid=False,
                event_count=idx,
                head_hash=expected_prev_hash,
                first_corrupt_seq=idx,
                error_reason=f"Entry canonicalization failed at seq {idx}: {exc}",
            )
        curr_hash = entry["curr_hash"]
        if not isinstance(curr_hash, str) or not hmac.compare_digest(
            curr_hash, recomputed_curr_hash
        ):
            return AuditVerificationResult(
                valid=False,
                event_count=idx,
                head_hash=expected_prev_hash,
                first_corrupt_seq=idx,
                error_reason=f"curr_hash verification failed at seq {idx}.",
            )

        expected_prev_hash = curr_hash

    total_events = len(lines)
    if expected_head_hash is not None and not hmac.compare_digest(
        expected_prev_hash, expected_head_hash
    ):
        return AuditVerificationResult(
            valid=False,
            event_count=total_events,
            head_hash=expected_prev_hash,
            first_corrupt_seq=total_events - 1,
            error_reason="Head hash does not match expected_head_hash anchor.",
        )

    return AuditVerificationResult(
        valid=True,
        event_count=total_events,
        head_hash=expected_prev_hash,
    )
