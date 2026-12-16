import fcntl
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Literal, NoReturn

from code_inspector.adapters.runners.check_runner import run_gitleaks_stdin_scan
from code_inspector.core.cross_module_inspector import (
    canonicalize_jcs,
    sha256_jcs_digest,
)
from code_inspector.core.eval_gate import CheckOutcome
from code_inspector.core.harness_registry import (
    DEFAULT_HARNESS_POLICY,
    HARNESS_SCHEMA_VERSION,
    EvalState,
    EvidenceReceipt,
    ExperienceLesson,
    HarnessBudgetPolicy,
    HarnessSnapshot,
    LessonStatus,
    ReceiptStatus,
    RunCostProvenance,
    assert_no_grader_verdicts,
    validate_cost_provenance,
    validate_experience_lesson,
)

V3RecordType = Literal[
    "harness_snapshot",
    "evidence_receipt",
    "experience_lesson",
    "run_cost_provenance",
]


def _reject_json_constant(token: str) -> NoReturn:
    raise ValueError(f"Non-standard JSON constant not permitted: {token}")


def _append_jsonl_record(
    ledger_path: Path,
    *,
    record_type: V3RecordType,
    verdict_digest: str,
    timestamp_utc: str,
    body: dict[str, object],
    scan_secrets: bool = True,
    gitleaks_bin: str = "gitleaks",
) -> str:
    if not verdict_digest.strip():
        raise ValueError("verdict_digest must be non-empty")
    if not timestamp_utc.strip():
        raise ValueError("timestamp_utc must be non-empty")

    record_digest = sha256_jcs_digest(body)
    envelope: dict[str, object] = {
        "schema_version": HARNESS_SCHEMA_VERSION,
        "record_type": record_type,
        "verdict_digest": verdict_digest,
        "timestamp_utc": timestamp_utc,
        "record_digest": record_digest,
        "body": body,
    }
    serialized = canonicalize_jcs(envelope).decode("utf-8")
    assert_no_grader_verdicts(serialized)

    if scan_secrets:
        scan_check = run_gitleaks_stdin_scan(
            f"{serialized}\n",
            gitleaks_bin=gitleaks_bin,
        )
        if scan_check.outcome is not CheckOutcome.PASS:
            raise ValueError(
                f"Pre-write secret scan blocked ledger append: {scan_check.detail}"
            )

    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0, os.SEEK_END)
            fh.write(f"{serialized}\n")
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    return record_digest


def append_harness_snapshot(
    ledger_path: Path,
    snapshot: HarnessSnapshot,
    *,
    verdict_digest: str,
    timestamp_utc: str,
    scan_secrets: bool = True,
    gitleaks_bin: str = "gitleaks",
) -> str:
    body: dict[str, object] = {
        "snapshot_id": snapshot.snapshot_id,
        "commit_sha": snapshot.commit_sha,
        "always_on_bytes": snapshot.always_on_bytes,
        "always_on_chars": snapshot.always_on_chars,
        "tree_digest": snapshot.tree_digest,
        "components": [
            {
                "component_id": item.component_id,
                "tier": item.tier.value,
                "rel_path": item.rel_path,
                "sha256": item.sha256,
                "byte_len": item.byte_len,
                "char_len": item.char_len,
                "always_on": item.always_on,
            }
            for item in snapshot.components
        ],
    }
    return _append_jsonl_record(
        ledger_path,
        record_type="harness_snapshot",
        verdict_digest=verdict_digest,
        timestamp_utc=timestamp_utc,
        body=body,
        scan_secrets=scan_secrets,
        gitleaks_bin=gitleaks_bin,
    )


def append_evidence_receipt(
    ledger_path: Path,
    receipt: EvidenceReceipt,
    *,
    timestamp_utc: str,
    scan_secrets: bool = True,
    gitleaks_bin: str = "gitleaks",
) -> str:
    body: dict[str, object] = {
        "schema_version": receipt.schema_version,
        "status": receipt.status.value,
        "commit_sha": receipt.commit_sha,
        "command": receipt.command,
        "input_digest": receipt.input_digest,
        "verdict_digest": receipt.verdict_digest,
        "artifact_hashes": [[path, digest] for path, digest in receipt.artifact_hashes],
        "verified_refs": list(receipt.verified_refs),
        "issues": list(receipt.issues),
    }
    return _append_jsonl_record(
        ledger_path,
        record_type="evidence_receipt",
        verdict_digest=receipt.verdict_digest,
        timestamp_utc=timestamp_utc,
        body=body,
        scan_secrets=scan_secrets,
        gitleaks_bin=gitleaks_bin,
    )


def append_experience_lesson(
    ledger_path: Path,
    lesson: ExperienceLesson,
    *,
    timestamp_utc: str,
    scan_secrets: bool = True,
    gitleaks_bin: str = "gitleaks",
) -> str:
    violations = validate_experience_lesson(lesson)
    if violations:
        messages = "; ".join(v.message for v in violations)
        raise ValueError(f"Invalid ExperienceLesson: {messages}")

    body: dict[str, object] = {
        "lesson_id": lesson.lesson_id,
        "domain": lesson.domain,
        "cue": lesson.cue,
        "lesson": lesson.lesson,
        "evidence": lesson.evidence,
        "source": lesson.source,
        "snapshot_id": lesson.snapshot_id,
        "receipt_digest": lesson.receipt_digest,
        "verdict_digest": lesson.verdict_digest,
        "status": lesson.status.value,
    }
    return _append_jsonl_record(
        ledger_path,
        record_type="experience_lesson",
        verdict_digest=lesson.verdict_digest,
        timestamp_utc=timestamp_utc,
        body=body,
        scan_secrets=scan_secrets,
        gitleaks_bin=gitleaks_bin,
    )


def append_cost_provenance(
    ledger_path: Path,
    cost: RunCostProvenance,
    *,
    timestamp_utc: str,
    policy: HarnessBudgetPolicy = DEFAULT_HARNESS_POLICY,
    scan_secrets: bool = True,
    gitleaks_bin: str = "gitleaks",
) -> str:
    violations = validate_cost_provenance(cost, policy=policy)
    if violations:
        messages = "; ".join(v.message for v in violations)
        raise ValueError(f"Invalid RunCostProvenance: {messages}")

    body: dict[str, object] = {
        "run_id": cost.run_id,
        "verdict_digest": cost.verdict_digest,
        "new_usd": cost.new_usd,
        "replayed_usd": cost.replayed_usd,
        "cache_hit": cost.cache_hit,
        "eval_state": cost.eval_state.value,
        "score": cost.score,
    }
    return _append_jsonl_record(
        ledger_path,
        record_type="run_cost_provenance",
        verdict_digest=cost.verdict_digest,
        timestamp_utc=timestamp_utc,
        body=body,
        scan_secrets=scan_secrets,
        gitleaks_bin=gitleaks_bin,
    )


def stream_v3_ledger_records(
    ledger_path: Path,
    *,
    verdict_digest: str | None = None,
) -> Iterator[dict[str, object]]:
    if not ledger_path.exists():
        return

    with ledger_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parsed: object = json.loads(
                stripped,
                parse_constant=_reject_json_constant,
            )
            if not isinstance(parsed, dict):
                raise ValueError(f"V3 ledger line {line_no} is not a JSON object.")
            body = parsed.get("body")
            stored_digest = parsed.get("record_digest")
            if not isinstance(body, dict) or not isinstance(stored_digest, str):
                raise ValueError(
                    f"V3 ledger line {line_no} missing body or record_digest."
                )
            recomputed = sha256_jcs_digest(body)
            if recomputed != stored_digest:
                raise ValueError(f"V3 ledger digest mismatch at line {line_no}.")
            if (
                verdict_digest is not None
                and parsed.get("verdict_digest") != verdict_digest
            ):
                continue
            yield parsed


def stream_experience_lessons(
    ledger_path: Path,
    *,
    verdict_digest: str | None = None,
) -> Iterator[ExperienceLesson]:
    for record in stream_v3_ledger_records(
        ledger_path,
        verdict_digest=verdict_digest,
    ):
        if record.get("record_type") != "experience_lesson":
            continue
        body = record["body"]
        if not isinstance(body, dict):
            continue
        source_raw = body["source"]
        if source_raw not in ("deterministic", "human"):
            raise ValueError(f"Unsupported lesson source: {source_raw!r}")
        source_lit: Literal["deterministic", "human"] = (
            "deterministic" if source_raw == "deterministic" else "human"
        )
        yield ExperienceLesson(
            lesson_id=str(body["lesson_id"]),
            domain=str(body["domain"]),
            cue=str(body["cue"]),
            lesson=str(body["lesson"]),
            evidence=str(body["evidence"]),
            source=source_lit,
            snapshot_id=str(body["snapshot_id"]),
            receipt_digest=str(body["receipt_digest"]),
            verdict_digest=str(body["verdict_digest"]),
            status=LessonStatus(str(body["status"])),
        )


def stream_cost_provenance(
    ledger_path: Path,
    *,
    verdict_digest: str | None = None,
) -> Iterator[RunCostProvenance]:
    for record in stream_v3_ledger_records(
        ledger_path,
        verdict_digest=verdict_digest,
    ):
        if record.get("record_type") != "run_cost_provenance":
            continue
        body = record["body"]
        if not isinstance(body, dict):
            continue
        raw_score = body.get("score")
        parsed_score: float | None = (
            float(raw_score)
            if isinstance(raw_score, int | float) and not isinstance(raw_score, bool)
            else None
        )
        yield RunCostProvenance(
            run_id=str(body["run_id"]),
            verdict_digest=str(body["verdict_digest"]),
            new_usd=float(body["new_usd"]),
            replayed_usd=float(body["replayed_usd"]),
            cache_hit=bool(body["cache_hit"]),
            eval_state=EvalState(str(body["eval_state"])),
            score=parsed_score,
        )


def stream_evidence_receipts(
    ledger_path: Path,
    *,
    verdict_digest: str | None = None,
) -> Iterator[EvidenceReceipt]:
    for record in stream_v3_ledger_records(
        ledger_path,
        verdict_digest=verdict_digest,
    ):
        if record.get("record_type") != "evidence_receipt":
            continue
        body = record["body"]
        if not isinstance(body, dict):
            continue
        raw_hashes = body.get("artifact_hashes", [])
        artifact_pairs: list[tuple[str, str]] = []
        if isinstance(raw_hashes, list):
            for pair in raw_hashes:
                if isinstance(pair, list) and len(pair) == 2:
                    artifact_pairs.append((str(pair[0]), str(pair[1])))
        raw_refs = body.get("verified_refs", [])
        raw_issues = body.get("issues", [])
        yield EvidenceReceipt(
            schema_version=HARNESS_SCHEMA_VERSION,
            status=ReceiptStatus(str(body["status"])),
            commit_sha=str(body["commit_sha"]),
            command=str(body["command"]),
            input_digest=str(body["input_digest"]),
            verdict_digest=str(body["verdict_digest"]),
            artifact_hashes=tuple(artifact_pairs),
            verified_refs=tuple(str(r) for r in raw_refs)
            if isinstance(raw_refs, list)
            else (),
            issues=tuple(str(i) for i in raw_issues)
            if isinstance(raw_issues, list)
            else (),
        )
