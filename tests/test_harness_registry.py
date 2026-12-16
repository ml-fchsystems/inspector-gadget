from pathlib import Path

import pytest

from code_inspector.adapters.harness_io import (
    build_evidence_receipt,
    scan_harness_snapshot,
)
from code_inspector.adapters.v3_ledger_io import (
    append_cost_provenance,
    append_evidence_receipt,
    append_experience_lesson,
    append_harness_snapshot,
    stream_cost_provenance,
    stream_evidence_receipts,
    stream_experience_lessons,
)
from code_inspector.core.harness_registry import (
    CODEX_HARNESS_POLICY,
    DEFAULT_HARNESS_POLICY,
    HARNESS_SCHEMA_VERSION,
    EvalState,
    ExperienceLesson,
    HarnessComponentEntry,
    HarnessExtractionIssue,
    HarnessTier,
    HarnessViolationCode,
    LessonStatus,
    ReceiptStatus,
    RunCostProvenance,
    assert_no_grader_verdicts,
    build_harness_snapshot,
    compute_receipt_digest,
    evaluate_harness_snapshot,
    is_valid_posix_rel_path,
    validate_cost_provenance,
    validate_experience_lesson,
    verify_evidence_receipt,
)

_SAMPLE_SHA = "a" * 64
_VERDICT_DIGEST = f"jcs-sha256-v1:{'b' * 64}"
_INPUT_DIGEST = f"jcs-sha256-v1:{'c' * 64}"
_COMMIT_SHA = "e6439e4"


def test_posix_path_validation() -> None:
    assert is_valid_posix_rel_path("AGENTS.md")
    assert is_valid_posix_rel_path("scripts/check.py")
    assert not is_valid_posix_rel_path("")
    assert not is_valid_posix_rel_path("/abs/path.md")
    assert not is_valid_posix_rel_path("../escape.md")
    assert not is_valid_posix_rel_path("dir\\win.md")
    assert not is_valid_posix_rel_path("@[doc](AGENTS.md)")


def test_c1_c4_always_on_budget_caps_default_and_codex() -> None:
    big_c1 = HarnessComponentEntry(
        component_id="C1:AGENTS.md",
        tier=HarnessTier.C1_SYSTEM_PROMPT,
        rel_path="AGENTS.md",
        sha256=_SAMPLE_SHA,
        byte_len=9_000,
        char_len=9_000,
        always_on=True,
    )
    c6_skill = HarnessComponentEntry(
        component_id="C6:skills/helper.md",
        tier=HarnessTier.C6_SKILLS,
        rel_path="skills/helper.md",
        sha256=_SAMPLE_SHA,
        byte_len=30_000,
        char_len=30_000,
        always_on=False,
    )
    snap = build_harness_snapshot(
        snapshot_id="snap-001",
        commit_sha=_COMMIT_SHA,
        components=(big_c1, c6_skill),
    )

    default_eval = evaluate_harness_snapshot(snap, DEFAULT_HARNESS_POLICY)
    assert default_eval.status == "PASS"

    codex_eval = evaluate_harness_snapshot(snap, CODEX_HARNESS_POLICY)
    assert codex_eval.status == "FAIL"
    codes = {v.code for v in codex_eval.violations}
    assert HarnessViolationCode.ALWAYS_ON_CHAR_CAP in codes
    assert HarnessViolationCode.ALWAYS_ON_BYTE_CAP in codes


def test_symlink_and_at_include_rejected_and_extraction_issue_blocks() -> None:
    bad_entry = HarnessComponentEntry(
        component_id="C1:AGENTS.md",
        tier=HarnessTier.C1_SYSTEM_PROMPT,
        rel_path="AGENTS.md",
        sha256=_SAMPLE_SHA,
        byte_len=128,
        char_len=128,
        always_on=True,
        is_symlink=True,
        has_at_include=True,
    )
    snap = build_harness_snapshot(
        snapshot_id="snap-bad",
        commit_sha=_COMMIT_SHA,
        components=(bad_entry,),
    )
    ev = evaluate_harness_snapshot(snap)
    assert ev.status == "FAIL"
    codes = {v.code for v in ev.violations}
    assert HarnessViolationCode.SYMLINK_REJECTED in codes
    assert HarnessViolationCode.AT_INCLUDE_REJECTED in codes

    blocked_snap = build_harness_snapshot(
        snapshot_id="snap-blocked",
        commit_sha=_COMMIT_SHA,
        components=(),
        extraction_issues=(
            HarnessExtractionIssue(
                rel_path="AGENTS.md",
                code="UnicodeDecodeError",
                message="invalid utf-8 byte",
            ),
        ),
    )
    blocked_eval = evaluate_harness_snapshot(blocked_snap)
    assert blocked_eval.status == "BLOCKED"


def test_evidence_receipt_detects_drift_and_hash_mismatch(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "report.json"
    artifact.write_text('{"ok": true}\n', encoding="utf-8")

    receipt = build_evidence_receipt(
        repo_root=tmp_path,
        commit_sha=_COMMIT_SHA,
        command="uv run pytest -q",
        input_digest=_INPUT_DIGEST,
        verdict_digest=_VERDICT_DIGEST,
        artifact_rel_paths=("report.json",),
    )
    assert receipt.status is ReceiptStatus.VERIFIED

    verified = verify_evidence_receipt(
        receipt,
        expected_commit_sha=_COMMIT_SHA,
        expected_input_digest=_INPUT_DIGEST,
        observed_artifact_hashes=receipt.artifact_hashes,
    )
    assert verified.status is ReceiptStatus.VERIFIED

    drifted = verify_evidence_receipt(
        receipt,
        expected_commit_sha=_COMMIT_SHA,
        expected_input_digest=f"jcs-sha256-v1:{'d' * 64}",
        observed_artifact_hashes=receipt.artifact_hashes,
    )
    assert drifted.status is ReceiptStatus.DRIFT

    mutated = verify_evidence_receipt(
        receipt,
        expected_commit_sha=_COMMIT_SHA,
        expected_input_digest=_INPUT_DIGEST,
        observed_artifact_hashes=(("report.json", "f" * 64),),
    )
    assert mutated.status is ReceiptStatus.HASH_MISMATCH


def test_multiline_experience_lesson_and_cost_provenance_roundtrip(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "AGENTS.md").write_text("Deterministic rules.\n", encoding="utf-8")
    (repo / "feature_map.toml").write_text(
        'schema_version = "3.0"\n',
        encoding="utf-8",
    )

    snap = scan_harness_snapshot(
        repo,
        snapshot_id="snap-rt-1",
        commit_sha=_COMMIT_SHA,
    )
    assert evaluate_harness_snapshot(snap).status == "PASS"

    receipt = build_evidence_receipt(
        repo_root=repo,
        commit_sha=_COMMIT_SHA,
        command="uv run pytest -q",
        input_digest=_INPUT_DIGEST,
        verdict_digest=_VERDICT_DIGEST,
        artifact_rel_paths=("AGENTS.md",),
    )
    receipt_digest = compute_receipt_digest(receipt)

    multiline_evidence = (
        "Observed in fixture batch:\n"
        "- ExitCode.NO_TESTS_COLLECTED = 5 returned on empty dir\n"
        "- Stale junit.xml masked crash prior to pre-delete"
    )
    lesson = ExperienceLesson(
        lesson_id="les-001",
        domain="eval_gate",
        cue="Empty pytest directory or pre-existing JUnit XML",
        lesson="Always delete prior XML and assert collected >= min_collected.",
        evidence=multiline_evidence,
        source="deterministic",
        snapshot_id=snap.snapshot_id,
        receipt_digest=receipt_digest,
        verdict_digest=_VERDICT_DIGEST,
        status=LessonStatus.ACTIVE,
    )
    assert validate_experience_lesson(lesson) == ()

    unscored_cost = RunCostProvenance(
        run_id="run-unscored-01",
        verdict_digest=_VERDICT_DIGEST,
        new_usd=0.0,
        replayed_usd=0.42,
        cache_hit=True,
        eval_state=EvalState.UNSCORED,
        score=None,
    )
    assert validate_cost_provenance(unscored_cost) == ()

    coerced_cost = RunCostProvenance(
        run_id="run-bad-coerce",
        verdict_digest=_VERDICT_DIGEST,
        new_usd=0.0,
        replayed_usd=0.0,
        cache_hit=False,
        eval_state=EvalState.UNSCORED,
        score=0.0,
    )
    assert any(
        v.code is HarnessViolationCode.INVALID_COST_PROVENANCE
        for v in validate_cost_provenance(coerced_cost)
    )

    paid_cost = RunCostProvenance(
        run_id="run-paid",
        verdict_digest=_VERDICT_DIGEST,
        new_usd=0.01,
        replayed_usd=0.0,
        cache_hit=False,
        eval_state=EvalState.SCORED,
        score=1.0,
    )
    assert any(
        v.code is HarnessViolationCode.COST_CAP_EXCEEDED
        for v in validate_cost_provenance(paid_cost)
    )

    ledger = tmp_path / "v3_ledger.jsonl"
    append_harness_snapshot(
        ledger,
        snap,
        verdict_digest=_VERDICT_DIGEST,
        timestamp_utc="2026-12-15T00:00:00Z",
        scan_secrets=False,
    )
    append_evidence_receipt(
        ledger,
        receipt,
        timestamp_utc="2026-12-15T00:00:01Z",
        scan_secrets=False,
    )
    append_experience_lesson(
        ledger,
        lesson,
        timestamp_utc="2026-12-15T00:00:02Z",
        scan_secrets=False,
    )
    append_cost_provenance(
        ledger,
        unscored_cost,
        timestamp_utc="2026-12-15T00:00:03Z",
        scan_secrets=False,
    )

    loaded_lessons = list(
        stream_experience_lessons(ledger, verdict_digest=_VERDICT_DIGEST)
    )
    assert len(loaded_lessons) == 1
    assert loaded_lessons[0].evidence == multiline_evidence
    assert loaded_lessons[0].verdict_digest == _VERDICT_DIGEST

    loaded_costs = list(stream_cost_provenance(ledger, verdict_digest=_VERDICT_DIGEST))
    assert len(loaded_costs) == 1
    assert loaded_costs[0].eval_state is EvalState.UNSCORED
    assert loaded_costs[0].score is None
    assert loaded_costs[0].replayed_usd == 0.42

    loaded_receipts = list(
        stream_evidence_receipts(ledger, verdict_digest=_VERDICT_DIGEST)
    )
    assert len(loaded_receipts) == 1
    assert loaded_receipts[0].schema_version == HARNESS_SCHEMA_VERSION


def test_grader_leak_rejected_in_lesson() -> None:
    with pytest.raises(ValueError, match="Grader verdict leak"):
        assert_no_grader_verdicts("Leaked <grader_verdict>95</grader_verdict>")

    bad_lesson = ExperienceLesson(
        lesson_id="les-leak",
        domain="eval_gate",
        cue="cue",
        lesson="Contains RUBRIC_SCORE=95 marker",
        evidence="ev",
        source="human",
        snapshot_id="snap-1",
        receipt_digest="d",
        verdict_digest=_VERDICT_DIGEST,
        status=LessonStatus.ACTIVE,
    )
    violations = validate_experience_lesson(bad_lesson)
    assert any(v.code is HarnessViolationCode.GRADER_LEAK for v in violations)
