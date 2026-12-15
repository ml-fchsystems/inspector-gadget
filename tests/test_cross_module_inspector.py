import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import pytest

from code_inspector.adapters.inspector_io import (
    adapt_effectiveness_report,
    adapt_efficiency_report,
    append_audit_jsonl,
    verify_audit_jsonl,
    write_verdict_json,
)
from code_inspector.core.cross_module_inspector import (
    EffectivenessReportProtocol,
    EfficiencyReportProtocol,
    InspectionContext,
    InspectorThresholds,
    ReliabilityReportProtocol,
    Verdict,
    ViolationCode,
    ViolationSeverity,
    canonicalize_jcs,
    inspect_cross_module,
    serialize_verdict_payload,
)
from code_inspector.core.effectiveness import (
    ActualValidRow,
    FixtureId,
    GoldenFixture,
    GoldenValidRow,
    PipelineOutput,
    RowId,
    evaluate_effectiveness,
)
from code_inspector.core.efficiency import EfficiencyInput, evaluate_efficiency
from code_inspector.core.reliability import (
    ReliabilityReport,
    evaluate_batch_reliability,
)

_DIGEST_RE = re.compile(r"^jcs-sha256-v1:[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class _EffStub:
    ok: bool
    violations: tuple[str, ...]
    budget_utilization_ratio: float
    throughput_ratio: float


@dataclass(frozen=True, slots=True)
class _EfxStub:
    ok: bool
    violations: tuple[str, ...]
    precision: float
    recall: float
    golden_match_score: float


def test_tc01_nominal_healthy_baseline() -> None:
    verdict = inspect_cross_module(
        reliability=ReliabilityReport(ok=True, violations=(), quarantined_count=5),
        efficiency=_EffStub(
            ok=True,
            violations=(),
            budget_utilization_ratio=0.72,
            throughput_ratio=1.04,
        ),
        effectiveness=_EfxStub(
            ok=True,
            violations=(),
            precision=0.96,
            recall=0.94,
            golden_match_score=0.95,
        ),
        context=InspectionContext(run_id="run-001", total_records=1000),
    )
    assert verdict.verdict is Verdict.PASS
    assert verdict.passed is True
    assert verdict.hard_fail_triggered is False
    assert verdict.violations == ()
    assert verdict.conflicts == ()
    assert verdict.diagnostic_score == 0.97825
    assert _DIGEST_RE.match(verdict.input_digest)
    assert _DIGEST_RE.match(verdict.verdict_digest)


def test_tc02_quarantine_masked_efficiency_gaming() -> None:
    verdict = inspect_cross_module(
        reliability=ReliabilityReport(
            ok=True, violations=(), quarantined_count=50
        ),
        efficiency=_EffStub(
            ok=True,
            violations=(),
            budget_utilization_ratio=0.78,
            throughput_ratio=0.96,
        ),
        effectiveness=_EfxStub(
            ok=True,
            violations=(),
            precision=0.94,
            recall=0.88,
            golden_match_score=0.88,
        ),
        context=InspectionContext(run_id="run-002", total_records=1000),
    )
    assert verdict.verdict is Verdict.FAIL
    assert verdict.passed is False
    assert verdict.hard_fail_triggered is True
    assert verdict.diagnostic_score == 0.9375
    assert [(v.code, v.severity) for v in verdict.violations] == [
        (ViolationCode.QUARANTINE_RATE_WARN, ViolationSeverity.WARN),
        (ViolationCode.UPSTREAM_EFFECTIVENESS_VIOLATIONS, ViolationSeverity.WARN),
    ]
    assert [(c.code, c.severity) for c in verdict.conflicts] == [
        (ViolationCode.QUARANTINE_MASKED_EFFICIENCY, ViolationSeverity.FAIL),
    ]


def test_tc03_budget_surplus_early_exit_and_pr_skew() -> None:
    verdict = inspect_cross_module(
        reliability=ReliabilityReport(
            ok=True, violations=(), quarantined_count=10
        ),
        efficiency=_EffStub(
            ok=True,
            violations=(),
            budget_utilization_ratio=0.45,
            throughput_ratio=0.92,
        ),
        effectiveness=_EfxStub(
            ok=True,
            violations=(),
            precision=0.98,
            recall=0.82,
            golden_match_score=0.87,
        ),
        context=InspectionContext(run_id="run-003", total_records=1000),
    )
    assert verdict.verdict is Verdict.WARN
    assert verdict.passed is True
    assert verdict.hard_fail_triggered is False
    assert verdict.diagnostic_score == 0.9425
    assert [(v.code, v.severity) for v in verdict.violations] == [
        (ViolationCode.UPSTREAM_EFFECTIVENESS_VIOLATIONS, ViolationSeverity.WARN),
    ]
    assert [(c.code, c.severity) for c in verdict.conflicts] == [
        (
            ViolationCode.BUDGET_SURPLUS_QUALITY_COLLAPSE,
            ViolationSeverity.WARN,
        ),
        (
            ViolationCode.PRECISION_RECALL_SKEW_CONFLICT,
            ViolationSeverity.WARN,
        ),
    ]


def test_tc04_upstream_reliability_hard_fail_missing_denominator() -> None:
    verdict = inspect_cross_module(
        reliability=ReliabilityReport(
            ok=False,
            violations=("schema_checksum_mismatch",),
            quarantined_count=15,
        ),
        efficiency=_EffStub(
            ok=True,
            violations=(),
            budget_utilization_ratio=0.60,
            throughput_ratio=1.00,
        ),
        effectiveness=_EfxStub(
            ok=True,
            violations=(),
            precision=0.99,
            recall=0.99,
            golden_match_score=0.99,
        ),
        context=InspectionContext(run_id="run-004", total_records=None),
    )
    assert verdict.verdict is Verdict.FAIL
    assert verdict.passed is False
    assert verdict.hard_fail_triggered is True
    assert verdict.diagnostic_score == 0.77725
    assert verdict.normalized_inputs.quarantine_rate is None
    assert [(v.code, v.severity) for v in verdict.violations] == [
        (ViolationCode.UPSTREAM_RELIABILITY_FAIL, ViolationSeverity.FAIL),
        (ViolationCode.QUARANTINE_RATE_WARN, ViolationSeverity.WARN),
        (ViolationCode.QUARANTINE_WITHOUT_CONTEXT, ViolationSeverity.WARN),
    ]
    assert verdict.conflicts == ()


def test_tc05_domain_integrity_nan_and_count_overflow() -> None:
    verdict = inspect_cross_module(
        reliability=ReliabilityReport(
            ok=True, violations=(), quarantined_count=120
        ),
        efficiency=_EffStub(
            ok=True,
            violations=(),
            budget_utilization_ratio=0.50,
            throughput_ratio=1.00,
        ),
        effectiveness=_EfxStub(
            ok=True,
            violations=(),
            precision=float("nan"),
            recall=0.90,
            golden_match_score=0.90,
        ),
        context=InspectionContext(run_id="run-005", total_records=100),
    )
    assert verdict.verdict is Verdict.FAIL
    assert verdict.passed is False
    assert verdict.hard_fail_triggered is True
    assert verdict.diagnostic_score == 0.0
    assert verdict.normalized_inputs.quarantine_rate is None
    assert verdict.conflicts == ()
    assert [(v.code, v.severity) for v in verdict.violations] == [
        (ViolationCode.INVALID_METRIC_DOMAIN, ViolationSeverity.FAIL),
        (ViolationCode.INVALID_METRIC_DOMAIN, ViolationSeverity.FAIL),
    ]
    assert _DIGEST_RE.match(verdict.input_digest)
    assert _DIGEST_RE.match(verdict.verdict_digest)
    payload = serialize_verdict_payload(verdict)
    assert payload["normalized_inputs"]["precision"] == "NaN"


def test_efficiency_effectiveness_gaming_and_fail_conflict_branches() -> None:
    verdict = inspect_cross_module(
        reliability=ReliabilityReport(ok=True, violations=(), quarantined_count=0),
        efficiency=_EffStub(
            ok=True,
            violations=(),
            budget_utilization_ratio=0.40,
            throughput_ratio=1.05,
        ),
        effectiveness=_EfxStub(
            ok=True,
            violations=(),
            precision=0.99,
            recall=0.70,
            golden_match_score=0.75,
        ),
        context=InspectionContext(run_id="run-gaming", total_records=1000),
    )
    assert verdict.verdict is Verdict.FAIL
    assert [(c.code, c.severity) for c in verdict.conflicts] == [
        (ViolationCode.EFFICIENCY_EFFECTIVENESS_GAMING, ViolationSeverity.FAIL),
        (
            ViolationCode.BUDGET_SURPLUS_QUALITY_COLLAPSE,
            ViolationSeverity.FAIL,
        ),
        (
            ViolationCode.PRECISION_RECALL_SKEW_CONFLICT,
            ViolationSeverity.FAIL,
        ),
    ]


def test_rfc8785_jcs_numbers_utf16_key_order_and_rejections() -> None:
    vectors: tuple[tuple[float | int, bytes], ...] = (
        (0.0, b"0"),
        (-0.0, b"0"),
        (1e20, b"100000000000000000000"),
        (1e21, b"1e+21"),
        (1e-6, b"0.000001"),
        (1e-7, b"1e-7"),
        (1e30, b"1e+30"),
        (4.50, b"4.5"),
        (333333333.33333329, b"333333333.3333333"),
        (5e-324, b"5e-324"),
        (1.7976931348623157e308, b"1.7976931348623157e+308"),
        (9_007_199_254_740_991, b"9007199254740991"),
    )
    for num, expected in vectors:
        assert canonicalize_jcs(num) == expected

    # RFC 8785 Section 3.2.3 UTF-16 code-unit ordering: U+1F600 precedes U+E000
    mixed_keys = {
        "\uE000": "pua",
        "\U0001F600": "emoji",
        "\uFB33": "hebrew",
        "\u20AC": "euro",
        "1": "one",
        "\r": "cr",
    }
    raw = canonicalize_jcs(mixed_keys)
    assert raw == (
        '{"\\r":"cr","1":"one","\u20ac":"euro",'
        '"\U0001f600":"emoji","\ue000":"pua","\ufb33":"hebrew"}'
    ).encode("utf-8")
    assert canonicalize_jcs(json.loads(raw.decode("utf-8"))) == raw

    for bad in (
        b"raw",
        {1, 2},
        {1: "non-string-key"},
        float("nan"),
        float("inf"),
        9_007_199_254_740_992,
    ):
        with pytest.raises(ValueError):
            canonicalize_jcs(bad)


def test_end_to_end_real_modules_protocol_subtyping() -> None:
    rel = evaluate_batch_reliability(
        headers=["name", "email"],
        valid_rows=[["Alice", "a@example.com"], ["Bob", "b@example.com"]],
        quarantined=[],
    )
    eff_raw = evaluate_efficiency(
        EfficiencyInput(
            batch_id="e2e-001",
            total_rows=1_000,
            valid_rows=990,
            quarantined_rows=10,
            total_cells=2_000,
            raw_input_bytes=64_000,
            peak_object_bytes=1_000_000,
            operation_count=10_000,
            pass_count=1,
        )
    )
    eff = adapt_efficiency_report(eff_raw)
    efx_raw = evaluate_effectiveness(
        GoldenFixture(
            fixture_id=FixtureId("e2e"),
            expected_valid=(
                GoldenValidRow(RowId("r1"), {"name": "Alice"}),
                GoldenValidRow(RowId("r2"), {"name": "Bob"}),
            ),
            expected_quarantined=(),
        ),
        PipelineOutput(
            fixture_id=FixtureId("e2e"),
            actual_valid=(
                ActualValidRow(RowId("r1"), {"name": "Alice"}),
                ActualValidRow(RowId("r2"), {"name": "Bob"}),
            ),
            actual_quarantined=(),
        ),
    )
    efx = adapt_effectiveness_report(efx_raw)

    assert isinstance(rel, ReliabilityReportProtocol)
    assert isinstance(eff, EfficiencyReportProtocol)
    assert isinstance(efx, EffectivenessReportProtocol)

    verdict = inspect_cross_module(
        reliability=rel,
        efficiency=eff,
        effectiveness=efx,
        context=InspectionContext(run_id="e2e-run-001", total_records=2),
    )
    assert verdict.verdict is Verdict.PASS
    assert verdict.passed is True


def test_inspector_io_verdict_json_and_tamper_evident_audit_chain(
    tmp_path: Path,
) -> None:
    v1 = inspect_cross_module(
        reliability=ReliabilityReport(ok=True, violations=(), quarantined_count=5),
        efficiency=_EffStub(
            ok=True,
            violations=(),
            budget_utilization_ratio=0.72,
            throughput_ratio=1.04,
        ),
        effectiveness=_EfxStub(
            ok=True,
            violations=(),
            precision=0.96,
            recall=0.94,
            golden_match_score=0.95,
        ),
        context=InspectionContext(run_id="run-001", total_records=1000),
    )
    v2 = inspect_cross_module(
        reliability=ReliabilityReport(
            ok=True, violations=(), quarantined_count=120
        ),
        efficiency=_EffStub(
            ok=True,
            violations=(),
            budget_utilization_ratio=0.50,
            throughput_ratio=1.00,
        ),
        effectiveness=_EfxStub(
            ok=True,
            violations=(),
            precision=float("nan"),
            recall=0.90,
            golden_match_score=0.90,
        ),
        context=InspectionContext(run_id="run-005", total_records=100),
    )

    out_json = tmp_path / "verdicts" / "v2.json"
    digest = write_verdict_json(v2, out_json, pretty=True)
    assert _DIGEST_RE.match(digest)
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "1.0.0"
    assert loaded["normalized_inputs"]["precision"] == "NaN"

    ledger = tmp_path / "audit" / "ledger.jsonl"
    h0 = append_audit_jsonl(
        v1,
        ledger,
        event_id="0193f5a0-0000-7000-8000-000000000001",
        timestamp_utc="2026-12-15T09:00:00Z",
    )
    h1 = append_audit_jsonl(
        v2,
        ledger,
        event_id="0193f5a0-0000-7000-8000-000000000002",
        timestamp_utc="2026-12-15T09:05:00Z",
    )
    assert h0 != h1

    ok_result = verify_audit_jsonl(ledger, expected_head_hash=h1)
    assert ok_result.valid is True
    assert ok_result.event_count == 2
    assert ok_result.head_hash == h1

    wrong_anchor = verify_audit_jsonl(ledger, expected_head_hash="0" * 64)
    assert wrong_anchor.valid is False
    assert wrong_anchor.first_corrupt_seq == 1

    # Tamper with second entry payload and confirm detection
    lines = ledger.read_text(encoding="utf-8").splitlines()
    tampered_entry = json.loads(lines[1])
    tampered_entry["payload"]["run_id"] = "run-tampered"
    lines[1] = json.dumps(tampered_entry)
    ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tamper_result = verify_audit_jsonl(ledger)
    assert tamper_result.valid is False
    assert tamper_result.first_corrupt_seq == 1

    # Verify HMAC-SHA256 ledger mode
    hmac_ledger = tmp_path / "audit" / "hmac_ledger.jsonl"
    mac_key = bytes(range(32))
    hmac_head = append_audit_jsonl(
        v1,
        hmac_ledger,
        event_id="0193f5a0-0000-7000-8000-000000000003",
        timestamp_utc="2026-12-15T09:10:00Z",
        hmac_key=mac_key,
    )
    assert (
        verify_audit_jsonl(
            hmac_ledger, expected_head_hash=hmac_head, hmac_key=mac_key
        ).valid
        is True
    )
    assert (
        verify_audit_jsonl(
            hmac_ledger, hmac_key=bytes(reversed(range(32)))
        ).valid
        is False
    )


def test_count_overflow_context_validation_and_jcs_fuzz(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="run_id"):
        InspectionContext(run_id="   ")
    with pytest.raises(ValueError, match="policy_version"):
        InspectionContext(run_id="ok", policy_version="")

    overflow_verdict = inspect_cross_module(
        reliability=ReliabilityReport(
            ok=True, violations=(), quarantined_count=2**60
        ),
        efficiency=_EffStub(
            ok=True,
            violations=(),
            budget_utilization_ratio=float("inf"),
            throughput_ratio=1.0,
        ),
        effectiveness=_EfxStub(
            ok=True,
            violations=(),
            precision=0.95,
            recall=0.95,
            golden_match_score=0.95,
        ),
        context=InspectionContext(run_id="run-overflow", total_records=2**64),
    )
    assert overflow_verdict.verdict is Verdict.FAIL
    assert overflow_verdict.diagnostic_score == 0.0
    assert _DIGEST_RE.match(overflow_verdict.verdict_digest)
    assert all(
        v.code is ViolationCode.INVALID_METRIC_DOMAIN
        for v in overflow_verdict.violations
    )
    assert len(overflow_verdict.violations) == 3

    rng = random.Random(20261215)
    for _ in range(200):
        sample = {
            "a": rng.uniform(-1e12, 1e12),
            "😀": rng.randint(-10_000_000, 10_000_000),
            "": [0.0, -0.0, 1e-7, 1e21, rng.choice([True, False, None])],
            "nested": {"b": rng.uniform(-1e-5, 1e-5), "s": "line\n\t\"quote\""},
        }
        encoded = canonicalize_jcs(sample)
        assert canonicalize_jcs(json.loads(encoded.decode("utf-8"))) == encoded

    bad_ledger = tmp_path / "bool_seq.jsonl"
    bad_ledger.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "event_id": "0193f5a0-0000-7000-8000-000000000099",
                "timestamp_utc": "2026-12-15T10:00:00Z",
                "seq": False,
                "prev_hash": "0" * 64,
                "payload_sha256": "jcs-sha256-v1:" + ("0" * 64),
                "curr_hash": "0" * 64,
                "hash_alg": "jcs-sha256-v1",
                "payload": {},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    bool_res = verify_audit_jsonl(bad_ledger)
    assert bool_res.valid is False
    assert bool_res.first_corrupt_seq == 0


def test_remaining_violation_codes_thresholds_and_hostile_ledgers(
    tmp_path: Path,
) -> None:
    # XMI-REL-002 + XMI-EFF-002 (WARN)
    warn_verdict = inspect_cross_module(
        reliability=ReliabilityReport(
            ok=True, violations=("advisory_note",), quarantined_count=0
        ),
        efficiency=_EffStub(
            ok=True,
            violations=("soft_warn",),
            budget_utilization_ratio=0.88,
            throughput_ratio=0.92,
        ),
        effectiveness=_EfxStub(
            ok=True,
            violations=(),
            precision=0.95,
            recall=0.95,
            golden_match_score=0.95,
        ),
        context=InspectionContext(run_id="run-warn", total_records=1000),
    )
    assert warn_verdict.verdict is Verdict.WARN
    assert [v.code for v in warn_verdict.violations] == [
        ViolationCode.UPSTREAM_RELIABILITY_VIOLATIONS,
        ViolationCode.UPSTREAM_EFFICIENCY_VIOLATIONS,
    ]

    # XMI-QRN-102 + XMI-EFF-001 + XMI-EFX-001 (FAIL)
    fail_verdict = inspect_cross_module(
        reliability=ReliabilityReport(
            ok=True, violations=(), quarantined_count=150
        ),
        efficiency=_EffStub(
            ok=False,
            violations=("budget_breach",),
            budget_utilization_ratio=1.10,
            throughput_ratio=0.65,
        ),
        effectiveness=_EfxStub(
            ok=False,
            violations=("recall_drop",),
            precision=0.75,
            recall=0.75,
            golden_match_score=0.75,
        ),
        context=InspectionContext(run_id="run-fail", total_records=1000),
    )
    assert fail_verdict.verdict is Verdict.FAIL
    assert [v.code for v in fail_verdict.violations] == [
        ViolationCode.QUARANTINE_RATE_FAIL,
        ViolationCode.UPSTREAM_EFFICIENCY_FAIL,
        ViolationCode.UPSTREAM_EFFECTIVENESS_FAIL,
    ]

    # Threshold validation guards
    with pytest.raises(ValueError, match="sum to 1.0"):
        InspectorThresholds(weight_reliability=0.5, weight_efficiency=0.5)
    with pytest.raises(ValueError, match="max_quarantine_rate_warn"):
        InspectorThresholds(
            max_quarantine_rate_warn=0.20, max_quarantine_rate_fail=0.10
        )
    with pytest.raises(ValueError, match="min_precision_warn"):
        InspectorThresholds(min_precision_warn=float("nan"))

    # Hostile ledger with NaN token and oversized integer must return valid=False
    nan_ledger = tmp_path / "nan.jsonl"
    nan_ledger.write_text('{"seq": 0, "payload": {"x": NaN}}\n', encoding="utf-8")
    nan_res = verify_audit_jsonl(nan_ledger)
    assert nan_res.valid is False
    assert nan_res.first_corrupt_seq == 0

    big_int_ledger = tmp_path / "bigint.jsonl"
    big_int_ledger.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "event_id": "0193f5a0-0000-7000-8000-000000000088",
                "timestamp_utc": "2026-12-15T10:00:00Z",
                "seq": 0,
                "prev_hash": "0" * 64,
                "payload_sha256": "jcs-sha256-v1:" + ("0" * 64),
                "curr_hash": "0" * 64,
                "hash_alg": "jcs-sha256-v1",
                "payload": {"huge": 2**64},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    big_res = verify_audit_jsonl(big_int_ledger)
    assert big_res.valid is False
    assert big_res.first_corrupt_seq == 0
