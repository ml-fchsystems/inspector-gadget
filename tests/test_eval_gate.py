from code_inspector.adapters.renderers.summary_card import (
    MAX_CARD_WIDTH,
    render_summary_card,
)
from code_inspector.core.eval_gate import (
    BlockedVerdict,
    CheckId,
    CheckOutcome,
    EvalCheck,
    EvalMatrixInput,
    ReadyVerdict,
    evaluate_gate,
)


def _passing_checks() -> tuple[EvalCheck, ...]:
    return (
        EvalCheck(
            check_id=CheckId("ruff_check"),
            outcome=CheckOutcome.PASS,
            required=True,
            detail="ok",
            evidence_ref="ruff",
        ),
        EvalCheck(
            check_id=CheckId("ast_guard"),
            outcome=CheckOutcome.PASS,
            required=True,
            detail="PASS (7 modules, 0 violations)",
            evidence_ref="feature_map.toml",
        ),
        EvalCheck(
            check_id=CheckId("pytest"),
            outcome=CheckOutcome.PASS,
            required=True,
            detail="collected=24 skipped=0 failures=0 errors=0",
            evidence_ref="v3_junit.xml",
        ),
    )


def test_ready_verdict_and_80_col_sorted_summary_card() -> None:
    verdict = evaluate_gate(
        EvalMatrixInput(
            checks=_passing_checks(),
            pytest_exit_code=0,
            pytest_collected=24,
            pytest_skipped=0,
            min_collected=1,
            max_skipped=0,
            junit_xml_verified=True,
            test_integrity_ok=True,
        )
    )
    assert isinstance(verdict, ReadyVerdict)
    assert verdict.exit_code == 0

    card = render_summary_card(verdict)
    lines = card.splitlines()
    assert lines[0].startswith("[READY] code-inspector v3")
    assert "Blocking Failures:" not in card
    assert all(len(line) <= MAX_CARD_WIDTH for line in lines)
    assert "\x1b[" not in card

    check_rows = [
        line for line in lines if line.startswith("| ") and "---" not in line
    ][1:]
    ids = [row.split("|")[1].strip() for row in check_rows]
    assert ids == sorted(ids)


def test_seeded_mutations_all_produce_blocked_verdict() -> None:
    base_checks = _passing_checks()
    mutations = [
        EvalMatrixInput(
            checks=(),
            pytest_exit_code=0,
            pytest_collected=10,
            pytest_skipped=0,
        ),
        EvalMatrixInput(
            checks=base_checks,
            pytest_exit_code=5,
            pytest_collected=0,
            pytest_skipped=0,
        ),
        EvalMatrixInput(
            checks=base_checks,
            pytest_exit_code=0,
            pytest_collected=10,
            pytest_skipped=1,
            max_skipped=0,
        ),
        EvalMatrixInput(
            checks=base_checks,
            pytest_exit_code=0,
            pytest_collected=10,
            pytest_skipped=0,
            junit_xml_verified=False,
        ),
        EvalMatrixInput(
            checks=base_checks,
            pytest_exit_code=0,
            pytest_collected=10,
            pytest_skipped=0,
            test_integrity_ok=False,
        ),
        EvalMatrixInput(
            checks=(
                *base_checks,
                EvalCheck(
                    check_id=CheckId("gitleaks_dir"),
                    outcome=CheckOutcome.FAIL,
                    required=True,
                    detail="leak detected in fixtures",
                    evidence_ref="gitleaks",
                ),
            ),
            pytest_exit_code=0,
            pytest_collected=10,
            pytest_skipped=0,
        ),
    ]

    for matrix in mutations:
        verdict = evaluate_gate(matrix)
        assert isinstance(verdict, BlockedVerdict)
        assert verdict.exit_code == 1
        card = render_summary_card(verdict)
        assert card.startswith("[BLOCKED] code-inspector v3")
        assert "Blocking Failures:" in card
        assert all(len(line) <= MAX_CARD_WIDTH for line in card.splitlines())
