import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from code_inspector.adapters.ast_extractor import extract_repo_snapshot
from code_inspector.adapters.harness_io import scan_harness_snapshot
from code_inspector.adapters.renderers.summary_card import render_summary_card
from code_inspector.adapters.runners.check_runner import (
    guard_verdict_to_check,
    harness_eval_to_check,
    run_command_check,
    run_gitleaks_dir_scan,
    run_pytest_subprocess,
)
from code_inspector.core.ast_guard import evaluate_repo_guard
from code_inspector.core.eval_gate import (
    CheckId,
    EvalCheck,
    EvalMatrixInput,
    evaluate_gate,
)
from code_inspector.core.harness_registry import (
    CODEX_HARNESS_POLICY,
    DEFAULT_HARNESS_POLICY,
    evaluate_harness_snapshot,
)


def run_v3_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="code-inspector-v3",
        description="Deterministic V3 verification gate for code-inspector.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Path to the repository root on WSL2 ext4.",
    )
    parser.add_argument(
        "--profile",
        choices=("default", "codex"),
        default="default",
        help="Always-on C1-C4 harness character/byte budget profile.",
    )
    parser.add_argument(
        "--min-collected",
        type=int,
        default=1,
        help="Minimum number of collected pytest tests required.",
    )
    parser.add_argument(
        "--max-skipped",
        type=int,
        default=0,
        help="Maximum allowed skipped pytest tests.",
    )
    parser.add_argument(
        "--junit-xml",
        type=Path,
        default=Path(".pytest_cache/v3_junit.xml"),
        help="Path to write fresh JUnit XML report.",
    )
    parser.add_argument(
        "--skip-external-tools",
        action="store_true",
        help=(
            "Skip ruff, mypy, and gitleaks subprocess checks "
            "(local AST/harness/pytest only)."
        ),
    )
    args = parser.parse_args(argv)

    repo_root: Path = args.repo_root.resolve()
    junit_path: Path = (
        args.junit_xml if args.junit_xml.is_absolute() else (repo_root / args.junit_xml)
    )

    policy = CODEX_HARNESS_POLICY if args.profile == "codex" else DEFAULT_HARNESS_POLICY
    harness_snap = scan_harness_snapshot(
        repo_root,
        snapshot_id=f"snap-{repo_root.name}",
    )
    harness_eval = evaluate_harness_snapshot(harness_snap, policy=policy)

    repo_snap = extract_repo_snapshot(repo_root)
    guard_verdict = evaluate_repo_guard(repo_snap)

    pytest_result = run_pytest_subprocess(
        repo_root,
        junit_xml_path=junit_path,
    )

    checks: list[EvalCheck] = [
        harness_eval_to_check(harness_eval),
        guard_verdict_to_check(guard_verdict),
        pytest_result.check,
    ]

    if not args.skip_external_tools:
        checks.append(
            run_command_check(
                check_id=CheckId("ruff_check"),
                command=("uv", "run", "ruff", "check", "."),
                cwd=repo_root,
                required=True,
                evidence_ref="uv run ruff check .",
            )
        )
        checks.append(
            run_command_check(
                check_id=CheckId("mypy_strict"),
                command=("uv", "run", "mypy", "--strict", "src", "tests"),
                cwd=repo_root,
                required=True,
                evidence_ref="uv run mypy --strict src tests",
            )
        )
        checks.append(run_gitleaks_dir_scan(repo_root))

    matrix = EvalMatrixInput(
        checks=tuple(checks),
        pytest_exit_code=pytest_result.exit_code,
        pytest_collected=pytest_result.collected,
        pytest_skipped=pytest_result.skipped,
        min_collected=args.min_collected,
        max_skipped=args.max_skipped,
        junit_xml_verified=pytest_result.junit_xml_verified,
        test_integrity_ok=pytest_result.test_integrity_ok,
    )
    gate_verdict = evaluate_gate(matrix)
    sys.stdout.write(f"{render_summary_card(gate_verdict)}\n")
    return gate_verdict.exit_code


def main() -> None:
    raise SystemExit(run_v3_cli())


if __name__ == "__main__":
    main()
