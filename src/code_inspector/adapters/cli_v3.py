import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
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
    CheckOutcome,
    EvalCheck,
    EvalMatrixInput,
    evaluate_gate,
)
from code_inspector.core.harness_registry import (
    CODEX_HARNESS_POLICY,
    DEFAULT_HARNESS_POLICY,
    HarnessBudgetPolicy,
    evaluate_harness_snapshot,
)


@dataclass(frozen=True, slots=True)
class _RepoGateOutcome:
    repo_root: Path
    exit_code: int
    req_passed: int
    req_total: int
    summary_card: str


def _resolve_junit_path(
    repo_root: Path,
    junit_xml: Path,
    *,
    is_batch: bool,
) -> Path:
    if not junit_xml.is_absolute():
        return repo_root / junit_xml
    if not is_batch:
        return junit_xml
    return junit_xml.with_name(f"{junit_xml.stem}_{repo_root.name}{junit_xml.suffix}")


def _evaluate_repo(
    repo_root: Path,
    *,
    policy: HarnessBudgetPolicy,
    min_collected: int,
    max_skipped: int,
    junit_xml: Path,
    skip_external_tools: bool,
    is_batch: bool,
) -> _RepoGateOutcome:
    resolved_root = repo_root.resolve()
    junit_path = _resolve_junit_path(resolved_root, junit_xml, is_batch=is_batch)

    harness_snap = scan_harness_snapshot(
        resolved_root,
        snapshot_id=f"snap-{resolved_root.name}",
    )
    harness_eval = evaluate_harness_snapshot(harness_snap, policy=policy)

    repo_snap = extract_repo_snapshot(resolved_root)
    guard_verdict = evaluate_repo_guard(repo_snap)

    pytest_result = run_pytest_subprocess(
        resolved_root,
        junit_xml_path=junit_path,
    )

    checks: list[EvalCheck] = [
        harness_eval_to_check(harness_eval),
        guard_verdict_to_check(guard_verdict),
        pytest_result.check,
    ]

    if not skip_external_tools:
        checks.append(
            run_command_check(
                check_id=CheckId("ruff_check"),
                command=("uv", "run", "ruff", "check", "."),
                cwd=resolved_root,
                required=True,
                evidence_ref="uv run ruff check .",
            )
        )
        checks.append(
            run_command_check(
                check_id=CheckId("mypy_strict"),
                command=("uv", "run", "mypy", "--strict", "src", "tests"),
                cwd=resolved_root,
                required=True,
                evidence_ref="uv run mypy --strict src tests",
            )
        )
        checks.append(run_gitleaks_dir_scan(resolved_root))

    matrix = EvalMatrixInput(
        checks=tuple(checks),
        pytest_exit_code=pytest_result.exit_code,
        pytest_collected=pytest_result.collected,
        pytest_skipped=pytest_result.skipped,
        min_collected=min_collected,
        max_skipped=max_skipped,
        junit_xml_verified=pytest_result.junit_xml_verified,
        test_integrity_ok=pytest_result.test_integrity_ok,
    )
    gate_verdict = evaluate_gate(matrix)
    req_checks = [c for c in checks if c.required]
    req_passed = sum(1 for c in req_checks if c.outcome is CheckOutcome.PASS)
    return _RepoGateOutcome(
        repo_root=resolved_root,
        exit_code=gate_verdict.exit_code,
        req_passed=req_passed,
        req_total=len(req_checks),
        summary_card=render_summary_card(gate_verdict),
    )


def _discover_batch_repos(scan_dir: Path) -> list[Path]:
    resolved = scan_dir.resolve()
    if not resolved.is_dir():
        return []
    discovered: list[Path] = []
    for child in sorted(resolved.iterdir(), key=lambda p: p.name):
        if (
            child.is_dir()
            and (child / "pyproject.toml").is_file()
            and (child / "feature_map.toml").is_file()
        ):
            discovered.append(child.resolve())
    return discovered


def _render_batch_summary(
    outcomes: Sequence[_RepoGateOutcome],
    *,
    verbose: bool,
) -> tuple[str, int]:
    ready_count = sum(1 for item in outcomes if item.exit_code == 0)
    total = len(outcomes)
    all_ready = total > 0 and ready_count == total
    exit_code = 0 if all_ready else 1
    banner = "READY" if all_ready else "BLOCKED"
    lines = [
        f"[{banner}] code-inspector v3 batch | "
        f"{ready_count}/{total} repos ready | exit={exit_code}",
        "",
        "| Repo | Status | Req Passed | Exit |",
        "| --- | --- | --- | --- |",
    ]
    for item in outcomes:
        status = "READY" if item.exit_code == 0 else "BLOCKED"
        lines.append(
            f"| {item.repo_root.name} | {status} | "
            f"{item.req_passed}/{item.req_total} | {item.exit_code} |"
        )
    detail_items = [item for item in outcomes if verbose or item.exit_code != 0]
    for item in detail_items:
        lines.append("")
        lines.append(f"=== {item.repo_root.name} ({item.repo_root}) ===")
        lines.append(item.summary_card)
    return "\n".join(lines), exit_code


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
        "--batch-root",
        type=Path,
        action="append",
        default=[],
        help="Repository root to include in multi-repo batch mode (repeatable).",
    )
    parser.add_argument(
        "--scan-dir",
        type=Path,
        default=None,
        help=(
            "Parent directory to auto-discover repos containing "
            "pyproject.toml and feature_map.toml."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="In batch mode, print full summary cards for passing repos too.",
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

    policy = CODEX_HARNESS_POLICY if args.profile == "codex" else DEFAULT_HARNESS_POLICY
    is_batch = bool(args.batch_root or args.scan_dir is not None)

    if not is_batch:
        outcome = _evaluate_repo(
            args.repo_root,
            policy=policy,
            min_collected=args.min_collected,
            max_skipped=args.max_skipped,
            junit_xml=args.junit_xml,
            skip_external_tools=args.skip_external_tools,
            is_batch=False,
        )
        sys.stdout.write(f"{outcome.summary_card}\n")
        return outcome.exit_code

    targets: list[Path] = []
    if args.scan_dir is not None:
        targets.extend(_discover_batch_repos(args.scan_dir))
    for root in args.batch_root:
        targets.append(root.resolve())
    unique_targets = list(dict.fromkeys(targets))

    if not unique_targets:
        sys.stdout.write(
            "[BLOCKED] code-inspector v3 batch | 0 repositories discovered | exit=1\n"
        )
        return 1

    outcomes = [
        _evaluate_repo(
            repo,
            policy=policy,
            min_collected=args.min_collected,
            max_skipped=args.max_skipped,
            junit_xml=args.junit_xml,
            skip_external_tools=args.skip_external_tools,
            is_batch=True,
        )
        for repo in unique_targets
    ]
    report, exit_code = _render_batch_summary(outcomes, verbose=args.verbose)
    sys.stdout.write(f"{report}\n")
    return exit_code


def main() -> None:
    raise SystemExit(run_v3_cli())


if __name__ == "__main__":
    main()
