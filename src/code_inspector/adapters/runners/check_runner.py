import hashlib
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from code_inspector.core.ast_guard import GuardStatus, GuardVerdict
from code_inspector.core.effectiveness import SuiteRegressionReport
from code_inspector.core.eval_gate import CheckId, CheckOutcome, EvalCheck
from code_inspector.core.harness_registry import HarnessEvaluation

EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
    }
)


@runtime_checkable
class CrossModuleVerdictProtocol(Protocol):
    @property
    def passed(self) -> bool: ...
    @property
    def verdict_digest(self) -> str: ...
    @property
    def diagnostic_score(self) -> float: ...


@dataclass(frozen=True, slots=True)
class JUnitSummary:
    verified: bool
    collected: int
    skipped: int
    failures: int
    errors: int
    detail: str


@dataclass(frozen=True, slots=True)
class PytestRunResult:
    check: EvalCheck
    exit_code: int
    collected: int
    skipped: int
    junit_xml_verified: bool
    test_integrity_ok: bool


def snapshot_directory_hashes(
    repo_root: Path,
    relative_dirs: tuple[str, ...],
) -> tuple[tuple[str, str], ...]:
    resolved_root = repo_root.resolve()
    hashes: list[tuple[str, str]] = []
    for rel_dir in relative_dirs:
        target_dir = resolved_root / rel_dir
        if not target_dir.exists() or not target_dir.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(
            target_dir,
            followlinks=False,
        ):
            dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS)
            current = Path(dirpath)
            for name in sorted(filenames):
                full_path = current / name
                if full_path.is_symlink():
                    continue
                rel_posix = full_path.relative_to(resolved_root).as_posix()
                digest = hashlib.sha256(full_path.read_bytes()).hexdigest()
                hashes.append((rel_posix, digest))
    return tuple(sorted(hashes))


def parse_and_verify_junit_xml(
    xml_path: Path,
    *,
    pytest_exit_code: int,
) -> JUnitSummary:
    if not xml_path.exists() or not xml_path.is_file():
        return JUnitSummary(
            verified=False,
            collected=0,
            skipped=0,
            failures=0,
            errors=0,
            detail=f"Missing JUnit XML report: {xml_path.name}",
        )

    try:
        root = ET.parse(xml_path).getroot()
    except (ET.ParseError, OSError) as exc:
        return JUnitSummary(
            verified=False,
            collected=0,
            skipped=0,
            failures=0,
            errors=0,
            detail=f"Unparseable JUnit XML: {exc}",
        )

    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    if not suites:
        return JUnitSummary(
            verified=False,
            collected=0,
            skipped=0,
            failures=0,
            errors=0,
            detail="JUnit XML contains no <testsuite> elements.",
        )

    declared_tests = 0
    declared_skipped = 0
    declared_failures = 0
    declared_errors = 0
    counted_cases = 0
    counted_skipped = 0
    counted_failures = 0
    counted_errors = 0

    for suite in suites:
        try:
            declared_tests += int(suite.attrib.get("tests", "0"))
            declared_skipped += int(suite.attrib.get("skipped", "0"))
            declared_failures += int(suite.attrib.get("failures", "0"))
            declared_errors += int(suite.attrib.get("errors", "0"))
        except ValueError:
            return JUnitSummary(
                verified=False,
                collected=0,
                skipped=0,
                failures=0,
                errors=0,
                detail="Non-integer attributes in JUnit <testsuite>.",
            )

        for testcase in suite.findall("testcase"):
            counted_cases += 1
            if testcase.find("skipped") is not None:
                counted_skipped += 1
            if testcase.find("failure") is not None:
                counted_failures += 1
            if testcase.find("error") is not None:
                counted_errors += 1

    counts_match = (
        declared_tests == counted_cases
        and declared_skipped == counted_skipped
        and declared_failures == counted_failures
        and declared_errors == counted_errors
    )
    if not counts_match:
        return JUnitSummary(
            verified=False,
            collected=counted_cases,
            skipped=counted_skipped,
            failures=counted_failures,
            errors=counted_errors,
            detail=(
                "JUnit <testsuite> attributes diverge from <testcase> nodes "
                f"(declared tests={declared_tests}, nodes={counted_cases})."
            ),
        )

    if pytest_exit_code == 0 and (counted_failures > 0 or counted_errors > 0):
        return JUnitSummary(
            verified=False,
            collected=counted_cases,
            skipped=counted_skipped,
            failures=counted_failures,
            errors=counted_errors,
            detail="JUnit XML reports failures/errors despite exit code 0.",
        )

    return JUnitSummary(
        verified=True,
        collected=counted_cases,
        skipped=counted_skipped,
        failures=counted_failures,
        errors=counted_errors,
        detail=(
            f"collected={counted_cases} skipped={counted_skipped} "
            f"failures={counted_failures} errors={counted_errors}"
        ),
    )


def _python_has_pytest(candidate: Path) -> bool:
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)
    try:
        probe = subprocess.run(
            [str(candidate), "-c", "import pytest"],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=10,
        )
    except OSError, subprocess.SubprocessError:
        return False
    return probe.returncode == 0


def _resolve_target_python(
    resolved_root: Path,
    python_executable: str | None,
) -> str:
    if python_executable is not None:
        return python_executable
    for candidate in (
        resolved_root / ".venv" / "bin" / "python",
        resolved_root / ".venv" / "Scripts" / "python.exe",
    ):
        if candidate.is_file() and _python_has_pytest(candidate):
            return str(candidate)
    return sys.executable


def run_pytest_subprocess(
    repo_root: Path,
    *,
    junit_xml_path: Path,
    pytest_args: tuple[str, ...] = ("-q",),
    integrity_dirs: tuple[str, ...] = ("tests",),
    python_executable: str | None = None,
) -> PytestRunResult:
    resolved_root = repo_root.resolve()
    if junit_xml_path.exists():
        junit_xml_path.unlink()
    junit_xml_path.parent.mkdir(parents=True, exist_ok=True)

    before_hashes = snapshot_directory_hashes(resolved_root, integrity_dirs)
    exe = _resolve_target_python(resolved_root, python_executable)
    cmd = [
        exe,
        "-m",
        "pytest",
        f"--junitxml={junit_xml_path}",
        *pytest_args,
    ]
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)
    env["NO_COLOR"] = "1"

    try:
        completed = subprocess.run(
            cmd,
            cwd=resolved_root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        exit_code = completed.returncode
    except OSError as exc:
        return PytestRunResult(
            check=EvalCheck(
                check_id=CheckId("pytest"),
                outcome=CheckOutcome.ERROR,
                required=True,
                detail=f"Failed to invoke pytest subprocess: {exc}",
                evidence_ref=junit_xml_path.name,
            ),
            exit_code=3,
            collected=0,
            skipped=0,
            junit_xml_verified=False,
            test_integrity_ok=False,
        )

    after_hashes = snapshot_directory_hashes(resolved_root, integrity_dirs)
    integrity_ok = before_hashes == after_hashes
    summary = parse_and_verify_junit_xml(
        junit_xml_path,
        pytest_exit_code=exit_code,
    )

    if exit_code == 0 and summary.verified and summary.collected > 0 and integrity_ok:
        outcome = CheckOutcome.PASS
    elif exit_code in (2, 3, 4):
        outcome = CheckOutcome.ERROR
    else:
        outcome = CheckOutcome.FAIL

    detail = summary.detail
    if exit_code != 0:
        detail = f"exit={exit_code}; {detail}"
    if not integrity_ok:
        detail = f"test_integrity_drift; {detail}"

    return PytestRunResult(
        check=EvalCheck(
            check_id=CheckId("pytest"),
            outcome=outcome,
            required=True,
            detail=detail,
            evidence_ref=junit_xml_path.name,
        ),
        exit_code=exit_code,
        collected=summary.collected,
        skipped=summary.skipped,
        junit_xml_verified=summary.verified,
        test_integrity_ok=integrity_ok,
    )


def run_command_check(
    *,
    check_id: CheckId,
    command: tuple[str, ...],
    cwd: Path,
    required: bool = True,
    evidence_ref: str = "",
) -> EvalCheck:
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)
    env["NO_COLOR"] = "1"
    try:
        completed = subprocess.run(
            list(command),
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    except OSError as exc:
        return EvalCheck(
            check_id=check_id,
            outcome=CheckOutcome.ERROR,
            required=required,
            detail=f"Command failed to launch: {exc}",
            evidence_ref=evidence_ref or command[0],
        )

    if completed.returncode == 0:
        return EvalCheck(
            check_id=check_id,
            outcome=CheckOutcome.PASS,
            required=required,
            detail="ok",
            evidence_ref=evidence_ref or " ".join(command),
        )

    first_line = (
        completed.stdout.strip() or completed.stderr.strip() or "non-zero exit"
    ).splitlines()[0]
    return EvalCheck(
        check_id=check_id,
        outcome=CheckOutcome.FAIL,
        required=required,
        detail=f"exit={completed.returncode}: {first_line[:120]}",
        evidence_ref=evidence_ref or " ".join(command),
    )


def run_gitleaks_stdin_scan(
    payload_text: str,
    *,
    gitleaks_bin: str = "gitleaks",
) -> EvalCheck:
    try:
        completed = subprocess.run(
            [gitleaks_bin, "stdin", "--ignore-gitleaks-allow"],
            input=payload_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    except OSError as exc:
        return EvalCheck(
            check_id=CheckId("gitleaks_stdin"),
            outcome=CheckOutcome.ERROR,
            required=True,
            detail=f"gitleaks unavailable: {exc}",
            evidence_ref="gitleaks stdin --ignore-gitleaks-allow",
        )

    if completed.returncode == 0:
        return EvalCheck(
            check_id=CheckId("gitleaks_stdin"),
            outcome=CheckOutcome.PASS,
            required=True,
            detail="no leaks detected",
            evidence_ref="gitleaks stdin --ignore-gitleaks-allow",
        )
    return EvalCheck(
        check_id=CheckId("gitleaks_stdin"),
        outcome=CheckOutcome.FAIL,
        required=True,
        detail=f"leak detected (exit={completed.returncode})",
        evidence_ref="gitleaks stdin --ignore-gitleaks-allow",
    )


def run_gitleaks_dir_scan(
    target_dir: Path,
    *,
    gitleaks_bin: str = "gitleaks",
) -> EvalCheck:
    return run_command_check(
        check_id=CheckId("gitleaks_dir"),
        command=(
            gitleaks_bin,
            "dir",
            str(target_dir),
            "--ignore-gitleaks-allow",
        ),
        cwd=target_dir,
        required=True,
        evidence_ref="gitleaks dir --ignore-gitleaks-allow",
    )


def cross_module_verdict_to_check(
    verdict: CrossModuleVerdictProtocol,
) -> EvalCheck:
    outcome = CheckOutcome.PASS if verdict.passed else CheckOutcome.FAIL
    return EvalCheck(
        check_id=CheckId("cross_module_inspector"),
        outcome=outcome,
        required=True,
        detail=f"score={verdict.diagnostic_score:.4f}",
        evidence_ref=verdict.verdict_digest,
    )


def guard_verdict_to_check(verdict: GuardVerdict) -> EvalCheck:
    if verdict.status is GuardStatus.PASS:
        outcome = CheckOutcome.PASS
    elif verdict.status is GuardStatus.BLOCKED:
        outcome = CheckOutcome.ERROR
    else:
        outcome = CheckOutcome.FAIL
    return EvalCheck(
        check_id=CheckId("ast_guard"),
        outcome=outcome,
        required=True,
        detail=(
            f"{verdict.status.value} "
            f"({verdict.checked_modules} modules, "
            f"{len(verdict.violations)} violations)"
        ),
        evidence_ref="feature_map.toml",
    )


def harness_eval_to_check(evaluation: HarnessEvaluation) -> EvalCheck:
    if evaluation.status == "PASS":
        outcome = CheckOutcome.PASS
    elif evaluation.status == "BLOCKED":
        outcome = CheckOutcome.ERROR
    else:
        outcome = CheckOutcome.FAIL
    snap = evaluation.snapshot
    return EvalCheck(
        check_id=CheckId("harness_registry"),
        outcome=outcome,
        required=True,
        detail=(
            f"{evaluation.status} "
            f"(C1-C4 {snap.always_on_chars}ch/{snap.always_on_bytes}B)"
        ),
        evidence_ref=snap.tree_digest,
    )


def golden_suite_to_check(report: SuiteRegressionReport) -> EvalCheck:
    outcome = CheckOutcome.PASS if report.passed else CheckOutcome.FAIL
    return EvalCheck(
        check_id=CheckId("golden_fixtures"),
        outcome=outcome,
        required=True,
        detail=(
            f"{report.passed_fixtures}/{report.total_fixtures} passed "
            f"(rate={report.regression_pass_rate})"
        ),
        evidence_ref="golden_fixtures",
    )
