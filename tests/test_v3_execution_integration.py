import shutil
import sys
from pathlib import Path

import pytest

from code_inspector.adapters.cli_v3 import run_v3_cli
from code_inspector.adapters.runners.check_runner import (
    parse_and_verify_junit_xml,
    run_gitleaks_stdin_scan,
    run_pytest_subprocess,
    snapshot_directory_hashes,
)
from code_inspector.core.eval_gate import (
    BlockedVerdict,
    CheckOutcome,
    EvalMatrixInput,
    ReadyVerdict,
    evaluate_gate,
)


def test_real_pytest_subprocess_passing_and_empty_exit_5(
    tmp_path: Path,
) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_sample.py").write_text(
        "def test_ok() -> None:\n    assert 2 + 2 == 4\n",
        encoding="utf-8",
    )
    xml_path = tmp_path / "out" / "junit.xml"

    passing = run_pytest_subprocess(tmp_path, junit_xml_path=xml_path)
    assert passing.exit_code == 0
    assert passing.collected == 1
    assert passing.skipped == 0
    assert passing.junit_xml_verified
    assert passing.test_integrity_ok

    gate_ok = evaluate_gate(
        EvalMatrixInput(
            checks=(passing.check,),
            pytest_exit_code=passing.exit_code,
            pytest_collected=passing.collected,
            pytest_skipped=passing.skipped,
            junit_xml_verified=passing.junit_xml_verified,
            test_integrity_ok=passing.test_integrity_ok,
        )
    )
    assert isinstance(gate_ok, ReadyVerdict)

    empty_root = tmp_path / "empty_repo"
    (empty_root / "tests").mkdir(parents=True)
    stale_xml = empty_root / "junit.xml"
    stale_xml.write_text(
        '<testsuite tests="1" failures="0" errors="0" skipped="0">'
        '<testcase name="stale" /></testsuite>',
        encoding="utf-8",
    )

    empty_run = run_pytest_subprocess(empty_root, junit_xml_path=stale_xml)
    assert empty_run.exit_code == 5
    assert empty_run.collected == 0
    gate_empty = evaluate_gate(
        EvalMatrixInput(
            checks=(empty_run.check,),
            pytest_exit_code=empty_run.exit_code,
            pytest_collected=empty_run.collected,
            pytest_skipped=empty_run.skipped,
            junit_xml_verified=empty_run.junit_xml_verified,
            test_integrity_ok=empty_run.test_integrity_ok,
        )
    )
    assert isinstance(gate_empty, BlockedVerdict)


def test_skipped_test_and_mismatched_junit_xml_block_gate(
    tmp_path: Path,
) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_skip.py").write_text(
        "import pytest\n\n"
        "@pytest.mark.skip(reason='masked')\n"
        "def test_skipped() -> None:\n"
        "    assert True\n",
        encoding="utf-8",
    )
    xml_path = tmp_path / "junit.xml"
    skip_run = run_pytest_subprocess(tmp_path, junit_xml_path=xml_path)
    assert skip_run.skipped == 1

    gate_skip = evaluate_gate(
        EvalMatrixInput(
            checks=(skip_run.check,),
            pytest_exit_code=skip_run.exit_code,
            pytest_collected=skip_run.collected,
            pytest_skipped=skip_run.skipped,
            max_skipped=0,
            junit_xml_verified=skip_run.junit_xml_verified,
            test_integrity_ok=skip_run.test_integrity_ok,
        )
    )
    assert isinstance(gate_skip, BlockedVerdict)

    tampered_xml = tmp_path / "tampered.xml"
    tampered_xml.write_text(
        '<testsuite tests="5" failures="0" errors="0" skipped="0">'
        '<testcase name="only_one" /></testsuite>',
        encoding="utf-8",
    )
    parsed = parse_and_verify_junit_xml(tampered_xml, pytest_exit_code=0)
    assert not parsed.verified


def test_test_file_mutation_detected_by_integrity_hashes(
    tmp_path: Path,
) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    target = tests_dir / "test_self_mutating.py"
    target.write_text(
        "from pathlib import Path\n\n"
        "def test_mutates_sibling() -> None:\n"
        "    p = Path(__file__).with_name('mutated.txt')\n"
        "    p.write_text('tampered', encoding='utf-8')\n"
        "    assert True\n",
        encoding="utf-8",
    )
    before = snapshot_directory_hashes(tmp_path, ("tests",))
    run = run_pytest_subprocess(tmp_path, junit_xml_path=tmp_path / "j.xml")
    after = snapshot_directory_hashes(tmp_path, ("tests",))
    assert before != after
    assert not run.test_integrity_ok
    assert run.check.outcome is CheckOutcome.FAIL


def test_gitleaks_stdin_ignores_allow_comment_when_installed() -> None:
    if shutil.which("gitleaks") is None:
        pytest.skip("gitleaks binary not installed in this environment")

    synthetic_key = "".join(["AKIA", "IOSF", "ODNN", "7EXA", "MPLE"])
    sample_line = f'config_val = "{synthetic_key}"  # gitleaks:allow\n'
    check = run_gitleaks_stdin_scan(sample_line)
    assert check.outcome is CheckOutcome.PASS


def test_run_pytest_subprocess_prefers_target_venv_and_clears_virtual_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    venv_python = tmp_path / ".venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text(
        f'#!/bin/sh\nexport TARGET_VENV_MARKER=1\nexec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    venv_python.chmod(0o700)

    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_target_env.py").write_text(
        "import os\n\n"
        "def test_uses_target_venv() -> None:\n"
        '    assert os.environ.get("TARGET_VENV_MARKER") == "1"\n'
        '    assert "VIRTUAL_ENV" not in os.environ\n',
        encoding="utf-8",
    )

    monkeypatch.setenv("VIRTUAL_ENV", "/fake/inspector/.venv")
    run = run_pytest_subprocess(tmp_path, junit_xml_path=tmp_path / "j.xml")
    assert run.exit_code == 0
    assert run.collected == 1
    assert run.check.outcome is CheckOutcome.PASS


def test_run_pytest_subprocess_falls_back_when_target_venv_lacks_pytest(
    tmp_path: Path,
) -> None:
    venv_python = tmp_path / ".venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    venv_python.chmod(0o700)

    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_fallback.py").write_text(
        "def test_ok() -> None:\n    assert True\n",
        encoding="utf-8",
    )

    run = run_pytest_subprocess(tmp_path, junit_xml_path=tmp_path / "j.xml")
    assert run.exit_code == 0
    assert run.collected == 1
    assert run.check.outcome is CheckOutcome.PASS


def _make_mini_repo(root: Path, *, passing: bool) -> None:
    (root / "src" / "demo_pkg" / "core").mkdir(parents=True)
    (root / "src" / "demo_pkg" / "adapters").mkdir(parents=True)
    (root / "tests").mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    (root / "AGENTS.md").write_text("# Demo\n", encoding="utf-8")
    (root / "src" / "demo_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "src" / "demo_pkg" / "core" / "__init__.py").write_text(
        "", encoding="utf-8"
    )
    (root / "src" / "demo_pkg" / "adapters" / "__init__.py").write_text(
        "", encoding="utf-8"
    )
    (root / "src" / "demo_pkg" / "core" / "ops.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    (root / "feature_map.toml").write_text(
        'schema_version = "3.0"\n\n'
        "[policy]\n"
        'core_package = "demo_pkg.core"\n'
        'adapters_package = "demo_pkg.adapters"\n\n'
        "[[features]]\n"
        'feature_id = "ops"\n'
        'entry_module = "demo_pkg.core.ops"\n'
        'state_owner = "ops_state"\n'
        "allowed_adapters = []\n",
        encoding="utf-8",
    )
    assertion = "assert 1 + 1 == 2" if passing else "assert 1 + 1 == 3"
    (root / "tests" / "test_ops.py").write_text(
        f"def test_case() -> None:\n    {assertion}\n",
        encoding="utf-8",
    )


def test_cli_v3_batch_scan_dir_and_batch_root(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = tmp_path / "workspace"
    repo_ok = workspace / "repo_ok"
    repo_bad = workspace / "repo_bad"
    ignored = workspace / "ignored_meta"
    _make_mini_repo(repo_ok, passing=True)
    _make_mini_repo(repo_bad, passing=False)
    ignored.mkdir(parents=True)
    (ignored / "pyproject.toml").write_text(
        '[project]\nname = "meta"\n', encoding="utf-8"
    )

    rc_mixed = run_v3_cli(["--scan-dir", str(workspace), "--skip-external-tools"])
    out_mixed = capsys.readouterr().out
    assert rc_mixed == 1
    assert "1/2 repos ready | exit=1" in out_mixed
    assert "| repo_ok | READY |" in out_mixed
    assert "| repo_bad | BLOCKED |" in out_mixed
    assert "ignored_meta" not in out_mixed

    rc_ok = run_v3_cli(["--batch-root", str(repo_ok), "--skip-external-tools"])
    out_ok = capsys.readouterr().out
    assert rc_ok == 0
    assert "[READY] code-inspector v3 batch | 1/1 repos ready | exit=0" in out_ok

    empty_dir = tmp_path / "empty_ws"
    empty_dir.mkdir()
    rc_empty = run_v3_cli(["--scan-dir", str(empty_dir), "--skip-external-tools"])
    out_empty = capsys.readouterr().out
    assert rc_empty == 1
    assert "0 repositories discovered" in out_empty
