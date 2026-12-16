from pathlib import Path

from code_inspector.adapters.ast_extractor import extract_repo_snapshot
from code_inspector.core.ast_guard import (
    FeatureEntryIR,
    FeatureMapIR,
    GuardRuleCode,
    GuardStatus,
    ImportRecord,
    ModuleIR,
    RepoSnapshot,
    evaluate_repo_guard,
)


def _write_clean_fixture_repo(repo_root: Path) -> None:
    core_dir = repo_root / "src" / "code_inspector" / "core"
    adapters_dir = repo_root / "src" / "code_inspector" / "adapters"
    core_dir.mkdir(parents=True, exist_ok=True)
    adapters_dir.mkdir(parents=True, exist_ok=True)

    (repo_root / "src" / "code_inspector" / "__init__.py").write_text(
        "",
        encoding="utf-8",
    )
    (core_dir / "__init__.py").write_text("", encoding="utf-8")
    (adapters_dir / "__init__.py").write_text("", encoding="utf-8")

    (core_dir / "sample.py").write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True, slots=True)\n"
        "class Sample:\n"
        "    value: int\n",
        encoding="utf-8",
    )
    (adapters_dir / "sample_io.py").write_text(
        "from pathlib import Path\n\n"
        "def load_path(p: Path) -> str:\n"
        "    return p.as_posix()\n",
        encoding="utf-8",
    )
    (repo_root / "feature_map.toml").write_text(
        'schema_version = "3.0"\n\n'
        "[policy]\n"
        'core_package = "code_inspector.core"\n'
        'adapters_package = "code_inspector.adapters"\n\n'
        "[[features]]\n"
        'feature_id = "sample"\n'
        'entry_module = "code_inspector.core.sample"\n'
        'state_owner = "sample_state"\n'
        'allowed_adapters = ["code_inspector.adapters.sample_io"]\n',
        encoding="utf-8",
    )


def test_clean_fixture_repo_passes_ast_guard(tmp_path: Path) -> None:
    _write_clean_fixture_repo(tmp_path)
    snapshot = extract_repo_snapshot(tmp_path)
    verdict = evaluate_repo_guard(snapshot)
    assert verdict.status is GuardStatus.PASS
    assert verdict.violations == ()


def test_core_purity_and_suppression_failures(tmp_path: Path) -> None:
    _write_clean_fixture_repo(tmp_path)
    bad_core = tmp_path / "src" / "code_inspector" / "core" / "sample.py"
    bad_core.write_text(
        "from typing import TYPE_CHECKING\n"
        "import os\n\n"
        "if TYPE_CHECKING:\n"
        "    from code_inspector.adapters import sample_io\n\n"
        "MUTABLE_CACHE: dict[str, int] = {}\n\n"
        "def bad() -> None:\n"
        "    print('impure')  # no" + "qa: T201\n"
        "    _ = open('x.txt', encoding='utf-8')\n",
        encoding="utf-8",
    )

    snapshot = extract_repo_snapshot(tmp_path)
    verdict = evaluate_repo_guard(snapshot)
    assert verdict.status is GuardStatus.FAIL

    codes = {v.rule_id for v in verdict.violations}
    assert GuardRuleCode.CORE_FORBIDDEN_IMPORT in codes
    assert GuardRuleCode.CORE_ADAPTER_IMPORT in codes
    assert GuardRuleCode.CORE_FORBIDDEN_BUILTIN in codes
    assert GuardRuleCode.CORE_MUTABLE_GLOBAL in codes
    assert GuardRuleCode.UNAPPROVED_SUPPRESSION in codes


def test_syntax_error_and_missing_feature_map_force_blocked(
    tmp_path: Path,
) -> None:
    _write_clean_fixture_repo(tmp_path)
    (tmp_path / "feature_map.toml").unlink()

    missing_map_snap = extract_repo_snapshot(tmp_path)
    missing_verdict = evaluate_repo_guard(missing_map_snap)
    assert missing_verdict.status is GuardStatus.BLOCKED
    assert missing_verdict.violations[0].rule_id is GuardRuleCode.FEATURE_MAP_MISSING

    _write_clean_fixture_repo(tmp_path)
    broken = tmp_path / "src" / "code_inspector" / "core" / "sample.py"
    broken.write_text("def broken(:\n    pass\n", encoding="utf-8")

    syntax_snap = extract_repo_snapshot(tmp_path)
    syntax_verdict = evaluate_repo_guard(syntax_snap)
    assert syntax_verdict.status is GuardStatus.BLOCKED
    assert syntax_verdict.violations[0].rule_id is GuardRuleCode.EXTRACTION_BLOCKED


def test_feature_map_duplicate_owner_and_unmapped_module() -> None:
    snapshot = RepoSnapshot(
        modules=(
            ModuleIR(
                module_name="code_inspector.core.alpha",
                rel_path="src/code_inspector/core/alpha.py",
                imports=(),
                calls=(),
                mutable_globals=(),
                suppressions=(),
            ),
            ModuleIR(
                module_name="code_inspector.core.beta",
                rel_path="src/code_inspector/core/beta.py",
                imports=(),
                calls=(),
                mutable_globals=(),
                suppressions=(),
            ),
            ModuleIR(
                module_name="code_inspector.core.unmapped",
                rel_path="src/code_inspector/core/unmapped.py",
                imports=(
                    ImportRecord(
                        module="dataclasses",
                        imported_name="dataclass",
                        line=1,
                        in_type_checking=False,
                    ),
                ),
                calls=(),
                mutable_globals=(),
                suppressions=(),
            ),
        ),
        feature_map=FeatureMapIR(
            schema_version="3.0",
            core_package="code_inspector.core",
            adapters_package="code_inspector.adapters",
            features=(
                FeatureEntryIR(
                    feature_id="alpha",
                    entry_module="code_inspector.core.alpha",
                    state_owner="shared_owner",
                    allowed_adapters=(),
                ),
                FeatureEntryIR(
                    feature_id="beta",
                    entry_module="code_inspector.core.beta",
                    state_owner="shared_owner",
                    allowed_adapters=(),
                ),
            ),
        ),
    )

    verdict = evaluate_repo_guard(snapshot)
    assert verdict.status is GuardStatus.FAIL
    codes = {v.rule_id for v in verdict.violations}
    assert GuardRuleCode.FEATURE_DUPLICATE_OWNER in codes
    assert GuardRuleCode.FEATURE_UNMAPPED_MODULE in codes
