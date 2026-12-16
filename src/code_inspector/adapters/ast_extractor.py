import ast
import io
import os
import re
import tokenize
import tomllib
from pathlib import Path

from code_inspector.core.ast_guard import (
    CallRecord,
    ExtractionIssue,
    FeatureEntryIR,
    FeatureMapIR,
    GlobalStateRecord,
    ImportRecord,
    ModuleIR,
    RepoSnapshot,
    SuppressionAllowlistEntry,
    SuppressionComment,
)

EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "dist",
        "node_modules",
    }
)

_SUPPRESSION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("noqa", re.compile(r"#\s*noqa\b", re.IGNORECASE)),
    ("ruff: ignore", re.compile(r"#\s*ruff:\s*ignore\b", re.IGNORECASE)),
    ("type: ignore", re.compile(r"#\s*type:\s*ignore\b", re.IGNORECASE)),
)


def _is_type_checking_guard(test: ast.expr) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return bool(
        isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
        and test.value.id == "typing"
    )


def _mutable_container_kind(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.List | ast.ListComp):
        return "list"
    if isinstance(expr, ast.Dict | ast.DictComp):
        return "dict"
    if isinstance(expr, ast.Set | ast.SetComp):
        return "set"
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id in ("list", "dict", "set")
    ):
        return expr.func.id
    return None


def _resolve_relative_module(
    current_module: str,
    is_package_init: bool,
    module: str | None,
    level: int,
) -> str:
    if level == 0:
        return module or ""
    parts = current_module.split(".")
    base = parts if is_package_init else parts[:-1]
    drop = level - 1
    prefix = base[: len(base) - drop] if drop < len(base) else []
    if module:
        return ".".join([*prefix, module])
    return ".".join(prefix)


class _ModuleAstCollector(ast.NodeVisitor):
    def __init__(self, module_name: str, is_package_init: bool) -> None:
        self._module_name = module_name
        self._is_package_init = is_package_init
        self._type_checking_depth = 0
        self.imports: list[ImportRecord] = []
        self.calls: list[CallRecord] = []
        self.mutable_globals: list[GlobalStateRecord] = []

    def visit_If(self, node: ast.If) -> None:
        is_tc = _is_type_checking_guard(node.test)
        self.visit(node.test)
        if is_tc:
            self._type_checking_depth += 1
        for stmt in node.body:
            self.visit(stmt)
        if is_tc:
            self._type_checking_depth -= 1
        for stmt in node.orelse:
            self.visit(stmt)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.imports.append(
                ImportRecord(
                    module=alias.name,
                    imported_name=None,
                    line=node.lineno,
                    in_type_checking=self._type_checking_depth > 0,
                )
            )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        resolved = _resolve_relative_module(
            self._module_name,
            self._is_package_init,
            node.module,
            node.level,
        )
        for alias in node.names:
            self.imports.append(
                ImportRecord(
                    module=resolved,
                    imported_name=alias.name,
                    line=node.lineno,
                    in_type_checking=self._type_checking_depth > 0,
                )
            )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name):
            self.calls.append(CallRecord(callee=node.func.id, line=node.lineno))
        self.generic_visit(node)

    def collect_top_level_globals(self, tree: ast.Module) -> None:
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                kind = _mutable_container_kind(stmt.value)
                if kind is None:
                    continue
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        self.mutable_globals.append(
                            GlobalStateRecord(
                                name=target.id,
                                container_kind=kind,
                                line=stmt.lineno,
                            )
                        )
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                kind = _mutable_container_kind(stmt.value)
                if kind is not None and isinstance(stmt.target, ast.Name):
                    self.mutable_globals.append(
                        GlobalStateRecord(
                            name=stmt.target.id,
                            container_kind=kind,
                            line=stmt.lineno,
                        )
                    )


def _extract_suppressions(
    source: str,
) -> tuple[SuppressionComment, ...]:
    comments: list[SuppressionComment] = []
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    for tok in tokens:
        if tok.type != tokenize.COMMENT:
            continue
        for kind, pattern in _SUPPRESSION_PATTERNS:
            if pattern.search(tok.string) is not None:
                comments.append(
                    SuppressionComment(
                        kind=kind,
                        raw_text=tok.string.strip(),
                        line=tok.start[0],
                    )
                )
    return tuple(comments)


def _module_name_from_src_rel(rel_posix: str) -> tuple[str, bool]:
    trimmed = rel_posix.removeprefix("src/").removesuffix(".py")
    if trimmed.endswith("/__init__"):
        return trimmed.removesuffix("/__init__").replace("/", "."), True
    return trimmed.replace("/", "."), False


def _load_feature_map(
    manifest_path: Path,
) -> tuple[FeatureMapIR | None, list[ExtractionIssue]]:
    if not manifest_path.exists():
        return None, []

    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
        raw_data = tomllib.loads(raw_text)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        return None, [
            ExtractionIssue(
                rel_path="feature_map.toml",
                error_type=type(exc).__name__,
                message=str(exc),
            )
        ]

    schema_version = raw_data.get("schema_version")
    policy_obj = raw_data.get("policy")
    raw_features = raw_data.get("features")
    if (
        not isinstance(schema_version, str)
        or not isinstance(policy_obj, dict)
        or not isinstance(raw_features, list)
    ):
        return None, [
            ExtractionIssue(
                rel_path="feature_map.toml",
                error_type="FeatureMapSchemaError",
                message=(
                    "feature_map.toml requires schema_version (str), "
                    "[policy] table, and [[features]] list."
                ),
            )
        ]

    core_pkg = policy_obj.get("core_package")
    adapters_pkg = policy_obj.get("adapters_package")
    if not isinstance(core_pkg, str) or not isinstance(adapters_pkg, str):
        return None, [
            ExtractionIssue(
                rel_path="feature_map.toml",
                error_type="FeatureMapSchemaError",
                message=("[policy] requires core_package and adapters_package."),
            )
        ]

    features: list[FeatureEntryIR] = []
    for idx, item in enumerate(raw_features):
        if not isinstance(item, dict):
            return None, [
                ExtractionIssue(
                    rel_path="feature_map.toml",
                    error_type="FeatureMapSchemaError",
                    message=f"features[{idx}] must be a table.",
                )
            ]
        fid = item.get("feature_id")
        entry_mod = item.get("entry_module")
        owner = item.get("state_owner")
        raw_adapters = item.get("allowed_adapters", [])
        if (
            not isinstance(fid, str)
            or not isinstance(entry_mod, str)
            or not isinstance(owner, str)
            or not isinstance(raw_adapters, list)
            or not all(isinstance(a, str) for a in raw_adapters)
        ):
            return None, [
                ExtractionIssue(
                    rel_path="feature_map.toml",
                    error_type="FeatureMapSchemaError",
                    message=f"Invalid fields in features[{idx}].",
                )
            ]
        features.append(
            FeatureEntryIR(
                feature_id=fid,
                entry_module=entry_mod,
                state_owner=owner,
                allowed_adapters=tuple(raw_adapters),
            )
        )

    raw_allow = raw_data.get("allowed_suppressions", [])
    allowlist: list[SuppressionAllowlistEntry] = []
    if isinstance(raw_allow, list):
        for idx, item in enumerate(raw_allow):
            if not isinstance(item, dict):
                return None, [
                    ExtractionIssue(
                        rel_path="feature_map.toml",
                        error_type="FeatureMapSchemaError",
                        message=f"allowed_suppressions[{idx}] must be a table.",
                    )
                ]
            mod = item.get("module_name")
            kind = item.get("kind")
            reason = item.get("reason")
            if (
                not isinstance(mod, str)
                or not isinstance(kind, str)
                or not isinstance(reason, str)
            ):
                return None, [
                    ExtractionIssue(
                        rel_path="feature_map.toml",
                        error_type="FeatureMapSchemaError",
                        message=(f"Invalid fields in allowed_suppressions[{idx}]."),
                    )
                ]
            allowlist.append(
                SuppressionAllowlistEntry(
                    module_name=mod,
                    kind=kind,
                    reason=reason,
                )
            )

    return (
        FeatureMapIR(
            schema_version=schema_version,
            core_package=core_pkg,
            adapters_package=adapters_pkg,
            features=tuple(features),
            allowed_suppressions=tuple(allowlist),
        ),
        [],
    )


def extract_repo_snapshot(
    repo_root: Path,
    *,
    src_subdir: str = "src",
    manifest_name: str = "feature_map.toml",
) -> RepoSnapshot:
    resolved_root = repo_root.resolve()
    src_dir = resolved_root / src_subdir
    issues: list[ExtractionIssue] = []
    modules: list[ModuleIR] = []

    feature_map, manifest_issues = _load_feature_map(resolved_root / manifest_name)
    issues.extend(manifest_issues)

    if not src_dir.exists() or not src_dir.is_dir():
        issues.append(
            ExtractionIssue(
                rel_path=src_subdir,
                error_type="MissingSourceDir",
                message=f"Source directory not found: {src_dir}",
            )
        )
        return RepoSnapshot(
            modules=(),
            feature_map=feature_map,
            extraction_issues=tuple(issues),
        )

    for dirpath, dirnames, filenames in os.walk(src_dir, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS)
        current_dir = Path(dirpath)
        for filename in sorted(filenames):
            if not filename.endswith(".py"):
                continue
            file_path = current_dir / filename
            rel_posix = file_path.relative_to(resolved_root).as_posix()
            if file_path.is_symlink():
                issues.append(
                    ExtractionIssue(
                        rel_path=rel_posix,
                        error_type="SymlinkError",
                        message="Symlink Python source file is prohibited.",
                    )
                )
                continue

            try:
                source = file_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                issues.append(
                    ExtractionIssue(
                        rel_path=rel_posix,
                        error_type=type(exc).__name__,
                        message=str(exc),
                    )
                )
                continue

            try:
                tree = ast.parse(source, filename=rel_posix)
                suppressions = _extract_suppressions(source)
            except SyntaxError as exc:
                issues.append(
                    ExtractionIssue(
                        rel_path=rel_posix,
                        error_type="SyntaxError",
                        message=exc.msg,
                        line=exc.lineno,
                    )
                )
                continue
            except tokenize.TokenError as exc:
                issues.append(
                    ExtractionIssue(
                        rel_path=rel_posix,
                        error_type="TokenError",
                        message=str(exc),
                    )
                )
                continue

            module_name, is_pkg_init = _module_name_from_src_rel(rel_posix)
            collector = _ModuleAstCollector(module_name, is_pkg_init)
            collector.visit(tree)
            collector.collect_top_level_globals(tree)

            modules.append(
                ModuleIR(
                    module_name=module_name,
                    rel_path=rel_posix,
                    imports=tuple(collector.imports),
                    calls=tuple(collector.calls),
                    mutable_globals=tuple(collector.mutable_globals),
                    suppressions=suppressions,
                )
            )

    return RepoSnapshot(
        modules=tuple(sorted(modules, key=lambda m: m.module_name)),
        feature_map=feature_map,
        extraction_issues=tuple(issues),
    )
