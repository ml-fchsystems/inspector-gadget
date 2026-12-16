from dataclasses import dataclass
from enum import StrEnum

DEFAULT_BANNED_CORE_MODULES: frozenset[str] = frozenset(
    {
        "ctypes",
        "datetime",
        "importlib",
        "os",
        "pathlib",
        "random",
        "socket",
        "subprocess",
        "sys",
        "time",
        "tracemalloc",
        "unittest.mock",
    }
)

DEFAULT_BANNED_CORE_BUILTINS: frozenset[str] = frozenset(
    {
        "__import__",
        "compile",
        "eval",
        "exec",
        "input",
        "open",
        "print",
    }
)

DEFAULT_MUTABLE_GLOBAL_KINDS: frozenset[str] = frozenset(
    {
        "dict",
        "list",
        "set",
    }
)


class GuardStatus(StrEnum):
    PASS = "PASS"  # noqa: S105
    FAIL = "FAIL"
    BLOCKED = "BLOCKED"


class GuardRuleCode(StrEnum):
    EXTRACTION_BLOCKED = "V3-00-BLOCKED"
    CORE_FORBIDDEN_IMPORT = "V3-01-IMPORT"
    CORE_ADAPTER_IMPORT = "V3-01-ADAPTER"
    CORE_FORBIDDEN_BUILTIN = "V3-01-BUILTIN"
    CORE_MUTABLE_GLOBAL = "V3-01-MUTABLE-GLOBAL"
    UNAPPROVED_SUPPRESSION = "V3-02-SUPPRESSION"
    FEATURE_MAP_MISSING = "V3-03-MISSING-MAP"
    FEATURE_ENTRY_MISSING = "V3-03-MISSING-ENTRY"
    FEATURE_DUPLICATE_OWNER = "V3-03-DUPLICATE-OWNER"
    FEATURE_UNMAPPED_MODULE = "V3-03-UNMAPPED-MODULE"


@dataclass(frozen=True, slots=True)
class ExtractionIssue:
    rel_path: str
    error_type: str
    message: str
    line: int | None = None


@dataclass(frozen=True, slots=True)
class ImportRecord:
    module: str
    imported_name: str | None
    line: int
    in_type_checking: bool


@dataclass(frozen=True, slots=True)
class CallRecord:
    callee: str
    line: int


@dataclass(frozen=True, slots=True)
class GlobalStateRecord:
    name: str
    container_kind: str
    line: int


@dataclass(frozen=True, slots=True)
class SuppressionComment:
    kind: str
    raw_text: str
    line: int


@dataclass(frozen=True, slots=True)
class ModuleIR:
    module_name: str
    rel_path: str
    imports: tuple[ImportRecord, ...]
    calls: tuple[CallRecord, ...]
    mutable_globals: tuple[GlobalStateRecord, ...]
    suppressions: tuple[SuppressionComment, ...]


@dataclass(frozen=True, slots=True)
class FeatureEntryIR:
    feature_id: str
    entry_module: str
    state_owner: str
    allowed_adapters: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SuppressionAllowlistEntry:
    module_name: str
    kind: str
    reason: str


@dataclass(frozen=True, slots=True)
class FeatureMapIR:
    schema_version: str
    core_package: str
    adapters_package: str
    features: tuple[FeatureEntryIR, ...]
    allowed_suppressions: tuple[SuppressionAllowlistEntry, ...] = ()


@dataclass(frozen=True, slots=True)
class RepoSnapshot:
    modules: tuple[ModuleIR, ...]
    feature_map: FeatureMapIR | None
    extraction_issues: tuple[ExtractionIssue, ...] = ()


@dataclass(frozen=True, slots=True)
class AstPolicySpec:
    core_package: str = "code_inspector.core"
    adapters_package: str = "code_inspector.adapters"
    banned_core_modules: frozenset[str] = DEFAULT_BANNED_CORE_MODULES
    banned_core_builtins: frozenset[str] = DEFAULT_BANNED_CORE_BUILTINS
    mutable_global_kinds: frozenset[str] = DEFAULT_MUTABLE_GLOBAL_KINDS
    require_feature_map: bool = True


DEFAULT_AST_POLICY = AstPolicySpec()


@dataclass(frozen=True, slots=True)
class GuardViolation:
    rule_id: GuardRuleCode
    module_name: str
    rel_path: str
    line: int | None
    message: str
    remediation: str


@dataclass(frozen=True, slots=True)
class GuardVerdict:
    status: GuardStatus
    violations: tuple[GuardViolation, ...]
    checked_modules: int


def _is_under_package(module_name: str, package_prefix: str) -> bool:
    return module_name == package_prefix or module_name.startswith(f"{package_prefix}.")


def _matches_banned_module(
    imported_module: str,
    banned_modules: frozenset[str],
) -> str | None:
    for banned in sorted(banned_modules):
        if imported_module == banned or imported_module.startswith(f"{banned}."):
            return banned
    return None


def _evaluate_core_module(
    module: ModuleIR,
    policy: AstPolicySpec,
    allowlist: frozenset[tuple[str, str]],
) -> list[GuardViolation]:
    violations: list[GuardViolation] = []

    for imp in module.imports:
        if _is_under_package(imp.module, policy.adapters_package):
            tc_note = " (even inside if TYPE_CHECKING:)" if imp.in_type_checking else ""
            violations.append(
                GuardViolation(
                    rule_id=GuardRuleCode.CORE_ADAPTER_IMPORT,
                    module_name=module.module_name,
                    rel_path=module.rel_path,
                    line=imp.line,
                    message=(f"core/ module imports adapter '{imp.module}'{tc_note}."),
                    remediation=(
                        "Invert dependency with a typing.Protocol in core/ and "
                        "pass the implementation from adapters/."
                    ),
                )
            )
            continue

        matched_ban = _matches_banned_module(
            imp.module,
            policy.banned_core_modules,
        )
        if matched_ban is not None:
            violations.append(
                GuardViolation(
                    rule_id=GuardRuleCode.CORE_FORBIDDEN_IMPORT,
                    module_name=module.module_name,
                    rel_path=module.rel_path,
                    line=imp.line,
                    message=(
                        f"core/ module imports forbidden module "
                        f"'{imp.module}' (banned: {matched_ban})."
                    ),
                    remediation=(
                        f"Move '{matched_ban}' usage into "
                        f"'{policy.adapters_package}' and pass immutable data "
                        "into core/."
                    ),
                )
            )

    for call in module.calls:
        if call.callee in policy.banned_core_builtins:
            violations.append(
                GuardViolation(
                    rule_id=GuardRuleCode.CORE_FORBIDDEN_BUILTIN,
                    module_name=module.module_name,
                    rel_path=module.rel_path,
                    line=call.line,
                    message=(f"core/ module calls impure builtin '{call.callee}()'."),
                    remediation=(
                        "Return structured data from core/ and perform I/O or "
                        f"rendering in '{policy.adapters_package}'."
                    ),
                )
            )

    for global_state in module.mutable_globals:
        if global_state.container_kind in policy.mutable_global_kinds:
            violations.append(
                GuardViolation(
                    rule_id=GuardRuleCode.CORE_MUTABLE_GLOBAL,
                    module_name=module.module_name,
                    rel_path=module.rel_path,
                    line=global_state.line,
                    message=(
                        f"Mutable module-level {global_state.container_kind} "
                        f"'{global_state.name}' violates single-state purity."
                    ),
                    remediation=(
                        "Replace with tuple, frozenset, MappingProxyType, or "
                        "pass state explicitly as function arguments."
                    ),
                )
            )

    for comment in module.suppressions:
        if (module.module_name, comment.kind) not in allowlist:
            violations.append(
                GuardViolation(
                    rule_id=GuardRuleCode.UNAPPROVED_SUPPRESSION,
                    module_name=module.module_name,
                    rel_path=module.rel_path,
                    line=comment.line,
                    message=(
                        f"Unapproved inline suppression '{comment.kind}' "
                        f"({comment.raw_text})."
                    ),
                    remediation=(
                        "Fix the underlying lint/type issue or register an "
                        "explicit exception in feature_map.toml."
                    ),
                )
            )

    return violations


def _evaluate_feature_map(
    snapshot: RepoSnapshot,
    feature_map: FeatureMapIR,
    policy: AstPolicySpec,
) -> list[GuardViolation]:
    violations: list[GuardViolation] = []
    module_names = {m.module_name for m in snapshot.modules}
    seen_owners: dict[str, str] = {}
    mapped_core_modules: set[str] = set()

    for entry in feature_map.features:
        if entry.entry_module not in module_names:
            violations.append(
                GuardViolation(
                    rule_id=GuardRuleCode.FEATURE_ENTRY_MISSING,
                    module_name=entry.entry_module,
                    rel_path="feature_map.toml",
                    line=None,
                    message=(
                        f"Feature '{entry.feature_id}' references missing "
                        f"entry module '{entry.entry_module}'."
                    ),
                    remediation=("Create the entry module or update feature_map.toml."),
                )
            )
        mapped_core_modules.add(entry.entry_module)

        prior_feature = seen_owners.get(entry.state_owner)
        if prior_feature is not None:
            violations.append(
                GuardViolation(
                    rule_id=GuardRuleCode.FEATURE_DUPLICATE_OWNER,
                    module_name=entry.entry_module,
                    rel_path="feature_map.toml",
                    line=None,
                    message=(
                        f"State owner '{entry.state_owner}' is claimed by both "
                        f"'{prior_feature}' and '{entry.feature_id}'."
                    ),
                    remediation=("Assign one unique state_owner per durable value."),
                )
            )
        else:
            seen_owners[entry.state_owner] = entry.feature_id

        for adapter_mod in entry.allowed_adapters:
            if adapter_mod not in module_names:
                violations.append(
                    GuardViolation(
                        rule_id=GuardRuleCode.FEATURE_ENTRY_MISSING,
                        module_name=adapter_mod,
                        rel_path="feature_map.toml",
                        line=None,
                        message=(
                            f"Feature '{entry.feature_id}' references missing "
                            f"adapter module '{adapter_mod}'."
                        ),
                        remediation=(
                            "Create the adapter module or remove stale "
                            "reference in feature_map.toml."
                        ),
                    )
                )

    for module in snapshot.modules:
        if (
            _is_under_package(module.module_name, policy.core_package)
            and module.module_name != policy.core_package
            and not module.rel_path.endswith("/__init__.py")
            and module.module_name not in mapped_core_modules
        ):
            violations.append(
                GuardViolation(
                    rule_id=GuardRuleCode.FEATURE_UNMAPPED_MODULE,
                    module_name=module.module_name,
                    rel_path=module.rel_path,
                    line=None,
                    message=(
                        f"Core module '{module.module_name}' is not declared "
                        "in feature_map.toml."
                    ),
                    remediation=(
                        "Register this module with an explicit feature_id and "
                        "unique state_owner in feature_map.toml."
                    ),
                )
            )

    return violations


def evaluate_repo_guard(
    snapshot: RepoSnapshot,
    policy: AstPolicySpec = DEFAULT_AST_POLICY,
) -> GuardVerdict:
    if snapshot.extraction_issues:
        blocked_violations = tuple(
            GuardViolation(
                rule_id=GuardRuleCode.EXTRACTION_BLOCKED,
                module_name="<extraction>",
                rel_path=issue.rel_path,
                line=issue.line,
                message=f"{issue.error_type}: {issue.message}",
                remediation=(
                    "Fix unreadable or syntactically invalid files so AST "
                    "extraction succeeds cleanly."
                ),
            )
            for issue in snapshot.extraction_issues
        )
        return GuardVerdict(
            status=GuardStatus.BLOCKED,
            violations=blocked_violations,
            checked_modules=len(snapshot.modules),
        )

    if policy.require_feature_map and snapshot.feature_map is None:
        return GuardVerdict(
            status=GuardStatus.BLOCKED,
            violations=(
                GuardViolation(
                    rule_id=GuardRuleCode.FEATURE_MAP_MISSING,
                    module_name="<feature_map>",
                    rel_path="feature_map.toml",
                    line=None,
                    message="Required feature_map.toml manifest is missing.",
                    remediation=(
                        "Add a valid feature_map.toml at the repository root."
                    ),
                ),
            ),
            checked_modules=len(snapshot.modules),
        )

    allowlist: frozenset[tuple[str, str]] = (
        frozenset(
            (item.module_name, item.kind)
            for item in snapshot.feature_map.allowed_suppressions
        )
        if snapshot.feature_map is not None
        else frozenset()
    )

    violations: list[GuardViolation] = []
    for module in sorted(snapshot.modules, key=lambda m: m.module_name):
        if _is_under_package(module.module_name, policy.core_package):
            violations.extend(_evaluate_core_module(module, policy, allowlist))

    if snapshot.feature_map is not None:
        violations.extend(_evaluate_feature_map(snapshot, snapshot.feature_map, policy))

    status = GuardStatus.PASS if not violations else GuardStatus.FAIL
    return GuardVerdict(
        status=status,
        violations=tuple(violations),
        checked_modules=len(snapshot.modules),
    )
