import hashlib
import os
import subprocess
from pathlib import Path

from code_inspector.core.harness_registry import (
    ALWAYS_ON_TIERS,
    HARNESS_SCHEMA_VERSION,
    EvidenceReceipt,
    HarnessComponentEntry,
    HarnessExtractionIssue,
    HarnessSnapshot,
    HarnessTier,
    ReceiptStatus,
    build_harness_snapshot,
    contains_at_include,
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


def classify_harness_surface(rel_path: str) -> HarnessTier | None:
    lower = rel_path.lower()
    name = lower.rsplit("/", maxsplit=1)[-1]
    if name in ("agents.md", "system_prompt.md", "prompt.md"):
        return HarnessTier.C1_SYSTEM_PROMPT
    if name in ("feature_map.toml", "guardrails.md", "policy.toml"):
        return HarnessTier.C2_GUARDRAILS
    if name in ("memo.md", "memory.md"):
        return HarnessTier.C3_MEMORY
    if lower.startswith("docs/tools/") or name == "tools.md":
        return HarnessTier.C4_TOOL_GUIDANCE
    if lower.startswith("subagents/"):
        return HarnessTier.C5_SUBAGENTS
    if lower.startswith("skills/") or name == "skill.md":
        return HarnessTier.C6_SKILLS
    if lower.startswith("scripts/"):
        return HarnessTier.C7_SCRIPTS
    if lower.startswith("plugins/"):
        return HarnessTier.C8_PLUGINS
    return None


def read_git_commit_sha(repo_root: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    sha = completed.stdout.strip().lower()
    return sha if sha else None


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65_536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def scan_harness_snapshot(
    repo_root: Path,
    *,
    snapshot_id: str,
    commit_sha: str | None = None,
) -> HarnessSnapshot:
    resolved_root = repo_root.resolve()
    resolved_sha = (
        commit_sha
        if commit_sha is not None
        else (read_git_commit_sha(resolved_root) or "0000000")
    )
    entries: list[HarnessComponentEntry] = []
    issues: list[HarnessExtractionIssue] = []

    if not resolved_root.exists() or not resolved_root.is_dir():
        issues.append(
            HarnessExtractionIssue(
                rel_path=".",
                code="MISSING_ROOT",
                message=f"Repository root does not exist: {resolved_root}",
            )
        )
        return build_harness_snapshot(
            snapshot_id=snapshot_id,
            commit_sha=resolved_sha,
            components=(),
            extraction_issues=tuple(issues),
        )

    for dirpath, dirnames, filenames in os.walk(
        resolved_root,
        followlinks=False,
    ):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS)
        current_dir = Path(dirpath)
        for filename in sorted(filenames):
            full_path = current_dir / filename
            rel_posix = full_path.relative_to(resolved_root).as_posix()
            tier = classify_harness_surface(rel_posix)
            if tier is None:
                continue

            if full_path.is_symlink():
                entries.append(
                    HarnessComponentEntry(
                        component_id=f"{tier.value}:{rel_posix}",
                        tier=tier,
                        rel_path=rel_posix,
                        sha256="0" * 64,
                        byte_len=0,
                        char_len=0,
                        always_on=tier in ALWAYS_ON_TIERS,
                        is_symlink=True,
                        has_at_include=False,
                    )
                )
                continue

            try:
                raw_bytes = full_path.read_bytes()
                decoded = raw_bytes.decode("utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                issues.append(
                    HarnessExtractionIssue(
                        rel_path=rel_posix,
                        code=type(exc).__name__,
                        message=str(exc),
                    )
                )
                continue

            digest = hashlib.sha256(raw_bytes).hexdigest()
            entries.append(
                HarnessComponentEntry(
                    component_id=f"{tier.value}:{rel_posix}",
                    tier=tier,
                    rel_path=rel_posix,
                    sha256=digest,
                    byte_len=len(raw_bytes),
                    char_len=len(decoded),
                    always_on=tier in ALWAYS_ON_TIERS,
                    is_symlink=False,
                    has_at_include=contains_at_include(decoded),
                )
            )

    return build_harness_snapshot(
        snapshot_id=snapshot_id,
        commit_sha=resolved_sha,
        components=tuple(entries),
        extraction_issues=tuple(issues),
    )


def collect_artifact_hashes(
    repo_root: Path,
    rel_paths: tuple[str, ...],
) -> tuple[tuple[tuple[str, str], ...], tuple[str, ...]]:
    resolved_root = repo_root.resolve()
    hashes: list[tuple[str, str]] = []
    missing_issues: list[str] = []

    for rel_path in sorted(rel_paths):
        candidate = (resolved_root / rel_path).resolve()
        try:
            candidate.relative_to(resolved_root)
        except ValueError:
            missing_issues.append(f"Artifact escapes repo root: {rel_path}")
            continue
        if not candidate.exists() or not candidate.is_file():
            missing_issues.append(f"Missing artifact file: {rel_path}")
            continue
        if candidate.is_symlink():
            missing_issues.append(f"Symlink artifact rejected: {rel_path}")
            continue
        hashes.append((rel_path, sha256_file(candidate)))

    return tuple(hashes), tuple(missing_issues)


def build_evidence_receipt(
    *,
    repo_root: Path,
    commit_sha: str,
    command: str,
    input_digest: str,
    verdict_digest: str,
    artifact_rel_paths: tuple[str, ...],
    verified_refs: tuple[str, ...] = (),
) -> EvidenceReceipt:
    artifact_hashes, issues = collect_artifact_hashes(
        repo_root,
        artifact_rel_paths,
    )
    status = (
        ReceiptStatus.MISSING_ARTIFACT
        if issues or not artifact_hashes
        else ReceiptStatus.VERIFIED
    )
    return EvidenceReceipt(
        schema_version=HARNESS_SCHEMA_VERSION,
        status=status,
        commit_sha=commit_sha,
        command=command,
        input_digest=input_digest,
        verdict_digest=verdict_digest,
        artifact_hashes=artifact_hashes,
        verified_refs=verified_refs,
        issues=issues,
    )
