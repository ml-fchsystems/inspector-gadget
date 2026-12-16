from typing import assert_never

from code_inspector.core.eval_gate import (
    BlockedVerdict,
    GateVerdict,
    ReadyVerdict,
)

MAX_CARD_WIDTH = 80


def _truncate(text: str, width: int) -> str:
    clean = " ".join(text.split())
    if len(clean) <= width:
        return clean
    if width <= 3:
        return clean[:width]
    return f"{clean[: width - 3]}..."


def render_summary_card(verdict: GateVerdict) -> str:
    lines: list[str] = []

    match verdict:
        case ReadyVerdict():
            banner = (
                f"[READY] code-inspector v3 | "
                f"{verdict.passed_count}/{verdict.required_count} req passed | "
                f"exit={verdict.exit_code}"
            )
            lines.append(_truncate(banner, MAX_CARD_WIDTH))
        case BlockedVerdict():
            count = len(verdict.reasons)
            noun = "issue" if count == 1 else "issues"
            banner = (
                f"[BLOCKED] code-inspector v3 | "
                f"{count} blocking {noun} | exit={verdict.exit_code}"
            )
            lines.append(_truncate(banner, MAX_CARD_WIDTH))
        case _ as unreachable:
            assert_never(unreachable)

    lines.append("")
    lines.append("| Check | Req | Outcome | Detail |")
    lines.append("| --- | --- | --- | --- |")

    sorted_checks = sorted(
        verdict.checks,
        key=lambda item: str(item.check_id),
    )
    for check in sorted_checks:
        cid = _truncate(str(check.check_id), 24)
        req = "yes" if check.required else "no"
        outcome = check.outcome.value
        prefix = f"| {cid} | {req} | {outcome} | "
        suffix = " |"
        detail_budget = max(8, MAX_CARD_WIDTH - len(prefix) - len(suffix))
        detail = _truncate(check.detail, detail_budget)
        lines.append(f"{prefix}{detail}{suffix}")

    match verdict:
        case ReadyVerdict():
            pass
        case BlockedVerdict():
            lines.append("")
            lines.append("Blocking Failures:")
            for reason in verdict.reasons:
                lines.append(_truncate(f"- {reason}", MAX_CARD_WIDTH))
        case _ as unreachable:
            assert_never(unreachable)

    return "\n".join(lines)
