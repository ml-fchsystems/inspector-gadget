import json
from pathlib import Path


def write_quarantine_jsonl(
    target_path: Path,
    quarantined: list[tuple[int, list[str], str]],
) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with open(target_path, "w", encoding="utf-8") as fh:
        for row_index, cells, reason in quarantined:
            record: dict[str, int | list[str] | str] = {
                "row_index": row_index,
                "cells": cells,
                "reason": reason,
            }
            fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return target_path
