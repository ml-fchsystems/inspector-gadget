import json
import os
import tempfile
from pathlib import Path


def write_quarantine_jsonl(
    target_path: Path,
    quarantined: list[tuple[int, list[str], str]],
) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            for row_index, cells, reason in quarantined:
                record: dict[str, int | list[str] | str] = {
                    "row_index": row_index,
                    "cells": cells,
                    "reason": reason,
                }
                serialized = json.dumps(record, ensure_ascii=False, sort_keys=True)
                fh.write(f"{serialized}\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target_path
