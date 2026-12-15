import json
from pathlib import Path

from code_inspector.core.efficiency import EfficiencyMetrics


def write_efficiency_summary_json(
    target_path: Path,
    metrics: EfficiencyMetrics,
) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, int | float] = {
        "avg_cells_per_row": metrics.avg_cells_per_row,
        "quarantined_row_count": metrics.quarantined_row_count,
        "rows_per_second": metrics.rows_per_second,
        "total_cells": metrics.total_cells,
        "total_rows": metrics.total_rows,
        "valid_row_count": metrics.valid_row_count,
        "valid_yield_ratio": metrics.valid_yield_ratio,
    }
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2)
    with open(target_path, "w", encoding="utf-8") as fh:
        fh.write(f"{serialized}\n")
    return target_path
