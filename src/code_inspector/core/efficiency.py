import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EfficiencyMetrics:
    total_rows: int
    valid_row_count: int
    quarantined_row_count: int
    total_cells: int
    valid_yield_ratio: float
    avg_cells_per_row: float
    rows_per_second: float


def compute_batch_efficiency(
    valid_rows: Sequence[Sequence[str]],
    quarantined: Sequence[tuple[int, Sequence[str], str]],
    duration_seconds: float = 0.0,
) -> EfficiencyMetrics:
    if not math.isfinite(duration_seconds) or duration_seconds < 0.0:
        raise ValueError("duration_seconds must be finite and non-negative")

    valid_count = len(valid_rows)
    quarantined_count = len(quarantined)
    total_rows = valid_count + quarantined_count
    total_cells = sum(len(row) for row in valid_rows) + sum(
        len(cells) for _, cells, _ in quarantined
    )

    if total_rows == 0:
        valid_yield_ratio = 0.0
        avg_cells_per_row = 0.0
    else:
        valid_yield_ratio = valid_count / total_rows
        avg_cells_per_row = total_cells / total_rows

    rows_per_second = (
        total_rows / duration_seconds if duration_seconds > 0.0 else 0.0
    )

    return EfficiencyMetrics(
        total_rows=total_rows,
        valid_row_count=valid_count,
        quarantined_row_count=quarantined_count,
        total_cells=total_cells,
        valid_yield_ratio=valid_yield_ratio,
        avg_cells_per_row=avg_cells_per_row,
        rows_per_second=rows_per_second,
    )
