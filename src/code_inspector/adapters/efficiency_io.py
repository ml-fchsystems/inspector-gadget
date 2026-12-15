import json
import math
import os
import sys
import tempfile
import types
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

from code_inspector.core.efficiency import (
    EfficiencyInput,
    EfficiencyReport,
)

_ATOMIC_LEAF_TYPES: tuple[type[object], ...] = (
    str,
    bytes,
    bytearray,
    memoryview,
    range,
)


def deep_sizeof(obj: object) -> int:
    seen: set[int] = set()
    stack: list[object] = [obj]
    total = 0

    while stack:
        current = stack.pop()
        obj_id = id(current)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        total += sys.getsizeof(current)

        if isinstance(current, _ATOMIC_LEAF_TYPES):
            continue

        if isinstance(current, Mapping):
            for key, value in current.items():
                stack.append(key)
                stack.append(value)
        elif isinstance(current, Iterable) and not isinstance(
            current, Iterator
        ):
            stack.extend(current)

        if isinstance(
            current,
            type
            | types.ModuleType
            | types.FunctionType
            | types.BuiltinFunctionType,
        ):
            continue

        obj_dict = getattr(current, "__dict__", None)
        if isinstance(obj_dict, Mapping):
            stack.append(obj_dict)

        for cls in type(current).__mro__:
            raw_slots = cls.__dict__.get("__slots__")
            if raw_slots is None:
                continue
            slot_names: tuple[str, ...]
            if isinstance(raw_slots, str):
                slot_names = (raw_slots,)
            elif isinstance(raw_slots, Iterable):
                slot_names = tuple(
                    name for name in raw_slots if isinstance(name, str)
                )
            else:
                continue
            for slot_name in slot_names:
                if slot_name in ("__dict__", "__weakref__"):
                    continue
                attr_name = (
                    f"_{cls.__name__.lstrip('_')}{slot_name}"
                    if slot_name.startswith("__")
                    and not slot_name.endswith("__")
                    else slot_name
                )
                try:
                    slot_value = getattr(current, attr_name)
                except AttributeError:
                    continue
                stack.append(slot_value)

    return total


def collect_efficiency_input(
    *,
    batch_id: str,
    total_rows: int,
    valid_rows: int,
    quarantined_rows: int,
    total_cells: int,
    raw_input_bytes: int,
    live_objects: object,
    operation_count: int,
    pass_count: int,
    retained_raw_buffer_bytes: int = 0,
) -> EfficiencyInput:
    return EfficiencyInput(
        batch_id=batch_id,
        total_rows=total_rows,
        valid_rows=valid_rows,
        quarantined_rows=quarantined_rows,
        total_cells=total_cells,
        raw_input_bytes=raw_input_bytes,
        peak_object_bytes=deep_sizeof(live_objects),
        operation_count=operation_count,
        pass_count=pass_count,
        retained_raw_buffer_bytes=retained_raw_buffer_bytes,
    )


def _serialize_float(value: float) -> float | str:
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if math.isnan(value):
        return "nan"
    return value


def write_efficiency_report_json(
    target_path: Path,
    report: EfficiencyReport,
) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = report.metrics
    payload: dict[str, object] = {
        "batch_id": report.batch_id,
        "metrics": {
            "bytes_per_valid_record": _serialize_float(
                metrics.bytes_per_valid_record
            ),
            "cells_per_valid_record": _serialize_float(
                metrics.cells_per_valid_record
            ),
            "memory_bytes_per_valid_record": _serialize_float(
                metrics.memory_bytes_per_valid_record
            ),
            "operation_count": metrics.operation_count,
            "ops_per_cell": _serialize_float(metrics.ops_per_cell),
            "pass_count": metrics.pass_count,
            "peak_object_bytes": metrics.peak_object_bytes,
            "quarantine_overhead_ratio": _serialize_float(
                metrics.quarantine_overhead_ratio
            ),
            "retained_raw_buffer_bytes": metrics.retained_raw_buffer_bytes,
            "yield_ratio": _serialize_float(metrics.yield_ratio),
        },
        "passed": report.passed,
        "violations": [
            {
                "code": violation.code.value,
                "limit": _serialize_float(violation.limit),
                "message": violation.message,
                "metric_name": violation.metric_name,
                "observed": _serialize_float(violation.observed),
                "severity": violation.severity.value,
            }
            for violation in report.violations
        ],
    }
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    )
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
            fh.write(f"{serialized}\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target_path
