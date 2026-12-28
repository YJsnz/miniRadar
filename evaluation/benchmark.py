"""固定输入离线评估报告生成。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .metrics import evaluate_records, load_recording_rows


BENCHMARK_SCHEMA = "miniradar.benchmark.v1"


def benchmark_records(
    rows: Sequence[Mapping[str, Any]],
    **metric_options: Any,
) -> dict[str, Any]:
    """复用统一指标实现生成可序列化基准报告。"""

    metrics = evaluate_records(rows, **metric_options)
    return {
        "schema": BENCHMARK_SCHEMA,
        "metrics": metrics,
        "measurement_scope": (
            "离线定位指标、身份/遮挡事件与阶段耗时；未提供真值时不产生绝对定位误差"
        ),
    }


def benchmark_file(
    path: str | Path,
    **metric_options: Any,
) -> dict[str, Any]:
    return benchmark_records(
        load_recording_rows(path),
        **metric_options,
    )


def write_report(report: Mapping[str, Any], path: str | Path) -> Path:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return target
