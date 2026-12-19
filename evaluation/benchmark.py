"""离线基准测试与轨迹统计导出。"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .metrics import evaluate_trajectory
from .recorder import json_safe


def latency_summary(samples_ms: Sequence[float]) -> dict[str, Any]:
    """对一组毫秒耗时求均值与分位数。"""
    values = np.asarray(samples_ms, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("samples_ms 必须是非空有限数值序列")
    return {
        "frame_count": int(values.size),
        "latency_ms_mean": float(np.mean(values)),
        "latency_ms_p50": float(np.percentile(values, 50)),
        "latency_ms_p95": float(np.percentile(values, 95)),
        "latency_ms_max": float(np.max(values)),
    }


def evaluate_trajectory_file(path: str | Path) -> dict[str, Any]:
    """导出带定位/抖动/恢复/性能指标的离线评估报告。"""
    source = Path(path).expanduser().resolve()
    metrics = evaluate_trajectory(source)
    return {
        "schema": "miniradar.offline_evaluation.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input": str(source),
        "metrics": metrics,
        "note": (
            "未提供参考真值时，绝对定位 RMSE/MAE/P95 仅为空，不报告虚构精度。"
        ),
    }


def write_report(path: str | Path, report: Mapping[str, Any]) -> Path:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            json_safe(dict(report)),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return target


__all__ = [
    "evaluate_trajectory_file",
    "latency_summary",
    "write_report",
]
