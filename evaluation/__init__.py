"""MiniRadar 轨迹记录、评估指标与离线基准模块。"""

from .benchmark import (
    evaluate_trajectory_file,
    latency_summary,
    write_report,
)
from .metrics import (
    compute_metrics,
    evaluate_trajectory,
    identity_metrics,
    jitter_metrics,
    load_rows,
    performance_metrics,
    position_metrics,
    recovery_metrics,
    velocity_metrics,
)
from .recorder import (
    AnnotatedVideoWriter,
    TRAJECTORY_FIELDS,
    TrajectoryRecorder,
    build_trajectory_row,
    json_safe,
    write_metadata,
)

__all__ = [
    "AnnotatedVideoWriter",
    "TRAJECTORY_FIELDS",
    "TrajectoryRecorder",
    "build_trajectory_row",
    "compute_metrics",
    "evaluate_trajectory",
    "evaluate_trajectory_file",
    "identity_metrics",
    "jitter_metrics",
    "json_safe",
    "latency_summary",
    "load_rows",
    "performance_metrics",
    "position_metrics",
    "recovery_metrics",
    "velocity_metrics",
    "write_metadata",
    "write_report",
]
