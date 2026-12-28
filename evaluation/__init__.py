"""轨迹记录、离线指标与基准报告。"""

from .benchmark import (
    BENCHMARK_SCHEMA,
    benchmark_file,
    benchmark_records,
    write_report,
)
from .metrics import (
    METRIC_SCHEMA,
    estimate_xy,
    evaluate_file,
    evaluate_records,
    frame_rate_statistics,
    id_switches,
    load_recording_rows,
    occlusion_recovery_times,
    raw_xy,
    static_jitter,
    timing_statistics,
    truth_xy,
)
from .recorder import (
    FrameTimings,
    RECORD_SCHEMA,
    RecordingRow,
    TraceRecorder,
    build_recording_rows,
    compute_config_version,
)

__all__ = [
    "BENCHMARK_SCHEMA",
    "FrameTimings",
    "METRIC_SCHEMA",
    "RECORD_SCHEMA",
    "RecordingRow",
    "TraceRecorder",
    "benchmark_file",
    "benchmark_records",
    "build_recording_rows",
    "compute_config_version",
    "estimate_xy",
    "evaluate_file",
    "evaluate_records",
    "frame_rate_statistics",
    "id_switches",
    "load_recording_rows",
    "occlusion_recovery_times",
    "raw_xy",
    "static_jitter",
    "timing_statistics",
    "truth_xy",
    "write_report",
]
