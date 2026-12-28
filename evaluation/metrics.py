"""离线定位、身份、遮挡和耗时指标。

没有可信参考真值时，绝对定位 RMSE/MAE/P95 字段只输出 ``None``，并附带明确
不可用原因；绝不会用估计值自身或运动平滑结果伪造真值。
"""

from __future__ import annotations

import csv
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


METRIC_SCHEMA = "miniradar.evaluation.v1"
_UNTRUSTED_SOURCES = {"", "none", "null", "unknown", "unavailable", "n/a"}
_TIMING_FIELDS = (
    "capture_ms",
    "preprocess_ms",
    "inference_ms",
    "postprocess_ms",
    "tracking_ms",
    "localization_ms",
    "estimation_ms",
    "total_ms",
)


def _number(value: Any) -> float | None:
    if value in (None, "") or isinstance(value, (bool, str)):
        if isinstance(value, str):
            try:
                number = float(value)
            except ValueError:
                return None
        else:
            return None
    else:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
    return number if math.isfinite(number) else None


def _boolean(value: Any) -> bool | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return None


def _point_from_row(
    row: Mapping[str, Any],
    *,
    nested: Sequence[str],
    x_key: str,
    y_key: str,
) -> tuple[float, float] | None:
    for key in nested:
        value = row.get(key)
        if isinstance(value, (list, tuple)) and len(value) == 2:
            x, y = _number(value[0]), _number(value[1])
            if x is not None and y is not None:
                return (x, y)
    x = _number(row.get(x_key))
    y = _number(row.get(y_key))
    return (x, y) if x is not None and y is not None else None


def estimate_xy(row: Mapping[str, Any]) -> tuple[float, float] | None:
    return _point_from_row(
        row,
        nested=("xy_m", "estimated_xy_m"),
        x_key="estimated_x_m",
        y_key="estimated_y_m",
    )


def raw_xy(row: Mapping[str, Any]) -> tuple[float, float] | None:
    return _point_from_row(
        row,
        nested=("raw_xy_m",),
        x_key="raw_x_m",
        y_key="raw_y_m",
    )


def truth_xy(row: Mapping[str, Any]) -> tuple[float, float] | None:
    return _point_from_row(
        row,
        nested=("truth_xy_m", "reference_xy_m"),
        x_key="truth_x_m",
        y_key="truth_y_m",
    ) or _point_from_row(
        row,
        nested=(),
        x_key="reference_x_m",
        y_key="reference_y_m",
    )


def _trusted_source(row: Mapping[str, Any]) -> bool:
    source = str(row.get("truth_source", "")).strip().lower()
    if source in _UNTRUSTED_SOURCES:
        return False
    if source.startswith("no_") or source.startswith("without_"):
        return False
    return truth_xy(row) is not None


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def _basic_stats(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(array)),
        "mean": float(np.mean(array)),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": float(np.max(array)),
    }


def _position_metrics(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, float | None], dict[str, float | None], int]:
    errors: list[float] = []
    velocity_errors: list[float] = []
    for row in rows:
        if not _trusted_source(row):
            continue
        estimate = estimate_xy(row)
        truth = truth_xy(row)
        if estimate is not None and truth is not None:
            errors.append(float(np.linalg.norm(
                np.asarray(estimate) - np.asarray(truth)
            )))
        vx, vy = _number(row.get("velocity_x_mps")), _number(row.get("velocity_y_mps"))
        tvx, tvy = _number(row.get("truth_vx_mps")), _number(row.get("truth_vy_mps"))
        if None not in (vx, vy, tvx, tvy):
            velocity_errors.append(float(math.hypot(vx - tvx, vy - tvy)))

    if errors:
        array = np.asarray(errors, dtype=np.float64)
        position = {
            "rmse_m": float(np.sqrt(np.mean(array * array))),
            "mae_m": float(np.mean(array)),
            "p95_m": float(np.percentile(array, 95)),
        }
    else:
        position = {"rmse_m": None, "mae_m": None, "p95_m": None}
    if velocity_errors:
        velocity = {
            "rmse_mps": float(np.sqrt(np.mean(np.square(velocity_errors)))),
            "mae_mps": float(np.mean(velocity_errors)),
            "p95_mps": float(np.percentile(velocity_errors, 95)),
        }
    else:
        velocity = {"rmse_mps": None, "mae_mps": None, "p95_mps": None}
    return position, velocity, len(errors)


def static_jitter(
    rows: Sequence[Mapping[str, Any]],
    *,
    displacement_threshold_m: float = 0.05,
    speed_threshold_mps: float = 0.05,
) -> tuple[float | None, int]:
    """计算可信静止段的估计位置径向 RMS 抖动（米）。"""

    if displacement_threshold_m < 0 or speed_threshold_mps < 0:
        raise ValueError("静止判定阈值不能为负")
    groups: dict[str, list[tuple[Mapping[str, Any], tuple[float, float], tuple[float, float]]]] = defaultdict(list)
    for row in rows:
        if not _trusted_source(row):
            continue
        estimate = estimate_xy(row)
        truth = truth_xy(row)
        if estimate is None or truth is None:
            continue
        key = row.get("truth_id") or row.get("track_id")
        if key in (None, ""):
            continue
        groups[str(key)].append((row, truth, estimate))

    squared_error = 0.0
    count = 0
    for samples in groups.values():
        explicit_flags = [_boolean(row.get("truth_static")) for row, _, _ in samples]
        if any(flag is not None for flag in explicit_flags):
            selected = [
                estimate
                for (row, _, estimate), flag in zip(samples, explicit_flags)
                if flag is True
            ]
        else:
            truth_velocity = [
                (
                    _number(row.get("truth_vx_mps")),
                    _number(row.get("truth_vy_mps")),
                )
                for row, _, _ in samples
            ]
            if any(vx is not None and vy is not None for vx, vy in truth_velocity):
                selected = [
                    estimate
                    for (_, _, estimate), (vx, vy) in zip(samples, truth_velocity)
                    if vx is not None
                    and vy is not None
                    and math.hypot(vx, vy) <= speed_threshold_mps
                ]
            else:
                truths = np.asarray([truth for _, truth, _ in samples])
                span = np.ptp(truths, axis=0)
                selected = (
                    [estimate for _, _, estimate in samples]
                    if span.max() <= displacement_threshold_m
                    else []
                )
        if len(selected) < 2:
            continue
        points = np.asarray(selected, dtype=np.float64)
        centered = points - points.mean(axis=0)
        squared_error += float(np.sum(centered * centered))
        count += len(points)
    if count == 0:
        return None, 0
    return float(math.sqrt(squared_error / count)), count


def id_switches(rows: Sequence[Mapping[str, Any]]) -> tuple[int | None, int]:
    """按 ``truth_id`` 对齐，统计相邻出现之间 ``track_id`` 的变化次数。"""

    grouped: dict[str, list[tuple[float, int, int]]] = defaultdict(list)
    for index, row in enumerate(rows):
        truth_id = row.get("truth_id")
        track_id = row.get("track_id")
        if truth_id in (None, "") or track_id in (None, ""):
            continue
        try:
            numeric_track = int(track_id)
        except (TypeError, ValueError):
            continue
        timestamp = _number(row.get("timestamp_s"))
        frame_id = _number(row.get("frame_id"))
        grouped[str(truth_id)].append(
            (
                timestamp if timestamp is not None else float(index),
                int(frame_id) if frame_id is not None else index,
                numeric_track,
            )
        )
    if not grouped:
        return None, 0
    switches = 0
    for samples in grouped.values():
        ordered = sorted(samples, key=lambda item: (item[0], item[1]))
        previous: int | None = None
        for _, _, track_id in ordered:
            if previous is not None and track_id != previous:
                switches += 1
            previous = track_id
    return switches, len(grouped)


def occlusion_recovery_times(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[float] | None, str | None]:
    """统计从可信遮挡开始到重新获得有效估计的时间。"""

    annotated = any(_boolean(row.get("truth_occluded")) is not None for row in rows)
    if not annotated:
        return None, "truth_occlusion_annotation_missing"
    grouped: dict[str, list[tuple[float, int, bool, bool]]] = defaultdict(list)
    for index, row in enumerate(rows):
        occluded = _boolean(row.get("truth_occluded"))
        if occluded is None:
            continue
        key = row.get("truth_id") or row.get("track_id")
        if key in (None, ""):
            continue
        timestamp = _number(row.get("timestamp_s"))
        frame_id = _number(row.get("frame_id"))
        grouped[str(key)].append(
            (
                timestamp if timestamp is not None else float(index),
                int(frame_id) if frame_id is not None else index,
                occluded,
                estimate_xy(row) is not None,
            )
        )
    recoveries: list[float] = []
    for samples in grouped.values():
        in_occlusion = False
        started = 0.0
        for timestamp, _, occluded, has_estimate in sorted(samples):
            if occluded:
                if not in_occlusion:
                    started = timestamp
                    in_occlusion = True
            elif in_occlusion and has_estimate:
                recoveries.append(max(0.0, timestamp - started))
                in_occlusion = False
    return recoveries, None


def timing_statistics(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, float | int | None]]:
    output: dict[str, dict[str, float | int | None]] = {}
    for field in _TIMING_FIELDS:
        values = [
            number
            for row in rows
            if (number := _number(row.get(field))) is not None and number >= 0
        ]
        if values:
            output[field] = _basic_stats(values)
    return output


def frame_rate_statistics(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    by_timestamp: dict[float, set[int | None]] = defaultdict(set)
    processing_fps: list[float] = []
    for row in rows:
        timestamp = _number(row.get("timestamp_s"))
        if timestamp is not None:
            frame_id = row.get("frame_id")
            try:
                parsed = int(frame_id) if frame_id not in (None, "") else None
            except (TypeError, ValueError):
                parsed = None
            by_timestamp[timestamp].add(parsed)
        fps = _number(row.get("processing_fps"))
        if fps is not None and fps >= 0:
            processing_fps.append(fps)
    times = sorted(by_timestamp)
    intervals = np.diff(np.asarray(times, dtype=np.float64)) if len(times) > 1 else np.asarray([])
    intervals = intervals[intervals > 0]
    capture_fps = (
        float(1.0 / np.median(intervals)) if len(intervals) else None
    )
    if not processing_fps:
        total = [_number(row.get("total_ms")) for row in rows]
        valid_total = [item for item in total if item is not None and item > 0]
        processing_fps = [1000.0 / item for item in valid_total]
    return {
        "capture_fps": capture_fps,
        "processing_fps_mean": (
            float(np.mean(processing_fps)) if processing_fps else None
        ),
        "processing_fps_p05": (
            float(np.percentile(processing_fps, 5))
            if processing_fps
            else None
        ),
    }


def evaluate_records(
    rows: Sequence[Mapping[str, Any]],
    *,
    static_displacement_threshold_m: float = 0.05,
    static_speed_threshold_mps: float = 0.05,
) -> dict[str, Any]:
    """计算综合评估报告；没有可信真值时不会生成数值绝对定位误差。"""

    records = [dict(row) for row in rows]
    trusted_rows = [row for row in records if _trusted_source(row)]
    trusted_sources = sorted(
        {
            str(row.get("truth_source")).strip()
            for row in trusted_rows
            if str(row.get("truth_source", "")).strip()
        }
    )
    if not trusted_rows:
        position = {"rmse_m": None, "mae_m": None, "p95_m": None}
        velocity = {"rmse_mps": None, "mae_mps": None, "p95_mps": None}
        position_count = 0
        unavailable_reason: str | None = (
            "no_trusted_reference_truth"
            if not any(truth_xy(row) is not None for row in records)
            else "truth_source_missing_or_untrusted"
        )
    else:
        position, velocity, position_count = _position_metrics(records)
        unavailable_reason = (
            None if position_count else "truth_or_estimate_unavailable"
        )

    jitter, jitter_count = static_jitter(
        records,
        displacement_threshold_m=static_displacement_threshold_m,
        speed_threshold_mps=static_speed_threshold_mps,
    )
    switches, identity_count = id_switches(records)
    recoveries, recovery_reason = occlusion_recovery_times(records)
    timings = timing_statistics(records)
    fps = frame_rate_statistics(records)

    frames = {
        str(row.get("frame_id"))
        for row in records
        if row.get("frame_id") not in (None, "")
    }
    reasons: dict[str, str] = {}
    if position["rmse_m"] is None:
        reasons["position"] = unavailable_reason or "unavailable"
    if jitter is None:
        reasons["static_jitter_m"] = "no_static_truth_samples"
    if switches is None:
        reasons["id_switches"] = "identity_annotation_missing"
    if recoveries is None:
        reasons["occlusion_recovery_time"] = recovery_reason or "unavailable"
    if velocity["rmse_mps"] is None:
        reasons["velocity"] = "truth_velocity_missing"

    return {
        "schema": METRIC_SCHEMA,
        "row_count": len(records),
        "frame_count": len(frames),
        "truth_sources": trusted_sources,
        "absolute_position_metrics_available": position["rmse_m"] is not None,
        "position_rmse_m": position["rmse_m"],
        "position_mae_m": position["mae_m"],
        "position_p95_m": position["p95_m"],
        "position_sample_count": position_count,
        "velocity_rmse_mps": velocity["rmse_mps"],
        "velocity_mae_mps": velocity["mae_mps"],
        "velocity_p95_mps": velocity["p95_mps"],
        "static_jitter_m": jitter,
        "static_jitter_sample_count": jitter_count,
        "id_switches": switches,
        "identity_track_count": identity_count,
        "occlusion_recovery_time_mean_s": (
            float(np.mean(recoveries)) if recoveries else None
        ),
        "occlusion_recovery_time_max_s": (
            float(np.max(recoveries)) if recoveries else None
        ),
        "occlusion_recoveries_s": recoveries,
        "timing_ms": timings,
        "fps": fps,
        "unavailable_reasons": reasons,
    }


def load_recording_rows(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path).expanduser().resolve()
    if source.suffix.lower() in (".jsonl", ".ndjson"):
        return [
            json.loads(line)
            for line in source.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if source.suffix.lower() == ".json":
        value = json.loads(source.read_text(encoding="utf-8"))
        rows = value if isinstance(value, list) else value.get("rows", [])
        if not isinstance(rows, list):
            raise ValueError("JSON 记录的 rows 必须是列表")
        return [dict(row) for row in rows]
    with source.open(newline="", encoding="utf-8-sig") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def evaluate_file(
    path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    return evaluate_records(load_recording_rows(path), **kwargs)
