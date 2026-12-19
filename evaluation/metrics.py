"""轨迹位置、速度、抖动、遮挡恢复和性能统计。"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    """读取 CSV、JSON 或 JSONL 轨迹记录。"""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise ValueError(f"轨迹文件不存在：{source}")
    suffix = source.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        return [
            json.loads(line)
            for line in source.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if suffix == ".json":
        value = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(value, list):
            return [dict(item) for item in value]
        if isinstance(value, Mapping) and isinstance(value.get("rows"), list):
            return [dict(item) for item in value["rows"]]
        raise ValueError("JSON 轨迹必须是记录列表或包含 rows 列表")
    with source.open(newline="", encoding="utf-8-sig") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def _number(row: Mapping[str, Any], key: str) -> float | None:
    value = row.get(key)
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _bool(row: Mapping[str, Any], key: str, default: bool = False) -> bool:
    value = row.get(key)
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() not in {"0", "false", "no", "none", "null"}


def _xy(row: Mapping[str, Any], x_key: str, y_key: str) -> tuple[float, float] | None:
    x = _number(row, x_key)
    y = _number(row, y_key)
    if x is None or y is None:
        return None
    return x, y


def _round(value: float | None, digits: int = 9) -> float | None:
    return None if value is None else round(float(value), digits)


def position_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """有参考真值时计算定位 RMSE/MAE/P95；无真值时不返回虚构数值。"""
    errors: list[tuple[float, float]] = []
    for row in rows:
        estimate = _xy(row, "estimated_x_m", "estimated_y_m")
        reference = _xy(row, "reference_x_m", "reference_y_m")
        if estimate is None or reference is None:
            continue
        errors.append((estimate[0] - reference[0], estimate[1] - reference[1]))
    if not errors:
        return {
            "has_reference": False,
            "sample_count": 0,
            "rmse_m": None,
            "mae_m": None,
            "p95_m": None,
            "rmse_x_m": None,
            "rmse_y_m": None,
        }
    array = np.asarray(errors, dtype=np.float64)
    euclidean = np.linalg.norm(array, axis=1)
    return {
        "has_reference": True,
        "sample_count": int(len(euclidean)),
        "rmse_m": _round(float(np.sqrt(np.mean(euclidean**2)))),
        "mae_m": _round(float(np.mean(euclidean))),
        "p95_m": _round(float(np.percentile(euclidean, 95))),
        "rmse_x_m": _round(float(np.sqrt(np.mean(array[:, 0] ** 2)))),
        "rmse_y_m": _round(float(np.sqrt(np.mean(array[:, 1] ** 2)))),
    }


def jitter_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """计算估计/原始轨迹相对自身的抖动，不等同于绝对定位误差。"""
    output: dict[str, Any] = {}
    for prefix, x_key, y_key in (
        ("estimated", "estimated_x_m", "estimated_y_m"),
        ("raw", "raw_x_m", "raw_y_m"),
    ):
        points = [
            point
            for row in rows
            if (point := _xy(row, x_key, y_key)) is not None
        ]
        if len(points) < 2:
            output[f"{prefix}_jitter_m"] = None
            output[f"{prefix}_std_x_m"] = None
            output[f"{prefix}_std_y_m"] = None
            output[f"{prefix}_peak_to_peak_m"] = None
            continue
        array = np.asarray(points, dtype=np.float64)
        center = array.mean(axis=0)
        radial = np.linalg.norm(array - center, axis=1)
        output[f"{prefix}_jitter_m"] = _round(float(np.sqrt(np.mean(radial**2))))
        output[f"{prefix}_std_x_m"] = _round(float(np.std(array[:, 0])))
        output[f"{prefix}_std_y_m"] = _round(float(np.std(array[:, 1])))
        output[f"{prefix}_peak_to_peak_m"] = _round(
            float(np.max(radial) - np.min(radial))
        )
    return output


def velocity_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    errors: list[tuple[float, float]] = []
    for row in rows:
        estimate = _xy(row, "velocity_x_mps", "velocity_y_mps")
        reference = _xy(
            row, "reference_velocity_x_mps", "reference_velocity_y_mps"
        )
        if estimate is None or reference is None:
            continue
        errors.append((estimate[0] - reference[0], estimate[1] - reference[1]))
    if not errors:
        return {
            "has_reference": False,
            "sample_count": 0,
            "rmse_mps": None,
            "mae_mps": None,
        }
    array = np.asarray(errors, dtype=np.float64)
    euclidean = np.linalg.norm(array, axis=1)
    return {
        "has_reference": True,
        "sample_count": int(len(euclidean)),
        "rmse_mps": _round(float(np.sqrt(np.mean(euclidean**2)))),
        "mae_mps": _round(float(np.mean(euclidean))),
    }


def recovery_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """按 track_id 统计漏检/遮挡后恢复接受测量的时间。"""
    by_track: dict[str, list[tuple[float, bool, bool]]] = {}
    for index, row in enumerate(rows):
        track_id = str(row.get("track_id", "") or "0")
        timestamp = _number(row, "timestamp_s")
        if timestamp is None:
            continue
        has_present_column = "measurement_present" in row
        present = (
            _bool(row, "measurement_present") if has_present_column else True
        )
        accepted = _bool(row, "measurement_accepted")
        if not has_present_column and accepted is False:
            # 外部记录若仅有预测标记，则把没有原始坐标视为缺测。
            accepted = _xy(row, "raw_x_m", "raw_y_m") is not None and not _bool(
                row, "is_predicted"
            )
            present = accepted
        by_track.setdefault(track_id, []).append((timestamp, present, accepted))

    recoveries: list[float] = []
    for samples in by_track.values():
        samples.sort(key=lambda item: item[0])
        last_accepted: float | None = None
        occluded = False
        for timestamp, present, accepted in samples:
            if accepted:
                if occluded and last_accepted is not None:
                    recoveries.append(max(0.0, timestamp - last_accepted))
                last_accepted = timestamp
                occluded = False
            elif last_accepted is not None and not present:
                occluded = True
    if not recoveries:
        return {
            "count": 0,
            "mean_s": None,
            "max_s": None,
        }
    return {
        "count": len(recoveries),
        "mean_s": _round(float(np.mean(recoveries))),
        "max_s": _round(float(np.max(recoveries))),
    }


def identity_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    truth_key = next(
        (
            key
            for key in ("reference_id", "truth_id", "ground_truth_id")
            if any(row.get(key) not in (None, "") for row in rows)
        ),
        None,
    )
    if truth_key is None:
        return {"has_identity_truth": False, "id_switch_count": None}
    by_truth: dict[str, list[tuple[float, str]]] = {}
    for row in rows:
        reference_id = str(row.get(truth_key, "") or "")
        track_id = str(row.get("track_id", "") or "")
        timestamp = _number(row, "timestamp_s")
        if not reference_id or not track_id or timestamp is None:
            continue
        by_truth.setdefault(reference_id, []).append((timestamp, track_id))
    switches = 0
    for samples in by_truth.values():
        samples.sort(key=lambda item: item[0])
        previous: str | None = None
        for _, track_id in samples:
            if previous is not None and track_id != previous:
                switches += 1
            previous = track_id
    return {"has_identity_truth": True, "id_switch_count": switches}


def performance_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """统计每帧耗时、处理 FPS 和采集 FPS（不虚构未记录的字段）。"""
    unique_frames: dict[str, Mapping[str, Any]] = {}
    for index, row in enumerate(rows):
        frame_id = row.get("frame_id")
        key = str(frame_id) if frame_id not in (None, "") else f"row-{index}"
        unique_frames.setdefault(key, row)
    frames = list(unique_frames.values())
    latencies: list[float] = []
    for row in frames:
        value = _number(row, "frame_total_ms")
        if value is None:
            value = _number(row, "latency_ms")
        if value is not None:
            latencies.append(value)
    capture_fps = [
        value
        for row in frames
        if (value := _number(row, "capture_fps")) is not None
    ]
    processing_fps = [
        value
        for row in frames
        if (value := _number(row, "processing_fps")) is not None
    ]
    if latencies:
        array = np.asarray(latencies, dtype=np.float64)
        latency_stats = {
            "mean_ms": _round(float(np.mean(array))),
            "p50_ms": _round(float(np.percentile(array, 50))),
            "p95_ms": _round(float(np.percentile(array, 95))),
            "max_ms": _round(float(np.max(array))),
        }
    else:
        latency_stats = {
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "max_ms": None,
        }
    return {
        "frame_count": len(frames),
        "capture_fps_median": _round(float(np.median(capture_fps)))
        if capture_fps
        else None,
        "processing_fps_median": _round(float(np.median(processing_fps)))
        if processing_fps
        else None,
        "frame_latency": latency_stats,
    }


def compute_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    position = position_metrics(rows)
    return {
        "sample_count": len(rows),
        "has_reference": position["has_reference"],
        "position": position,
        "jitter": jitter_metrics(rows),
        "velocity": velocity_metrics(rows),
        "recovery": recovery_metrics(rows),
        "identity": identity_metrics(rows),
        "performance": performance_metrics(rows),
    }


def evaluate_trajectory(path: str | Path) -> dict[str, Any]:
    rows = load_rows(path)
    return compute_metrics(rows)


__all__ = [
    "compute_metrics",
    "evaluate_trajectory",
    "identity_metrics",
    "jitter_metrics",
    "load_rows",
    "performance_metrics",
    "position_metrics",
    "recovery_metrics",
    "velocity_metrics",
]
