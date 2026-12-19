"""运行记录、轨迹 CSV/JSONL 与标注视频写入。"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from core.types import TargetState, TrackState, WorldMeasurement


TRAJECTORY_FIELDS: tuple[str, ...] = (
    "frame_id",
    "timestamp_s",
    "track_id",
    "robot_id",
    "lifecycle",
    "x1",
    "y1",
    "x2",
    "y2",
    "matched_this_frame",
    "age",
    "missed_time_s",
    "association_cost",
    "ground_u_px",
    "ground_v_px",
    "raw_x_m",
    "raw_y_m",
    "estimated_x_m",
    "estimated_y_m",
    "velocity_x_mps",
    "velocity_y_mps",
    "covariance_xx",
    "covariance_yy",
    "covariance_xy",
    "covariance_vx_vx",
    "covariance_vy_vy",
    "is_predicted",
    "measurement_present",
    "measurement_accepted",
    "reject_reason",
    "mahalanobis_sq",
    "prediction_age_s",
    "capture_fps",
    "processing_fps",
    "frame_total_ms",
    "undistort_ms",
    "detect_ms",
    "track_ms",
    "localize_ms",
    "estimate_ms",
    "render_ms",
    "source_id",
    "geometry_id",
    "config_version",
    "simulated",
)


def json_safe(value: Any) -> Any:
    """把 NumPy、Path 和非有限浮点转换为可安全 JSON 化的对象。"""
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    # ctypes 结构体、设备对象等不可直接 JSON 化的字段转为可读字符串。
    try:
        return str(value)
    except Exception:
        return None


def _format_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return f"{value:.9g}" if math.isfinite(value) else ""
    return value


def build_trajectory_row(
    *,
    frame_id: int,
    timestamp_s: float,
    track: TrackState | None,
    target: TargetState | None,
    measurement: WorldMeasurement | None,
    timings_ms: Mapping[str, float],
    runtime: Mapping[str, Any],
    source_id: str,
    geometry_id: str | None,
    config_version: str,
    simulated: bool,
) -> dict[str, Any]:
    """组装一行既可供评估也可供轨迹回放/跟踪回放读取的记录。"""
    row: dict[str, Any] = {field: None for field in TRAJECTORY_FIELDS}
    row.update(
        {
            "frame_id": int(frame_id),
            "timestamp_s": float(timestamp_s),
            "capture_fps": runtime.get("capture_fps"),
            "processing_fps": runtime.get("processing_fps"),
            "frame_total_ms": timings_ms.get("total"),
            "undistort_ms": timings_ms.get("undistort"),
            "detect_ms": timings_ms.get("detect"),
            "track_ms": timings_ms.get("track"),
            "localize_ms": timings_ms.get("localize"),
            "estimate_ms": timings_ms.get("estimate"),
            "render_ms": timings_ms.get("render"),
            "source_id": source_id,
            "geometry_id": geometry_id,
            "config_version": config_version,
            "simulated": bool(simulated),
        }
    )
    if track is not None:
        x1, y1, x2, y2 = track.bbox_xyxy
        row.update(
            {
                "track_id": track.track_id,
                "robot_id": track.robot_id,
                "lifecycle": track.lifecycle,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "matched_this_frame": track.matched_this_frame,
                "age": track.age,
                "missed_time_s": track.missed_time_s,
                "association_cost": track.association_cost,
            }
        )
    if measurement is not None:
        if measurement.ground_uv is not None:
            row["ground_u_px"] = measurement.ground_uv[0]
            row["ground_v_px"] = measurement.ground_uv[1]
        row["measurement_present"] = True
    if target is not None:
        row["track_id"] = target.track_id
        row["robot_id"] = target.robot_id
        row["lifecycle"] = target.lifecycle
        row["x1"], row["y1"], row["x2"], row["y2"] = target.bbox_xyxy
        if target.raw_xy_m is not None:
            row["raw_x_m"], row["raw_y_m"] = target.raw_xy_m
        if target.xy_m is not None:
            row["estimated_x_m"], row["estimated_y_m"] = target.xy_m
        if target.velocity_mps is not None:
            row["velocity_x_mps"], row["velocity_y_mps"] = target.velocity_mps
        if target.covariance is not None:
            covariance = np.asarray(target.covariance, dtype=np.float64)
            row["covariance_xx"] = float(covariance[0, 0])
            row["covariance_yy"] = float(covariance[1, 1])
            row["covariance_xy"] = float(covariance[0, 1])
            row["covariance_vx_vx"] = float(covariance[2, 2])
            row["covariance_vy_vy"] = float(covariance[3, 3])
        row["is_predicted"] = target.is_predicted
        row["measurement_present"] = target.measurement_present
        row["measurement_accepted"] = target.measurement_accepted
        row["reject_reason"] = target.reject_reason
        row["mahalanobis_sq"] = target.mahalanobis_sq
        row["prediction_age_s"] = target.prediction_age_s
    return row


class TrajectoryRecorder:
    """逐帧写 CSV；若后缀为 ``.jsonl/.ndjson`` 则逐行写 JSON。"""

    def __init__(
        self,
        path: str | Path,
        *,
        fields: Sequence[str] = TRAJECTORY_FIELDS,
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fields = tuple(fields)
        self._jsonl = self.path.suffix.lower() in {".jsonl", ".ndjson"}
        self._stream = None
        self._writer = None
        self._rows_written = 0
        if self._jsonl:
            self._stream = self.path.open("w", encoding="utf-8")
        else:
            self._stream = self.path.open("w", newline="", encoding="utf-8")
            self._writer = csv.DictWriter(
                self._stream,
                fieldnames=list(self.fields),
                extrasaction="ignore",
            )
            self._writer.writeheader()
            self._stream.flush()

    @property
    def rows_written(self) -> int:
        return self._rows_written

    def write_row(self, row: Mapping[str, Any]) -> None:
        if self._stream is None:
            raise RuntimeError("记录文件已关闭")
        record = {field: _format_cell(row.get(field)) for field in self.fields}
        if self._jsonl:
            self._stream.write(
                json.dumps(json_safe(record), ensure_ascii=False, allow_nan=False)
                + "\n"
            )
        else:
            assert self._writer is not None
            self._writer.writerow(record)
        self._rows_written += 1

    def write_rows(self, rows: Sequence[Mapping[str, Any]]) -> None:
        for row in rows:
            self.write_row(row)
        self.flush()

    def flush(self) -> None:
        if self._stream is not None:
            self._stream.flush()

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.flush()
            finally:
                self._stream.close()
                self._stream = None
                self._writer = None

    def __enter__(self) -> "TrajectoryRecorder":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()


class AnnotatedVideoWriter:
    """使用 OpenCV 写入标注后的 MP4 视频。"""

    def __init__(
        self,
        path: str | Path,
        fps: float = 30.0,
        *,
        fourcc: str = "mp4v",
    ) -> None:
        if fps <= 0.0 or not math.isfinite(float(fps)):
            raise ValueError("fps 必须是正有限数")
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.fourcc = fourcc
        self._writer = None
        self.frame_count = 0

    def write(self, frame: np.ndarray) -> None:
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("写入视频的帧必须是 BGR 三通道图像")
        if self._writer is None:
            import cv2

            height, width = frame.shape[:2]
            writer = cv2.VideoWriter(
                str(self.path),
                cv2.VideoWriter_fourcc(*self.fourcc),
                self.fps,
                (width, height),
            )
            if not writer.isOpened():
                raise OSError(f"无法创建输出视频：{self.path}")
            self._writer = writer
        self._writer.write(frame)
        self.frame_count += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> "AnnotatedVideoWriter":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()


def write_metadata(path: str | Path, metadata: Mapping[str, Any]) -> Path:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            json_safe(metadata),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return target


__all__ = [
    "AnnotatedVideoWriter",
    "TRAJECTORY_FIELDS",
    "TrajectoryRecorder",
    "build_trajectory_row",
    "json_safe",
    "write_metadata",
]
