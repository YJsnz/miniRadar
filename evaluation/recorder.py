"""逐帧轨迹记录器。

记录当前帧真实世界测量、滤波结果、预测状态、阶段耗时、配置版本和真值来源。
JSONL 通过同目录临时文件原子替换，异常退出不会留下半写入的正式文件。
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Mapping, Sequence

from core.config import PROJECT_ROOT, resolve_path
from core.types import (
    TargetState,
    TrackState,
    VehicleDetection,
    WorldMeasurement,
)


RECORD_SCHEMA = "miniradar.trace.v1"


@dataclass(frozen=True, slots=True)
class FrameTimings:
    """当前帧各阶段耗时，单位毫秒；无法测量的阶段使用 ``None``。"""

    capture_ms: float | None = None
    preprocess_ms: float | None = None
    inference_ms: float | None = None
    postprocess_ms: float | None = None
    tracking_ms: float | None = None
    localization_ms: float | None = None
    estimation_ms: float | None = None
    total_ms: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "capture_ms",
            "preprocess_ms",
            "inference_ms",
            "postprocess_ms",
            "tracking_ms",
            "localization_ms",
            "estimation_ms",
            "total_ms",
        ):
            value = getattr(self, name)
            if value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or value < 0
            ):
                raise ValueError(f"{name} 必须是非负有限数值或 None")
            object.__setattr__(self, name, float(value))

    def to_dict(self) -> dict[str, float | None]:
        return {
            name: getattr(self, name)
            for name in (
                "capture_ms",
                "preprocess_ms",
                "inference_ms",
                "postprocess_ms",
                "tracking_ms",
                "localization_ms",
                "estimation_ms",
                "total_ms",
            )
        }


@dataclass(frozen=True, slots=True)
class RecordingRow:
    """单帧/单轨迹的可复现记录。"""

    frame_id: int
    timestamp_s: float
    track_id: int | None
    robot_id: str | None
    bbox_xyxy: tuple[float, float, float, float] | None
    raw_xy_m: tuple[float, float] | None
    xy_m: tuple[float, float] | None
    velocity_mps: tuple[float, float] | None
    covariance: list[list[float]] | None
    is_predicted: bool | None
    measurement_accepted: bool
    prediction_timed_out: bool
    lifecycle: str | None
    measurement_reject_reason: str | None
    truth_xy_m: tuple[float, float] | None
    truth_velocity_mps: tuple[float, float] | None
    truth_id: str | None
    truth_source: str
    truth_occluded: bool | None
    timings: FrameTimings
    config_version: str

    def to_dict(self) -> dict[str, Any]:
        raw = self.raw_xy_m
        estimated = self.xy_m
        velocity = self.velocity_mps
        truth = self.truth_xy_m
        truth_velocity = self.truth_velocity_mps
        result: dict[str, Any] = {
            "schema": RECORD_SCHEMA,
            "frame_id": self.frame_id,
            "timestamp_s": self.timestamp_s,
            "track_id": self.track_id,
            "robot_id": self.robot_id,
            "bbox_xyxy": list(self.bbox_xyxy) if self.bbox_xyxy is not None else None,
            "raw_x_m": raw[0] if raw is not None else None,
            "raw_y_m": raw[1] if raw is not None else None,
            "estimated_x_m": estimated[0] if estimated is not None else None,
            "estimated_y_m": estimated[1] if estimated is not None else None,
            "velocity_x_mps": velocity[0] if velocity is not None else None,
            "velocity_y_mps": velocity[1] if velocity is not None else None,
            "covariance": self.covariance,
            "is_predicted": self.is_predicted,
            "measurement_accepted": self.measurement_accepted,
            "prediction_timed_out": self.prediction_timed_out,
            "lifecycle": self.lifecycle,
            "measurement_reject_reason": self.measurement_reject_reason,
            "truth_x_m": truth[0] if truth is not None else None,
            "truth_y_m": truth[1] if truth is not None else None,
            "truth_vx_mps": (
                truth_velocity[0] if truth_velocity is not None else None
            ),
            "truth_vy_mps": (
                truth_velocity[1] if truth_velocity is not None else None
            ),
            "truth_id": self.truth_id,
            "truth_source": self.truth_source,
            "truth_occluded": self.truth_occluded,
            "config_version": self.config_version,
        }
        for name, value in self.timings.to_dict().items():
            result[name] = value
        return result


def compute_config_version(
    config_dir: str | Path = "config",
    *,
    root: str | Path = PROJECT_ROOT,
) -> str:
    """对配置目录下全部 YAML 内容计算稳定 SHA-256 版本。"""

    directory = resolve_path(config_dir, root)
    if not directory.is_dir():
        raise ValueError(f"配置目录不存在：{directory}")
    digest = hashlib.sha256()
    for path in sorted(directory.glob("*.yaml")):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _parse_point(value: Any) -> tuple[float, float] | None:
    if value is None or isinstance(value, (str, bytes)):
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            x, y = float(value[0]), float(value[1])
        except (TypeError, ValueError):
            return None
        if math.isfinite(x) and math.isfinite(y):
            return (x, y)
    return None


def build_recording_rows(
    *,
    frame_id: int,
    timestamp_s: float,
    vehicles: Sequence[VehicleDetection] = (),
    tracks: Sequence[TrackState] = (),
    targets: Sequence[TargetState] = (),
    measurements: Sequence[WorldMeasurement] = (),
    timings: FrameTimings | None = None,
    config_version: str = "unknown",
    truth_by_track: Mapping[int, tuple[float, float]] | None = None,
    truth_velocity_by_track: Mapping[int, tuple[float, float]] | None = None,
    truth_ids: Mapping[int, str] | None = None,
    truth_occluded: Mapping[int, bool] | None = None,
    truth_source: str = "none",
    prediction_timed_out_ids: Sequence[int] = (),
) -> list[RecordingRow]:
    """组合当前帧各模块结果并生成记录行（所有轨迹均来自真实模块输出）。"""

    del vehicles  # 车辆框已由 TrackState/TargetState 关联；保留参数便于调用方传上下文。
    track_map = {item.track_id: item for item in tracks}
    target_map = {item.track_id: item for item in targets}
    measurement_map = {item.track_id: item for item in measurements}
    truth_by_track = dict(truth_by_track or {})
    truth_velocity_by_track = dict(truth_velocity_by_track or {})
    truth_ids = dict(truth_ids or {})
    truth_occluded = dict(truth_occluded or {})
    timed_out = {int(track_id) for track_id in prediction_timed_out_ids}
    all_track_ids = sorted(
        set(track_map) | set(target_map) | set(measurement_map)
    )
    if not all_track_ids:
        all_track_ids = [None]  # 空帧仍记录耗时/配置版本

    rows: list[RecordingRow] = []
    for track_id in all_track_ids:
        track = track_map.get(track_id) if track_id is not None else None
        target = target_map.get(track_id) if track_id is not None else None
        measurement = (
            measurement_map.get(track_id) if track_id is not None else None
        )
        raw_xy = (
            measurement.xy_m
            if measurement is not None and measurement.valid
            else (target.raw_xy_m if target is not None else None)
        )
        estimate_xy = target.xy_m if target is not None else None
        is_predicted = target.is_predicted if target is not None else None
        accepted = bool(
            raw_xy is not None
            and target is not None
            and not target.is_predicted
        )
        bbox = (
            target.bbox_xyxy
            if target is not None
            else (track.bbox_xyxy if track is not None else None)
        )
        robot_id = (
            target.robot_id
            if target is not None and target.robot_id is not None
            else (track.robot_id if track is not None else None)
        )
        lifecycle = (
            target.lifecycle
            if target is not None
            else (track.lifecycle if track is not None else None)
        )
        truth = (
            _parse_point(truth_by_track.get(track_id))
            if track_id is not None
            else None
        )
        truth_velocity = (
            _parse_point(truth_velocity_by_track.get(track_id))
            if track_id is not None
            else None
        )
        source = str(truth_source).strip() if truth is not None else "none"
        if not source:
            source = "none"
        rows.append(
            RecordingRow(
                frame_id=int(frame_id),
                timestamp_s=float(timestamp_s),
                track_id=track_id,
                robot_id=robot_id,
                bbox_xyxy=tuple(bbox) if bbox is not None else None,
                raw_xy_m=raw_xy,
                xy_m=estimate_xy,
                velocity_mps=target.velocity_mps if target is not None else None,
                covariance=(
                    target.covariance.tolist()
                    if target is not None and target.covariance is not None
                    else None
                ),
                is_predicted=is_predicted,
                measurement_accepted=accepted,
                prediction_timed_out=bool(
                    track_id is not None
                    and (
                        track_id in timed_out
                        or (
                            is_predicted is True
                            and estimate_xy is None
                        )
                    )
                ),
                lifecycle=lifecycle,
                measurement_reject_reason=(
                    measurement.reject_reason
                    if measurement is not None
                    else None
                ),
                truth_xy_m=truth,
                truth_velocity_mps=truth_velocity,
                truth_id=(
                    truth_ids.get(track_id) if track_id is not None else None
                ),
                truth_source=source,
                truth_occluded=(
                    bool(truth_occluded[track_id])
                    if track_id is not None and track_id in truth_occluded
                    else None
                ),
                timings=timings or FrameTimings(),
                config_version=config_version,
            )
        )
    return rows


class TraceRecorder:
    """线程安全、原子落盘的 JSONL 记录器。"""

    def __init__(
        self,
        path: str | Path,
        *,
        config_version: str = "unknown",
        truth_source: str = "none",
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        self.config_version = str(config_version)
        self.truth_source = str(truth_source or "none")
        self._lock = threading.Lock()
        self._closed = False
        self._rows = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{self.path.name}.",
            suffix=".tmp",
            dir=self.path.parent,
        )
        self._temporary_path = Path(temporary)
        self._stream = os.fdopen(
            descriptor, "w", encoding="utf-8", newline="\n"
        )

    @property
    def rows_written(self) -> int:
        return self._rows

    def write_rows(self, rows: Sequence[RecordingRow]) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("TraceRecorder 已关闭")
            for row in rows:
                if not isinstance(row, RecordingRow):
                    raise TypeError("rows 只能包含 RecordingRow")
                payload = json.dumps(
                    row.to_dict(),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                self._stream.write(payload + "\n")
                self._rows += 1

    def record_frame(self, **kwargs: Any) -> list[RecordingRow]:
        kwargs.setdefault("config_version", self.config_version)
        kwargs.setdefault("truth_source", self.truth_source)
        rows = build_recording_rows(**kwargs)
        self.write_rows(rows)
        return rows

    def close(self) -> Path:
        with self._lock:
            if not self._closed:
                self._stream.flush()
                os.fsync(self._stream.fileno())
                self._stream.close()
                os.replace(self._temporary_path, self.path)
                self._closed = True
            return self.path

    def abort(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._stream.close()
            try:
                self._temporary_path.unlink()
            except FileNotFoundError:
                pass
            self._closed = True

    def __enter__(self) -> TraceRecorder:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()
