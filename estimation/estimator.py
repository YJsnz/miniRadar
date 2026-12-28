"""按 track_id 管理世界坐标估计、遮挡预测、超时和恢复重初始化。

输入滤波器更新的只能是 localization 在当前帧真实检测框上生成的
``WorldMeasurement``。跟踪器的预测框只用于 TargetState 展示，本模块不会把
任何预测框投影成测量。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from core.config import WorldKalmanConfig
from core.types import Point2D, TargetState, TrackState, WorldMeasurement

from .world_kalman import WorldKalmanFilter


@dataclass(frozen=True, slots=True)
class WorldEstimate:
    """世界滤波输出及调试诊断；无有效测量时 ``raw_xy_m`` 为 ``None``。"""

    track_id: int
    raw_xy_m: Point2D | None
    xy_m: Point2D | None
    velocity_mps: Point2D | None
    covariance: NDArray[np.float64] | None
    timestamp_s: float
    is_predicted: bool
    lifecycle: str
    missed_time_s: float
    prediction_timed_out: bool
    measurement_accepted: bool
    gate_rejected: bool
    reinitialized: bool
    reject_reason: str | None
    innovation_m: Point2D | None
    mahalanobis_sq: float | None
    gate_mahalanobis_sq: float | None
    gain: NDArray[np.float64] | None

    def to_target_state(self, track_state: TrackState) -> TargetState:
        """组合跟踪器元数据，生成本帧对外 TargetState。"""

        if track_state.track_id != self.track_id:
            raise ValueError("TrackState.track_id 与世界估计不一致")
        return TargetState(
            track_id=self.track_id,
            robot_id=track_state.robot_id,
            bbox_xyxy=track_state.bbox_xyxy,
            raw_xy_m=self.raw_xy_m,
            xy_m=self.xy_m,
            velocity_mps=self.velocity_mps if self.xy_m is not None else None,
            covariance=self.covariance if self.xy_m is not None else None,
            timestamp_s=self.timestamp_s,
            is_predicted=self.is_predicted,
            lifecycle=self.lifecycle,
        )


class WorldTrackEstimator:
    """单条 track_id 的世界坐标估计器。"""

    def __init__(
        self,
        track_id: int,
        config: WorldKalmanConfig | None = None,
    ) -> None:
        if isinstance(track_id, bool) or not isinstance(track_id, int) or track_id < 0:
            raise ValueError("track_id 必须是非负整数")
        self.track_id = track_id
        self.config = config or WorldKalmanConfig()
        self._filter: WorldKalmanFilter | None = None
        self._last_timestamp_s: float | None = None
        self._last_accepted_timestamp_s: float | None = None
        self._missed_time_s = 0.0
        self._lifecycle = "tentative"

    @property
    def initialized(self) -> bool:
        return self._filter is not None

    @property
    def filter(self) -> WorldKalmanFilter | None:
        return self._filter

    def reset_filter(self) -> None:
        self._filter = None
        self._last_timestamp_s = None
        self._last_accepted_timestamp_s = None
        self._missed_time_s = 0.0
        self._lifecycle = "tentative"

    @staticmethod
    def _validate_timestamp(timestamp_s: float) -> float:
        if (
            isinstance(timestamp_s, bool)
            or not isinstance(timestamp_s, (int, float))
            or not math.isfinite(float(timestamp_s))
            or timestamp_s < 0.0
        ):
            raise ValueError("timestamp_s 必须是非负有限数值")
        return float(timestamp_s)

    def _empty_estimate(
        self,
        timestamp: float,
        *,
        reason: str,
        reinitialized: bool = False,
    ) -> WorldEstimate:
        covariance = (
            self._filter.covariance if self._filter is not None else None
        )
        return WorldEstimate(
            track_id=self.track_id,
            raw_xy_m=None,
            xy_m=None,
            velocity_mps=None,
            covariance=covariance,
            timestamp_s=timestamp,
            is_predicted=True,
            lifecycle=self._lifecycle,
            missed_time_s=self._missed_time_s,
            prediction_timed_out=bool(
                self._filter is not None
                and self._missed_time_s > self.config.max_predict_s
            ),
            measurement_accepted=False,
            gate_rejected=False,
            reinitialized=reinitialized,
            reject_reason=reason,
            innovation_m=None,
            mahalanobis_sq=None,
            gate_mahalanobis_sq=None,
            gain=None,
        )

    def step(
        self,
        measurement: WorldMeasurement | None,
        timestamp_s: float,
    ) -> WorldEstimate:
        """处理一帧；每个时间戳最多推进一次，缺失测量只预测不更新。"""

        timestamp = self._validate_timestamp(timestamp_s)
        if self._last_timestamp_s is not None and timestamp <= self._last_timestamp_s:
            raise ValueError(
                f"timestamp_s 必须严格递增：{timestamp} <= {self._last_timestamp_s}"
            )
        if measurement is not None:
            if not isinstance(measurement, WorldMeasurement):
                raise TypeError("measurement 必须是 WorldMeasurement 或 None")
            if measurement.track_id != self.track_id:
                raise ValueError(
                    f"WorldMeasurement.track_id={measurement.track_id} 与当前 "
                    f"track_id={self.track_id} 不一致"
                )
            if not math.isclose(
                measurement.timestamp_s,
                timestamp,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise ValueError("WorldMeasurement 与当前帧时间戳不一致")

        valid_measurement = bool(
            measurement is not None
            and measurement.valid
            and measurement.xy_m is not None
        )
        raw_xy = measurement.xy_m if valid_measurement else None

        # 还没有滤波器：只能由当前帧有效真实测量初始化。
        if self._filter is None:
            self._last_timestamp_s = timestamp
            if not valid_measurement:
                reason = (
                    measurement.reject_reason
                    if measurement is not None and measurement.reject_reason
                    else "尚无真实世界测量"
                )
                self._lifecycle = "tentative"
                return self._empty_estimate(timestamp, reason=reason)
            assert raw_xy is not None
            self._filter = WorldKalmanFilter(raw_xy, self.config)
            self._last_accepted_timestamp_s = timestamp
            self._missed_time_s = 0.0
            self._lifecycle = "confirmed"
            return WorldEstimate(
                track_id=self.track_id,
                raw_xy_m=raw_xy,
                xy_m=self._filter.xy_m,
                velocity_mps=self._filter.velocity_mps,
                covariance=self._filter.covariance,
                timestamp_s=timestamp,
                is_predicted=False,
                lifecycle=self._lifecycle,
                missed_time_s=0.0,
                prediction_timed_out=False,
                measurement_accepted=True,
                gate_rejected=False,
                reinitialized=False,
                reject_reason=None,
                innovation_m=(0.0, 0.0),
                mahalanobis_sq=0.0,
                gate_mahalanobis_sq=self.config.gate_mahalanobis_sq,
                gain=np.zeros((4, 2), dtype=np.float64),
            )

        assert self._last_timestamp_s is not None
        assert self._last_accepted_timestamp_s is not None
        dt = timestamp - self._last_timestamp_s
        gap_since_accepted = timestamp - self._last_accepted_timestamp_s

        # 长时间丢失后的有效观测不复用旧速度，直接以测量重新初始化。
        if (
            valid_measurement
            and gap_since_accepted > self.config.max_predict_s
        ):
            assert raw_xy is not None
            self._filter.reinitialize(raw_xy)
            self._last_timestamp_s = timestamp
            self._last_accepted_timestamp_s = timestamp
            self._missed_time_s = 0.0
            self._lifecycle = "confirmed"
            return WorldEstimate(
                track_id=self.track_id,
                raw_xy_m=raw_xy,
                xy_m=self._filter.xy_m,
                velocity_mps=self._filter.velocity_mps,
                covariance=self._filter.covariance,
                timestamp_s=timestamp,
                is_predicted=False,
                lifecycle=self._lifecycle,
                missed_time_s=0.0,
                prediction_timed_out=False,
                measurement_accepted=True,
                gate_rejected=False,
                reinitialized=True,
                reject_reason="丢失超过预测时限，已按恢复测量重新初始化",
                innovation_m=None,
                mahalanobis_sq=None,
                gate_mahalanobis_sq=self.config.gate_mahalanobis_sq,
                gain=np.zeros((4, 2), dtype=np.float64),
            )

        self._filter.predict(dt)
        self._missed_time_s += dt
        self._last_timestamp_s = timestamp

        if valid_measurement:
            assert raw_xy is not None
            update = self._filter.update_xy(raw_xy)
            if update.accepted:
                self._last_accepted_timestamp_s = timestamp
                self._missed_time_s = 0.0
                self._lifecycle = "confirmed"
                return WorldEstimate(
                    track_id=self.track_id,
                    raw_xy_m=raw_xy,
                    xy_m=self._filter.xy_m,
                    velocity_mps=self._filter.velocity_mps,
                    covariance=self._filter.covariance,
                    timestamp_s=timestamp,
                    is_predicted=False,
                    lifecycle=self._lifecycle,
                    missed_time_s=0.0,
                    prediction_timed_out=False,
                    measurement_accepted=True,
                    gate_rejected=False,
                    reinitialized=False,
                    reject_reason=None,
                    innovation_m=update.innovation_m,
                    mahalanobis_sq=update.mahalanobis_sq,
                    gate_mahalanobis_sq=update.gate_mahalanobis_sq,
                    gain=update.gain,
                )
            timed_out = self._missed_time_s > self.config.max_predict_s
            self._lifecycle = "lost"
            return WorldEstimate(
                track_id=self.track_id,
                raw_xy_m=raw_xy,
                xy_m=None if timed_out else self._filter.xy_m,
                velocity_mps=None if timed_out else self._filter.velocity_mps,
                covariance=self._filter.covariance,
                timestamp_s=timestamp,
                is_predicted=True,
                lifecycle=self._lifecycle,
                missed_time_s=self._missed_time_s,
                prediction_timed_out=timed_out,
                measurement_accepted=False,
                gate_rejected=True,
                reinitialized=False,
                reject_reason=update.reason,
                innovation_m=update.innovation_m,
                mahalanobis_sq=update.mahalanobis_sq,
                gate_mahalanobis_sq=update.gate_mahalanobis_sq,
                gain=update.gain,
            )

        timed_out = self._missed_time_s > self.config.max_predict_s
        self._lifecycle = "lost"
        reason = (
            measurement.reject_reason
            if measurement is not None and measurement.reject_reason
            else "遮挡或未匹配，仅预测"
        )
        return WorldEstimate(
            track_id=self.track_id,
            raw_xy_m=None,
            xy_m=None if timed_out else self._filter.xy_m,
            velocity_mps=None if timed_out else self._filter.velocity_mps,
            covariance=self._filter.covariance,
            timestamp_s=timestamp,
            is_predicted=True,
            lifecycle=self._lifecycle,
            missed_time_s=self._missed_time_s,
            prediction_timed_out=timed_out,
            measurement_accepted=False,
            gate_rejected=False,
            reinitialized=False,
            reject_reason=reason,
            innovation_m=None,
            mahalanobis_sq=None,
            gate_mahalanobis_sq=None,
            gain=None,
        )


class WorldEstimator:
    """按 track_id 集合管理 WorldTrackEstimator，并清理已删除轨迹。"""

    def __init__(self, config: WorldKalmanConfig | None = None) -> None:
        self.config = config or WorldKalmanConfig()
        self.tracks: dict[int, WorldTrackEstimator] = {}

    def ensure(self, track_id: int) -> WorldTrackEstimator:
        if track_id not in self.tracks:
            self.tracks[track_id] = WorldTrackEstimator(track_id, self.config)
        return self.tracks[track_id]

    def remove_track(self, track_id: int) -> None:
        """轨迹删除时同步清理对应世界滤波器。"""

        self.tracks.pop(track_id, None)

    def reset(self) -> None:
        self.tracks.clear()

    def estimate(
        self,
        measurements: Sequence[WorldMeasurement],
        timestamp_s: float,
        *,
        active_track_ids: Sequence[int] = (),
    ) -> list[WorldEstimate]:
        if not isinstance(measurements, Sequence) or isinstance(
            measurements, (str, bytes)
        ):
            raise ValueError("measurements 必须是 WorldMeasurement 序列")
        if not all(isinstance(item, WorldMeasurement) for item in measurements):
            raise ValueError("measurements 只能包含 WorldMeasurement")
        timestamp = WorldTrackEstimator._validate_timestamp(timestamp_s)
        measurement_by_track: dict[int, WorldMeasurement] = {}
        for measurement in measurements:
            if measurement.track_id in measurement_by_track:
                raise ValueError(
                    f"同一帧存在重复 track_id 测量：{measurement.track_id}"
                )
            if not math.isclose(
                measurement.timestamp_s,
                timestamp,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise ValueError("测量时间戳与当前估计时间不一致")
            measurement_by_track[measurement.track_id] = measurement
        active = {
            int(track_id)
            for track_id in active_track_ids
        }
        if any(track_id < 0 for track_id in active):
            raise ValueError("active_track_ids 不能包含负数")
        all_track_ids = sorted(
            set(self.tracks) | set(measurement_by_track) | active
        )
        estimates = []
        for track_id in all_track_ids:
            estimator = self.ensure(track_id)
            estimates.append(
                estimator.step(measurement_by_track.get(track_id), timestamp)
            )
        return estimates

    @staticmethod
    def _normalize_track_states(
        track_states: Mapping[int, TrackState] | Sequence[TrackState],
    ) -> dict[int, TrackState]:
        if isinstance(track_states, Mapping):
            pairs = [
                (int(track_id), state)
                for track_id, state in track_states.items()
            ]
        else:
            if not all(isinstance(state, TrackState) for state in track_states):
                raise TypeError("track_states 只能包含 TrackState")
            pairs = [(state.track_id, state) for state in track_states]
        mapping: dict[int, TrackState] = {}
        for track_id, state in pairs:
            if not isinstance(state, TrackState):
                raise TypeError("track_states 只能包含 TrackState")
            if track_id != state.track_id:
                raise ValueError("track_states 的键与 TrackState.track_id 不一致")
            mapping[track_id] = state
        return mapping

    def update(
        self,
        measurements: Sequence[WorldMeasurement],
        track_states: Mapping[int, TrackState] | Sequence[TrackState],
        timestamp_s: float,
    ) -> list[TargetState]:
        """生成 TargetState；bbox 只来自跟踪结果，绝不参与测量生成。"""

        mapping = self._normalize_track_states(track_states)
        if not isinstance(measurements, Sequence) or isinstance(
            measurements, (str, bytes)
        ):
            raise ValueError("measurements 必须是 WorldMeasurement 序列")
        if not all(
            isinstance(measurement, WorldMeasurement)
            for measurement in measurements
        ):
            raise ValueError("measurements 只能包含 WorldMeasurement")
        missing_tracks = sorted(
            {
                measurement.track_id
                for measurement in measurements
                if measurement.track_id not in mapping
            }
        )
        if missing_tracks:
            raise ValueError(
                f"世界测量缺少对应 TrackState：{missing_tracks}"
            )
        estimates = self.estimate(
            measurements,
            timestamp_s,
            active_track_ids=list(mapping),
        )
        return [
            estimate.to_target_state(mapping[estimate.track_id])
            for estimate in estimates
            if estimate.track_id in mapping
        ]
