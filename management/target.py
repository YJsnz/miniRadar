"""按轨迹整合世界坐标估计、遮挡状态和目标输出。"""

from __future__ import annotations

from collections import deque
import math
from typing import Iterable, Mapping, Sequence

from core.types import TargetState, TrackState, WorldMeasurement
from estimation.estimator import EstimatorError, WorldEstimator
from estimation.world_kalman import WorldKalmanConfig
from .occlusion import OcclusionConfig, OcclusionManager


class TargetManagerError(RuntimeError):
    """目标管理输入或时间戳错误。"""


class TargetManager:
    """维护每条 track_id 的世界滤波器、历史轨迹与 TargetState。"""

    def __init__(
        self,
        config: WorldKalmanConfig | Mapping[str, object] | None = None,
        *,
        map_width_m: float = 8.0,
        map_height_m: float = 8.0,
        history_limit: int = 300,
    ) -> None:
        if isinstance(config, WorldKalmanConfig):
            kalman_config = config
        elif config is None:
            kalman_config = WorldKalmanConfig()
        else:
            kalman_config = WorldKalmanConfig.from_mapping(config)
        if map_width_m <= 0.0 or map_height_m <= 0.0:
            raise ValueError("map_width_m 和 map_height_m 必须大于 0")
        if history_limit < 1:
            raise ValueError("history_limit 必须大于 0")
        self.kalman_config = kalman_config
        self.map_width_m = float(map_width_m)
        self.map_height_m = float(map_height_m)
        self.history_limit = int(history_limit)
        self.estimator = WorldEstimator(kalman_config)
        self.occlusion = OcclusionManager(
            OcclusionConfig(max_predict_s=kalman_config.max_predict_s)
        )
        self._history: dict[int, deque[tuple[float, float]]] = {}
        self._last_targets: dict[int, TargetState] = {}

    def reset(self) -> None:
        self.estimator.clear()
        self.occlusion.clear()
        self._history.clear()
        self._last_targets.clear()

    def remove(self, track_id: int) -> None:
        track_id = int(track_id)
        self.estimator.remove(track_id)
        self.occlusion.remove(track_id)
        self._history.pop(track_id, None)
        self._last_targets.pop(track_id, None)

    def history(self, track_id: int) -> list[tuple[float, float]]:
        return list(self._history.get(int(track_id), ()))

    def histories(self) -> dict[int, list[tuple[float, float]]]:
        return {track_id: list(points) for track_id, points in self._history.items()}

    def last_targets(self) -> dict[int, TargetState]:
        return dict(self._last_targets)

    def _clamp_bounds(self) -> tuple[float, float, float, float]:
        return (0.0, self.map_width_m, 0.0, self.map_height_m)

    def _append_history(self, track_id: int, xy_m: tuple[float, float]) -> None:
        trail = self._history.get(track_id)
        if trail is None:
            trail = deque(maxlen=self.history_limit)
            self._history[track_id] = trail
        if trail:
            last_x, last_y = trail[-1]
            if abs(last_x - xy_m[0]) <= 1e-9 and abs(last_y - xy_m[1]) <= 1e-9:
                return
        trail.append(xy_m)

    def step(
        self,
        track_states: Sequence[TrackState],
        measurements: Sequence[WorldMeasurement] | Mapping[int, WorldMeasurement],
        timestamp_s: float,
    ) -> list[TargetState]:
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise TargetManagerError("timestamp_s 必须是非负有限数")
        unique_tracks: dict[int, TrackState] = {}
        for state in track_states:
            if state.lifecycle == "deleted":
                continue
            if state.track_id in unique_tracks:
                raise TargetManagerError(f"重复的 track_id：{state.track_id}")
            unique_tracks[state.track_id] = state

        active_ids = set(unique_tracks)
        self.estimator.prune(active_ids)
        self.occlusion.prune(active_ids)
        for track_id in list(self._history):
            if track_id not in active_ids:
                self._history.pop(track_id, None)
                self._last_targets.pop(track_id, None)

        measurement_map: dict[int, WorldMeasurement]
        if isinstance(measurements, Mapping):
            measurement_map = {int(k): v for k, v in measurements.items()}
        else:
            measurement_map = {}
            for measurement in measurements:
                if measurement.track_id in measurement_map:
                    raise TargetManagerError(
                        f"同一帧出现重复测量 track_id={measurement.track_id}"
                    )
                measurement_map[measurement.track_id] = measurement

        for track_id, measurement in measurement_map.items():
            if track_id not in active_ids:
                continue
            if abs(measurement.timestamp_s - timestamp) > 1e-9:
                raise TargetManagerError(
                    f"测量时间戳 {measurement.timestamp_s} 与帧时间戳 {timestamp} 不一致"
                )

        # 所有已有滤波器先推进到当前帧，且每条轨迹只预测一次。
        for track_id in sorted(active_ids):
            try:
                self.estimator.predict(track_id, timestamp)
            except EstimatorError as error:
                raise TargetManagerError(str(error)) from error

        targets: list[TargetState] = []
        clamp = self._clamp_bounds() if self.kalman_config.clamp_in_field else None

        for track_id in sorted(active_ids):
            track = unique_tracks[track_id]
            measurement = measurement_map.get(track_id)
            measurement_present = measurement is not None
            accepted = False
            reason: str | None = None
            mahalanobis_sq: float | None = None

            if measurement is not None:
                if measurement.valid and measurement.xy_m is not None:
                    try:
                        outcome = self.estimator.update_measurement(
                            track_id, timestamp, measurement.xy_m
                        )
                    except EstimatorError as error:
                        raise TargetManagerError(str(error)) from error
                    accepted = outcome.accepted
                    reason = outcome.reason
                    mahalanobis_sq = outcome.mahalanobis_sq
                else:
                    reason = measurement.reject_reason or "invalid_measurement"

            if accepted:
                self.occlusion.observe_match(track_id, timestamp)
            else:
                self.occlusion.observe_miss(track_id, timestamp)

            try:
                snapshot = self.estimator.estimate(
                    track_id,
                    timestamp,
                    clamp_bounds=clamp,
                )
            except EstimatorError as error:
                raise TargetManagerError(str(error)) from error

            xy_out: tuple[float, float] | None = None
            velocity_out: tuple[float, float] | None = None
            covariance_out = None
            prediction_age = 0.0
            is_predicted = False
            if snapshot is not None:
                prediction_age = (
                    snapshot.prediction_age_s
                    if math.isfinite(snapshot.prediction_age_s)
                    else 0.0
                )
                is_predicted = bool(snapshot.is_predicted)
                if snapshot.valid:
                    xy_out = snapshot.xy_m
                    velocity_out = snapshot.velocity_mps
                    covariance_out = snapshot.covariance
                if reason is None and snapshot.reason in {
                    "prediction_timeout",
                    "gap_reset",
                    "uninitialized",
                }:
                    reason = snapshot.reason

            raw_out = None
            if (
                self.kalman_config.keep_raw_measurement
                and measurement is not None
                and measurement.valid
                and measurement.xy_m is not None
            ):
                raw_out = measurement.xy_m
            if accepted:
                # 更新成功后输出位置不再是纯预测。
                is_predicted = False
                reason = None

            target = TargetState(
                track_id=track_id,
                robot_id=track.robot_id,
                bbox_xyxy=track.bbox_xyxy,
                raw_xy_m=raw_out,
                xy_m=xy_out,
                velocity_mps=velocity_out,
                covariance=covariance_out,
                timestamp_s=timestamp,
                is_predicted=is_predicted,
                lifecycle=str(track.lifecycle),
                measurement_present=measurement_present,
                measurement_accepted=accepted,
                reject_reason=None if accepted else reason,
                mahalanobis_sq=mahalanobis_sq,
                prediction_age_s=prediction_age,
            )
            self._last_targets[track_id] = target
            if xy_out is not None:
                self._append_history(track_id, xy_out)
            targets.append(target)
        return targets


__all__ = ["TargetManager", "TargetManagerError"]
