"""按 track_id 管理世界坐标卡尔曼滤波器的高层估计器。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .world_kalman import (
    WorldKalmanConfig,
    WorldKalmanError,
    WorldKalmanFilter,
)


class EstimatorError(RuntimeError):
    """估计器时间、轨迹或测量输入错误。"""


@dataclass(frozen=True)
class EstimateOutcome:
    """一次测量更新尝试的结果。"""

    track_id: int
    timestamp_s: float
    accepted: bool
    reason: str | None
    mahalanobis_sq: float | None
    initialized: bool
    filter: WorldKalmanFilter | None


@dataclass(frozen=True)
class EstimateSnapshot:
    """某时间戳对外发布的目标估计状态。"""

    track_id: int
    timestamp_s: float
    valid: bool
    xy_m: tuple[float, float] | None
    velocity_mps: tuple[float, float] | None
    covariance: np.ndarray | None
    is_predicted: bool
    prediction_age_s: float
    reason: str | None = None


def _finite_xy(xy_m: Sequence[float]) -> tuple[float, float]:
    if (
        not isinstance(xy_m, Sequence)
        or isinstance(xy_m, (str, bytes))
        or len(xy_m) != 2
    ):
        raise EstimatorError("xy_m 必须包含两个数值")
    x, y = float(xy_m[0]), float(xy_m[1])
    if not math.isfinite(x) or not math.isfinite(y):
        raise EstimatorError("xy_m 必须是有限数值")
    return x, y


class WorldEstimator:
    """每条轨迹独立滤波，处理长间隔重置和预测时限。"""

    def __init__(self, config: WorldKalmanConfig | Mapping[str, Any] | None = None) -> None:
        if isinstance(config, WorldKalmanConfig):
            self.config = config
        elif config is None:
            self.config = WorldKalmanConfig()
        else:
            self.config = WorldKalmanConfig.from_mapping(config)
        self._filters: dict[int, WorldKalmanFilter] = {}
        self._last_outputs: dict[int, EstimateSnapshot] = {}

    @property
    def active_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self._filters))

    def has_filter(self, track_id: int) -> bool:
        return track_id in self._filters

    def get_filter(self, track_id: int) -> WorldKalmanFilter | None:
        return self._filters.get(track_id)

    def remove(self, track_id: int) -> None:
        self._filters.pop(track_id, None)
        self._last_outputs.pop(track_id, None)

    def prune(self, active_track_ids: Iterable[int]) -> list[int]:
        """清理已被跟踪器删除的轨迹滤波器，返回被清理的 track_id。"""
        active = {int(track_id) for track_id in active_track_ids}
        removed = [track_id for track_id in self._filters if track_id not in active]
        for track_id in removed:
            self.remove(track_id)
        return removed

    def clear(self) -> None:
        self._filters.clear()
        self._last_outputs.clear()

    def _predict_filter(
        self,
        track_id: int,
        timestamp_s: float,
    ) -> WorldKalmanFilter | None:
        filter_obj = self._filters.get(track_id)
        if filter_obj is None:
            return None
        last_timestamp = filter_obj.last_timestamp_s
        if last_timestamp is None:
            self.remove(track_id)
            return None
        gap = timestamp_s - last_timestamp
        if gap < -1e-9:
            raise EstimatorError(
                f"track {track_id} 时间戳倒退：{timestamp_s} < {last_timestamp}"
            )
        if abs(gap) <= 1e-12:
            return filter_obj
        # 不可预测的长间隔直接销毁旧滤波器，下一次有效测量重新初始化。
        if gap > self.config.max_dt_s or (
            self.config.reset_after_gap_s > 0.0
            and gap > self.config.reset_after_gap_s
        ):
            self.remove(track_id)
            return None
        try:
            filter_obj.predict(timestamp_s)
        except WorldKalmanError as error:
            self.remove(track_id)
            raise EstimatorError(
                f"track {track_id} 预测失败，已重建滤波器：{error}"
            ) from error
        return filter_obj

    def predict(
        self,
        track_id: int,
        timestamp_s: float,
    ) -> WorldKalmanFilter | None:
        """把已有滤波器推进到当前帧；同一时间戳重复调用不会重复预测。"""
        return self._predict_filter(int(track_id), float(timestamp_s))

    def predict_active(
        self,
        active_track_ids: Iterable[int],
        timestamp_s: float,
    ) -> None:
        active = {int(track_id) for track_id in active_track_ids}
        self.prune(active)
        for track_id in sorted(active):
            self._predict_filter(track_id, float(timestamp_s))

    def update_measurement(
        self,
        track_id: int,
        timestamp_s: float,
        xy_m: Sequence[float],
    ) -> EstimateOutcome:
        """用当前帧真实匹配测量初始化或更新对应轨迹滤波器。"""
        track_id = int(track_id)
        timestamp_s = float(timestamp_s)
        if not math.isfinite(timestamp_s) or timestamp_s < 0.0:
            raise EstimatorError("timestamp_s 必须是非负有限数")
        xy = _finite_xy(xy_m)
        filter_obj = self._filters.get(track_id)
        if filter_obj is not None:
            if filter_obj.last_timestamp_s is not None and timestamp_s < filter_obj.last_timestamp_s - 1e-9:
                raise EstimatorError(
                    f"track {track_id} 时间戳倒退：{timestamp_s} < {filter_obj.last_timestamp_s}"
                )
            if filter_obj.last_timestamp_s is not None and timestamp_s > filter_obj.last_timestamp_s + 1e-12:
                filter_obj = self._predict_filter(track_id, timestamp_s)
        if filter_obj is None:
            new_filter = WorldKalmanFilter(self.config)
            try:
                new_filter.initialize(timestamp_s, xy)
            except (ValueError, WorldKalmanError) as error:
                raise EstimatorError(f"初始化 track {track_id} 滤波器失败：{error}") from error
            self._filters[track_id] = new_filter
            return EstimateOutcome(
                track_id=track_id,
                timestamp_s=timestamp_s,
                accepted=True,
                reason="initialized",
                mahalanobis_sq=None,
                initialized=True,
                filter=new_filter,
            )

        if (
            filter_obj.last_update_timestamp_s is not None
            and abs(timestamp_s - filter_obj.last_update_timestamp_s) <= 1e-12
        ):
            raise EstimatorError(
                f"track {track_id} 在时间戳 {timestamp_s} 已更新，不能重复更新同一帧"
            )
        try:
            update = filter_obj.update(xy, gate=True)
        except (ValueError, WorldKalmanError) as error:
            raise EstimatorError(f"更新 track {track_id} 滤波器失败：{error}") from error
        return EstimateOutcome(
            track_id=track_id,
            timestamp_s=timestamp_s,
            accepted=update.accepted,
            reason=update.reason,
            mahalanobis_sq=update.mahalanobis_sq,
            initialized=False,
            filter=filter_obj,
        )

    def estimate(
        self,
        track_id: int,
        timestamp_s: float,
        *,
        clamp_bounds: tuple[float, float, float, float] | None = None,
    ) -> EstimateSnapshot | None:
        """返回当前时间戳可发布的状态；超过预测时限时坐标为空。"""
        track_id = int(track_id)
        timestamp_s = float(timestamp_s)
        if not math.isfinite(timestamp_s) or timestamp_s < 0.0:
            raise EstimatorError("timestamp_s 必须是非负有限数")
        filter_obj = self._filters.get(track_id)
        if filter_obj is None:
            snapshot = EstimateSnapshot(
                track_id=track_id,
                timestamp_s=timestamp_s,
                valid=False,
                xy_m=None,
                velocity_mps=None,
                covariance=None,
                is_predicted=False,
                prediction_age_s=0.0,
                reason="uninitialized",
            )
            self._last_outputs[track_id] = snapshot
            return snapshot
        if filter_obj.last_timestamp_s is not None and timestamp_s > filter_obj.last_timestamp_s + 1e-12:
            filter_obj = self._predict_filter(track_id, timestamp_s)
            if filter_obj is None:
                snapshot = EstimateSnapshot(
                    track_id=track_id,
                    timestamp_s=timestamp_s,
                    valid=False,
                    xy_m=None,
                    velocity_mps=None,
                    covariance=None,
                    is_predicted=False,
                    prediction_age_s=self.config.max_predict_s,
                    reason="gap_reset",
                )
                self._last_outputs[track_id] = snapshot
                return snapshot
        if filter_obj.last_timestamp_s is None or filter_obj.last_update_timestamp_s is None:
            raise EstimatorError(f"track {track_id} 滤波器时间戳不完整")
        if timestamp_s < filter_obj.last_timestamp_s - 1e-9:
            raise EstimatorError(
                f"track {track_id} 估计时间戳倒退：{timestamp_s}"
            )
        prediction_age = max(0.0, timestamp_s - filter_obj.last_update_timestamp_s)
        is_predicted = prediction_age > 1e-12
        if prediction_age > self.config.max_predict_s + 1e-12:
            snapshot = EstimateSnapshot(
                track_id=track_id,
                timestamp_s=timestamp_s,
                valid=False,
                xy_m=None,
                velocity_mps=None,
                covariance=None,
                is_predicted=True,
                prediction_age_s=prediction_age,
                reason="prediction_timeout",
            )
            self._last_outputs[track_id] = snapshot
            return snapshot

        state = filter_obj.state
        xy = (float(state[0]), float(state[1]))
        if clamp_bounds is not None and self.config.clamp_in_field:
            xmin, xmax, ymin, ymax = clamp_bounds
            xy = (
                min(max(xy[0], xmin), xmax),
                min(max(xy[1], ymin), ymax),
            )
        velocity = (float(state[2]), float(state[3]))
        covariance = (
            filter_obj.covariance.copy() if self.config.publish_covariance else None
        )
        snapshot = EstimateSnapshot(
            track_id=track_id,
            timestamp_s=timestamp_s,
            valid=True,
            xy_m=xy,
            velocity_mps=velocity,
            covariance=covariance,
            is_predicted=is_predicted,
            prediction_age_s=prediction_age,
            reason="predicted" if is_predicted else None,
        )
        self._last_outputs[track_id] = snapshot
        return snapshot

    def last_output(self, track_id: int) -> EstimateSnapshot | None:
        return self._last_outputs.get(int(track_id))

    def debug_filters(self) -> dict[int, WorldKalmanFilter]:
        return {track_id: filter_obj for track_id, filter_obj in self._filters.items()}


__all__ = [
    "EstimateOutcome",
    "EstimateSnapshot",
    "EstimatorError",
    "WorldEstimator",
]
