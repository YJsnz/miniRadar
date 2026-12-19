"""目标遮挡与预测时长跟踪。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable


@dataclass(frozen=True)
class OcclusionConfig:
    max_predict_s: float = 0.5

    def __post_init__(self) -> None:
        value = float(self.max_predict_s)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("max_predict_s 必须是非负有限数")
        object.__setattr__(self, "max_predict_s", value)


@dataclass(frozen=True)
class OcclusionState:
    track_id: int
    first_seen_s: float
    last_matched_s: float
    last_seen_s: float
    missed_duration_s: float
    predicted_duration_s: float
    occluded: bool
    expired: bool


class OcclusionManager:
    """维护每条轨迹最后一次实测更新与当前预测持续时间。"""

    def __init__(self, config: OcclusionConfig | None = None) -> None:
        self.config = config or OcclusionConfig()
        self._records: dict[int, dict[str, float]] = {}

    def observe_match(self, track_id: int, timestamp_s: float) -> OcclusionState:
        track_id = int(track_id)
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("timestamp_s 必须是非负有限数")
        record = self._records.get(track_id)
        if record is None:
            self._records[track_id] = {
                "first_seen": timestamp,
                "last_matched": timestamp,
                "last_seen": timestamp,
            }
        else:
            if timestamp < record["last_seen"] - 1e-9:
                raise ValueError("时间戳必须单调递增")
            record["last_matched"] = timestamp
            record["last_seen"] = timestamp
        return self.state(track_id, timestamp)

    def observe_miss(self, track_id: int, timestamp_s: float) -> OcclusionState | None:
        track_id = int(track_id)
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("timestamp_s 必须是非负有限数")
        record = self._records.get(track_id)
        if record is None:
            return None
        if timestamp < record["last_seen"] - 1e-9:
            raise ValueError("时间戳必须单调递增")
        record["last_seen"] = timestamp
        return self.state(track_id, timestamp)

    def state(self, track_id: int, timestamp_s: float) -> OcclusionState | None:
        record = self._records.get(int(track_id))
        if record is None:
            return None
        timestamp = float(timestamp_s)
        predicted_duration = max(0.0, timestamp - record["last_matched"])
        missed_duration = max(0.0, timestamp - record["last_seen"])
        expired = predicted_duration > self.config.max_predict_s + 1e-12
        return OcclusionState(
            track_id=int(track_id),
            first_seen_s=record["first_seen"],
            last_matched_s=record["last_matched"],
            last_seen_s=record["last_seen"],
            missed_duration_s=missed_duration,
            predicted_duration_s=predicted_duration,
            occluded=predicted_duration > 1e-12 and not expired,
            expired=expired,
        )

    def remove(self, track_id: int) -> None:
        self._records.pop(int(track_id), None)

    def prune(self, active_track_ids: Iterable[int]) -> None:
        active = {int(track_id) for track_id in active_track_ids}
        for track_id in list(self._records):
            if track_id not in active:
                self._records.pop(track_id, None)

    def clear(self) -> None:
        self._records.clear()


__all__ = ["OcclusionConfig", "OcclusionManager", "OcclusionState"]
