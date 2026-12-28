"""轨迹生命周期状态机：``tentative → confirmed → lost → deleted``。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, TypeVar

from core.config import TrackerConfig


class TrackLifecycle(str, Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    DELETED = "deleted"


@dataclass(frozen=True, slots=True)
class LifecyclePolicy:
    min_hits: int = 3
    max_lost_s: float = 1.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.min_hits, bool)
            or not isinstance(self.min_hits, int)
            or self.min_hits < 1
        ):
            raise ValueError("min_hits 必须是正整数")
        if (
            isinstance(self.max_lost_s, bool)
            or not isinstance(self.max_lost_s, (int, float))
            or not math.isfinite(float(self.max_lost_s))
            or self.max_lost_s < 0
        ):
            raise ValueError("max_lost_s 必须是非负有限数值")
        object.__setattr__(self, "max_lost_s", float(self.max_lost_s))

    @classmethod
    def from_tracker_config(cls, config: TrackerConfig) -> LifecyclePolicy:
        return cls(min_hits=config.min_hits, max_lost_s=config.max_lost_s)


@dataclass(slots=True)
class LifecycleState:
    """单轨迹的生命周期计数与状态。"""

    policy: LifecyclePolicy
    state: TrackLifecycle = TrackLifecycle.TENTATIVE
    hits: int = 0
    age: int = 0
    missed_time_s: float = 0.0

    def on_matched(self) -> TrackLifecycle:
        if self.state is TrackLifecycle.DELETED:
            raise RuntimeError("已删除轨迹不能重新匹配，应创建新 track_id")
        self.age += 1
        self.hits += 1
        self.missed_time_s = 0.0
        if self.state in (TrackLifecycle.CONFIRMED, TrackLifecycle.LOST):
            self.state = TrackLifecycle.CONFIRMED
        elif self.hits >= self.policy.min_hits:
            self.state = TrackLifecycle.CONFIRMED
        else:
            self.state = TrackLifecycle.TENTATIVE
        return self.state

    def on_missed(self, dt: float) -> TrackLifecycle:
        if (
            isinstance(dt, bool)
            or not isinstance(dt, (int, float))
            or not math.isfinite(float(dt))
            or dt <= 0.0
        ):
            raise ValueError("生命周期 missed dt 必须是有限正数")
        if self.state is TrackLifecycle.DELETED:
            return self.state
        self.age += 1
        if self.state is TrackLifecycle.TENTATIVE:
            # 未确认轨迹单帧漏检即清理，避免误检长期占用 ID。
            self.state = TrackLifecycle.DELETED
            return self.state
        self.missed_time_s += float(dt)
        if self.missed_time_s > self.policy.max_lost_s:
            self.state = TrackLifecycle.DELETED
        else:
            self.state = TrackLifecycle.LOST
        return self.state

    def delete(self) -> None:
        self.state = TrackLifecycle.DELETED


_T = TypeVar("_T")


def purge_deleted(
    items: dict[int, _T],
    state_getter: Any,
) -> list[int]:
    """从映射中移除生命周期为 deleted 的对象并返回被清理 ID。"""

    deleted = [
        key
        for key, value in items.items()
        if state_getter(value) is TrackLifecycle.DELETED
    ]
    for key in deleted:
        items.pop(key, None)
    return deleted
