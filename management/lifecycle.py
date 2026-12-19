"""轨迹生命周期状态机与清理策略。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping


class LifecycleState(str, Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    DELETED = "deleted"


def _finite_nonnegative(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是数值")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} 必须是数值") from error
    if number < 0.0 or number != number or number == float("inf"):
        raise ValueError(f"{name} 必须是非负有限数")
    return number


@dataclass(frozen=True)
class LifecycleConfig:
    min_hits: int = 3
    max_lost_s: float = 1.0
    tentative_max_age_s: float = 0.5
    confirmed_max_age_s: float = 1.0
    labels: dict[str, str] | None = None

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "LifecycleConfig":
        if not isinstance(values, Mapping):
            raise ValueError("tracker 配置必须是映射")
        min_hits_raw = values.get("min_hits", 3)
        if isinstance(min_hits_raw, bool) or not isinstance(min_hits_raw, int):
            raise ValueError("tracker.min_hits 必须是正整数")
        if min_hits_raw < 1:
            raise ValueError("tracker.min_hits 必须大于 0")
        labels_raw = values.get("lifecycle", {})
        labels: dict[str, str] | None = None
        if labels_raw:
            if not isinstance(labels_raw, Mapping):
                raise ValueError("tracker.lifecycle 必须是映射")
            expected = {state.value for state in LifecycleState}
            unknown = set(labels_raw) - expected
            if unknown:
                raise ValueError(
                    "tracker.lifecycle 包含未知状态：" + ", ".join(sorted(unknown))
                )
            labels = {str(k): str(v) for k, v in labels_raw.items()}
        return cls(
            min_hits=min_hits_raw,
            max_lost_s=_finite_nonnegative(
                values.get("max_lost_s", 1.0), "tracker.max_lost_s"
            ),
            tentative_max_age_s=_finite_nonnegative(
                values.get("tentative_max_age_s", 0.5),
                "tracker.tentative_max_age_s",
            ),
            confirmed_max_age_s=_finite_nonnegative(
                values.get("confirmed_max_age_s", 1.0),
                "tracker.confirmed_max_age_s",
            ),
            labels=labels,
        )

    @property
    def lost_limit_s(self) -> float:
        limits = [
            value
            for value in (self.max_lost_s, self.confirmed_max_age_s)
            if value > 0.0
        ]
        return min(limits) if limits else 0.0

    def label(self, state: LifecycleState) -> str:
        if self.labels and state.value in self.labels:
            return self.labels[state.value]
        return state.value


class LifecyclePolicy:
    """根据命中数、年龄和丢失时间计算下一生命周期状态。"""

    def __init__(self, config: LifecycleConfig | None = None) -> None:
        self.config = config or LifecycleConfig()

    def next_state(
        self,
        current: LifecycleState,
        *,
        hits: int,
        age_s: float,
        matched_this_frame: bool,
        missed_time_s: float,
    ) -> LifecycleState:
        if current is LifecycleState.DELETED:
            return LifecycleState.DELETED
        if missed_time_s < 0.0:
            raise ValueError(f"missed_time_s 不能小于 0: {missed_time_s}")

        if matched_this_frame:
            if hits >= self.config.min_hits:
                return LifecycleState.CONFIRMED
            if current is LifecycleState.CONFIRMED:
                return LifecycleState.CONFIRMED
            return LifecycleState.TENTATIVE

        if current is LifecycleState.TENTATIVE:
            if age_s > self.config.tentative_max_age_s and hits < self.config.min_hits:
                return LifecycleState.DELETED
            return LifecycleState.TENTATIVE

        if missed_time_s > self.config.lost_limit_s:
            return LifecycleState.DELETED
        if current in (LifecycleState.CONFIRMED, LifecycleState.LOST):
            return LifecycleState.LOST
        return current


__all__ = ["LifecycleConfig", "LifecyclePolicy", "LifecycleState"]
