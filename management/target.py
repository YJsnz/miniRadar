"""轨迹目标对象与容器：组合 Box Kalman、生命周期和身份池。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from core.config import BoxKalmanConfig, TrackerConfig
from core.types import TrackState
from tracking.box_kalman import BoxKalmanFilter
from tracking.identity import IdentityAccumulator, IdentityConfig, IdentityManager

from .lifecycle import LifecyclePolicy, LifecycleState, TrackLifecycle


@dataclass(slots=True)
class TargetRecord:
    """单条轨迹的内部可变状态。"""

    track_id: int
    filter: BoxKalmanFilter
    lifecycle: LifecycleState
    identity: IdentityAccumulator
    created_at_s: float
    robot_id: str | None = None
    matched_this_frame: bool = True
    association_cost: float | None = None
    occluded: bool = False
    last_updated_s: float = 0.0

    @property
    def bbox_xyxy(self) -> tuple[float, float, float, float]:
        return self.filter.bbox_xyxy

    def predict(self, dt: float) -> tuple[float, float, float, float]:
        self.filter.predict(dt)
        return self.bbox_xyxy

    def mark_missed(self, dt: float) -> TrackLifecycle:
        self.matched_this_frame = False
        self.association_cost = None
        return self.lifecycle.on_missed(dt)

    def update(
        self,
        bbox_xyxy: Any,
        *,
        timestamp_s: float,
        association_cost: float | None,
    ) -> TrackLifecycle:
        self.filter.update(bbox_xyxy)
        self.matched_this_frame = True
        self.association_cost = association_cost
        self.occluded = False
        self.last_updated_s = timestamp_s
        return self.lifecycle.on_matched()

    def to_track_state(self) -> TrackState:
        return TrackState(
            track_id=self.track_id,
            bbox_xyxy=self.bbox_xyxy,
            robot_id=self.robot_id,
            matched_this_frame=self.matched_this_frame,
            age=self.lifecycle.age,
            missed_time_s=self.lifecycle.missed_time_s,
            hits=self.lifecycle.hits,
            lifecycle=self.lifecycle.state.value,
            association_cost=self.association_cost,
            occluded=self.occluded,
        )


@dataclass(slots=True)
class TargetManager:
    """分配稳定 track_id 并管理所有非删除目标。"""

    tracker_config: TrackerConfig = field(default_factory=TrackerConfig)
    box_config: BoxKalmanConfig = field(default_factory=BoxKalmanConfig)
    identity_config: IdentityConfig = field(default_factory=IdentityConfig)
    targets: dict[int, TargetRecord] = field(default_factory=dict, init=False)
    identity_manager: IdentityManager = field(init=False)
    _next_track_id: int = field(default=1, init=False)

    def __post_init__(self) -> None:
        self.identity_manager = IdentityManager(self.identity_config)

    def create(
        self,
        initial_bbox_xyxy: Any,
        *,
        timestamp_s: float,
    ) -> TargetRecord:
        track_id = self._next_track_id
        self._next_track_id += 1
        policy = LifecyclePolicy.from_tracker_config(self.tracker_config)
        lifecycle = LifecycleState(policy=policy)
        lifecycle.on_matched()
        record = TargetRecord(
            track_id=track_id,
            filter=BoxKalmanFilter(initial_bbox_xyxy, self.box_config),
            lifecycle=lifecycle,
            identity=self.identity_manager.ensure(track_id),
            created_at_s=float(timestamp_s),
            last_updated_s=float(timestamp_s),
        )
        self.targets[track_id] = record
        return record

    def remove(self, track_id: int) -> None:
        self.targets.pop(track_id, None)
        self.identity_manager.remove(track_id)

    def purge_deleted(self) -> list[int]:
        deleted = [
            track_id
            for track_id, target in self.targets.items()
            if target.lifecycle.state is TrackLifecycle.DELETED
        ]
        for track_id in deleted:
            self.remove(track_id)
        return deleted

    def update_identities(
        self,
        observations: Mapping[
            int,
            Mapping[str, float]
            | Sequence[Any]
            | None,
        ],
    ) -> dict[int, str | None]:
        active_ids = sorted(self.targets)
        identities = self.identity_manager.update_frame(
            {
                track_id: value
                for track_id, value in observations.items()
                if track_id in self.targets and value is not None
            },
            active_ids,
        )
        for track_id, identity in identities.items():
            target = self.targets.get(track_id)
            if target is not None:
                target.robot_id = identity
        return identities

    def states(self) -> list[TrackState]:
        return [
            self.targets[track_id].to_track_state()
            for track_id in sorted(self.targets)
        ]

    def __len__(self) -> int:
        return len(self.targets)
