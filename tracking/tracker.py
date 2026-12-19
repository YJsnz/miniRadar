"""多目标车辆跟踪器：Box Kalman、IoU 关联、生命周期与身份管理。"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np

from core.types import (
    ArmorDetection,
    TrackState,
    VehicleDetection,
    validate_bbox,
)
from management.lifecycle import (
    LifecycleConfig,
    LifecyclePolicy,
    LifecycleState,
)
from .association import (
    AssociationConfig,
    AssociationError,
    associate_tracks,
)
from .box_kalman import BoxKalmanConfig, BoxKalmanError, BoxKalmanFilter
from .identity import IdentityConfig, IdentityManager


class TrackerError(RuntimeError):
    """跟踪器配置、时间或状态错误。"""


def _nonnegative(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是数值")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} 必须是数值") from error
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} 必须是非负有限数")
    return number


@dataclass(frozen=True)
class TrackerConfig:
    min_hits: int = 3
    max_lost_s: float = 1.0
    min_iou: float = 0.2
    max_tracks: int = 64
    tentative_max_age_s: float = 0.5
    confirmed_max_age_s: float = 1.0
    association: AssociationConfig = field(default_factory=AssociationConfig)
    box_kalman: BoxKalmanConfig = field(default_factory=BoxKalmanConfig)
    identity: IdentityConfig = field(default_factory=IdentityConfig)
    lifecycle: LifecycleConfig = field(default_factory=LifecycleConfig)

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "TrackerConfig":
        if not isinstance(values, Mapping):
            raise TrackerError("tracker 配置必须是映射")
        allowed = {
            "schema",
            "min_hits",
            "max_lost_s",
            "min_iou",
            "max_tracks",
            "tentative_max_age_s",
            "confirmed_max_age_s",
            "association",
            "box_kalman",
            "identity",
            "lifecycle",
        }
        unknown = set(values) - allowed
        if unknown:
            raise TrackerError(
                "tracker.yaml 包含未知字段：" + ", ".join(sorted(unknown))
            )
        min_hits_raw = values.get("min_hits", 3)
        if (
            isinstance(min_hits_raw, bool)
            or not isinstance(min_hits_raw, int)
            or min_hits_raw < 1
        ):
            raise TrackerError("tracker.min_hits 必须是正整数")
        min_iou = float(values.get("min_iou", 0.2))
        if not math.isfinite(min_iou) or not 0.0 <= min_iou <= 1.0:
            raise TrackerError("tracker.min_iou 必须在 [0, 1] 内")
        max_tracks_raw = values.get("max_tracks", 64)
        if (
            isinstance(max_tracks_raw, bool)
            or not isinstance(max_tracks_raw, int)
            or max_tracks_raw < 1
        ):
            raise TrackerError("tracker.max_tracks 必须是正整数")
        try:
            association_raw = values.get("association", {})
            if not isinstance(association_raw, Mapping):
                raise TrackerError("tracker.association 必须是映射")
            association = AssociationConfig.from_mapping(
                {
                    "metric": "iou",
                    "iou_gate": min_iou,
                    "max_cost": max(1.0 - min_iou, 1e-6),
                    **dict(association_raw),
                }
            )
            box_kalman_raw = values.get("box_kalman", {})
            if not isinstance(box_kalman_raw, Mapping):
                raise TrackerError("tracker.box_kalman 必须是映射")
            box_kalman = BoxKalmanConfig.from_mapping(box_kalman_raw)
            identity = IdentityConfig.from_mapping(values)
            lifecycle = LifecycleConfig.from_mapping(values)
        except (TypeError, ValueError) as error:
            raise TrackerError(str(error)) from error
        return cls(
            min_hits=min_hits_raw,
            max_lost_s=_nonnegative(values.get("max_lost_s", 1.0), "tracker.max_lost_s"),
            min_iou=min_iou,
            max_tracks=max_tracks_raw,
            tentative_max_age_s=_nonnegative(
                values.get("tentative_max_age_s", 0.5),
                "tracker.tentative_max_age_s",
            ),
            confirmed_max_age_s=_nonnegative(
                values.get("confirmed_max_age_s", 1.0),
                "tracker.confirmed_max_age_s",
            ),
            association=association,
            box_kalman=box_kalman,
            identity=identity,
            lifecycle=lifecycle,
        )


def _normalize_detection(item: Any) -> VehicleDetection:
    if isinstance(item, VehicleDetection):
        return item
    bbox = validate_bbox(getattr(item, "bbox_xyxy"))
    confidence = float(getattr(item, "confidence"))
    armors_raw = list(getattr(item, "armor_candidates", []) or [])
    armors: list[ArmorDetection] = []
    for armor in armors_raw:
        if isinstance(armor, ArmorDetection):
            armors.append(armor)
            continue
        armors.append(
            ArmorDetection(
                bbox_xyxy=validate_bbox(getattr(armor, "bbox_xyxy")),
                confidence=float(getattr(armor, "confidence")),
                robot_id=getattr(armor, "robot_id", None),
                class_id=getattr(armor, "class_id", None),
                class_name=getattr(armor, "class_name", None),
                simulated=bool(getattr(armor, "simulated", False)),
            )
        )
    return VehicleDetection(
        bbox_xyxy=bbox,
        confidence=confidence,
        armor_candidates=armors,
        class_id=getattr(item, "class_id", None),
        class_name=getattr(item, "class_name", None),
        simulated=bool(getattr(item, "simulated", False)),
    )


@dataclass
class _Track:
    track_id: int
    kalman: BoxKalmanFilter
    hits: int
    age_frames: int
    created_timestamp_s: float
    last_matched_timestamp_s: float
    missed_time_s: float
    matched_this_frame: bool
    lifecycle_state: LifecycleState
    robot_id: str | None = None
    last_association_cost: float | None = None
    armor_candidates: list[ArmorDetection] = field(default_factory=list)
    matched_detection_index: int | None = None

    @property
    def bbox_xyxy(self) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = self.kalman.bbox_xyxy
        return (float(x1), float(y1), float(x2), float(y2))

    def state(self, label: str) -> TrackState:
        return TrackState(
            track_id=self.track_id,
            bbox_xyxy=self.bbox_xyxy,
            robot_id=self.robot_id,
            matched_this_frame=self.matched_this_frame,
            age=int(self.age_frames),
            missed_time_s=float(self.missed_time_s),
            lifecycle=label,
            association_cost=self.last_association_cost,
            armor_candidates=list(self.armor_candidates),
        )


@dataclass(frozen=True)
class MatchedDetection:
    track_id: int
    detection_index: int
    detection: VehicleDetection
    association_cost: float | None = None


@dataclass(frozen=True)
class TrackerResult:
    tracks: tuple[TrackState, ...]
    matched: tuple[MatchedDetection, ...]
    unmatched_detection_indices: tuple[int, ...]
    cost_matrix: np.ndarray
    gate_mask: np.ndarray
    deleted_track_ids: tuple[int, ...] = ()

    @property
    def track_map(self) -> dict[int, TrackState]:
        return {state.track_id: state for state in self.tracks}

    @property
    def matched_by_track(self) -> dict[int, MatchedDetection]:
        return {item.track_id: item for item in self.matched}


class Tracker:
    """固定相机多目标车辆跟踪器。"""

    def __init__(
        self,
        config: TrackerConfig | Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(config, TrackerConfig):
            self.config = config
        elif config is None:
            self.config = TrackerConfig()
        else:
            self.config = TrackerConfig.from_mapping(config)
        self.policy = LifecyclePolicy(self.config.lifecycle)
        self.identity = IdentityManager(self.config.identity)
        self._tracks: dict[int, _Track] = {}
        self._next_track_id = 0
        self._last_timestamp_s: float | None = None
        self._frame_index = 0

    @property
    def tracks(self) -> dict[int, TrackState]:
        return {
            track_id: track.state(self.policy.config.label(track.lifecycle_state))
            for track_id, track in sorted(self._tracks.items())
        }

    @property
    def frame_index(self) -> int:
        return self._frame_index

    @property
    def last_timestamp_s(self) -> float | None:
        return self._last_timestamp_s

    def reset(self) -> None:
        self._tracks.clear()
        self.identity.clear()
        self._next_track_id = 0
        self._last_timestamp_s = None
        self._frame_index = 0

    def get_track_state(self, track_id: int) -> TrackState | None:
        track = self._tracks.get(int(track_id))
        if track is None:
            return None
        return track.state(self.policy.config.label(track.lifecycle_state))

    def _predict_existing(self, timestamp_s: float) -> None:
        if self._last_timestamp_s is None or not self._tracks:
            return
        dt = timestamp_s - self._last_timestamp_s
        if dt <= 0.0:
            raise TrackerError("时间戳必须严格递增，不能重复预测同一帧")
        for track in self._tracks.values():
            try:
                track.kalman.predict(dt)
            except (BoxKalmanError, ValueError) as error:
                raise TrackerError(
                    f"track {track.track_id} Box Kalman 预测失败：{error}"
                ) from error
            track.age_frames += 1
            track.matched_this_frame = False
            track.missed_time_s = max(
                0.0, timestamp_s - track.last_matched_timestamp_s
            )
            track.armor_candidates = []
            track.matched_detection_index = None
            track.last_association_cost = None

    def _identity_update(
        self,
        track: _Track,
        detection: VehicleDetection,
    ) -> None:
        track.robot_id = self.identity.update(
            track.track_id, detection.armor_candidates
        )

    def _create_track(
        self,
        detection: VehicleDetection,
        detection_index: int,
        timestamp_s: float,
    ) -> _Track:
        kalman = BoxKalmanFilter(self.config.box_kalman)
        kalman.initialize_bbox(detection.bbox_xyxy)
        state = self.policy.next_state(
            LifecycleState.TENTATIVE,
            hits=1,
            age_s=0.0,
            matched_this_frame=True,
            missed_time_s=0.0,
        )
        track = _Track(
            track_id=self._next_track_id,
            kalman=kalman,
            hits=1,
            age_frames=1,
            created_timestamp_s=timestamp_s,
            last_matched_timestamp_s=timestamp_s,
            missed_time_s=0.0,
            matched_this_frame=True,
            lifecycle_state=state,
            armor_candidates=list(detection.armor_candidates),
            matched_detection_index=detection_index,
        )
        self._next_track_id += 1
        self._identity_update(track, detection)
        self._tracks[track.track_id] = track
        return track

    def update(
        self,
        timestamp_s: float,
        detections: Sequence[Any],
    ) -> TrackerResult:
        """处理一帧检测结果，返回所有活动轨迹及当前帧匹配关系。"""
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise TrackerError("timestamp_s 必须是非负有限数")
        if self._last_timestamp_s is not None and timestamp <= self._last_timestamp_s + 1e-12:
            raise TrackerError("同一时间戳不能重复调用跟踪器更新")

        normalized_detections = [_normalize_detection(item) for item in detections]
        self._predict_existing(timestamp)

        track_list = [self._tracks[track_id] for track_id in sorted(self._tracks)]
        if track_list:
            try:
                track_boxes = [track.bbox_xyxy for track in track_list]
            except (BoxKalmanError, ValueError) as error:
                raise TrackerError(f"无法读取预测框：{error}") from error
        else:
            track_boxes = []
        detection_boxes = [detection.bbox_xyxy for detection in normalized_detections]
        try:
            association = associate_tracks(
                track_boxes,
                detection_boxes,
                self.config.association,
            )
        except AssociationError as error:
            raise TrackerError(f"关联失败：{error}") from error

        matched_items: list[MatchedDetection] = []
        matched_by_track: dict[int, Any] = association.match_map
        for track_index, match in matched_by_track.items():
            track = track_list[track_index]
            detection = normalized_detections[match.detection_index]
            try:
                track.kalman.update_bbox(detection.bbox_xyxy)
            except (BoxKalmanError, ValueError) as error:
                raise TrackerError(
                    f"track {track.track_id} 更新检测框失败：{error}"
                ) from error
            track.hits += 1
            track.matched_this_frame = True
            track.last_matched_timestamp_s = timestamp
            track.missed_time_s = 0.0
            track.last_association_cost = float(match.cost)
            track.armor_candidates = list(detection.armor_candidates)
            track.matched_detection_index = match.detection_index
            self._identity_update(track, detection)
            track.lifecycle_state = self.policy.next_state(
                track.lifecycle_state,
                hits=track.hits,
                age_s=timestamp - track.created_timestamp_s,
                matched_this_frame=True,
                missed_time_s=0.0,
            )
            matched_items.append(
                MatchedDetection(
                    track_id=track.track_id,
                    detection_index=match.detection_index,
                    detection=detection,
                    association_cost=float(match.cost),
                )
            )

        deleted_ids: list[int] = []
        for track_index in association.unmatched_tracks:
            track = track_list[track_index]
            track.lifecycle_state = self.policy.next_state(
                track.lifecycle_state,
                hits=track.hits,
                age_s=timestamp - track.created_timestamp_s,
                matched_this_frame=False,
                missed_time_s=track.missed_time_s,
            )
            if (
                track.lifecycle_state is LifecycleState.DELETED
                or not self.config.association.allow_unmatched_tracks
            ):
                track.lifecycle_state = LifecycleState.DELETED
                self._tracks.pop(track.track_id, None)
                self.identity.remove(track.track_id)
                deleted_ids.append(track.track_id)

        unmatched_detections: list[int] = []
        if not self.config.association.allow_unmatched_detections:
            unmatched_detections.extend(association.unmatched_detections)
        else:
            ordered_unmatched = sorted(
                association.unmatched_detections,
                key=lambda index: normalized_detections[index].confidence,
                reverse=True,
            )
            for detection_index in ordered_unmatched:
                if len(self._tracks) >= self.config.max_tracks:
                    unmatched_detections.append(detection_index)
                    continue
                detection = normalized_detections[detection_index]
                track = self._create_track(detection, detection_index, timestamp)
                matched_items.append(
                    MatchedDetection(
                        track_id=track.track_id,
                        detection_index=detection_index,
                        detection=detection,
                        association_cost=None,
                    )
                )

        self._last_timestamp_s = timestamp
        self._frame_index += 1
        active_states = tuple(
            self._tracks[track_id].state(
                self.policy.config.label(self._tracks[track_id].lifecycle_state)
            )
            for track_id in sorted(self._tracks)
        )
        matched_items.sort(key=lambda item: item.track_id)
        return TrackerResult(
            tracks=active_states,
            matched=tuple(matched_items),
            unmatched_detection_indices=tuple(sorted(unmatched_detections)),
            cost_matrix=association.cost_matrix,
            gate_mask=association.gate_mask,
            deleted_track_ids=tuple(sorted(deleted_ids)),
        )

    # 兼容常见调用命名。
    step = update


MultiObjectTracker = Tracker


__all__ = [
    "MatchedDetection",
    "MultiObjectTracker",
    "TrackState",
    "Tracker",
    "TrackerConfig",
    "TrackerError",
    "TrackerResult",
]
