"""多目标车辆跟踪器：预测、IoU 关联、生命周期和身份融合。"""

from __future__ import annotations

import math
from typing import Sequence

from core.config import BoxKalmanConfig, TrackerConfig
from core.types import TrackState, VehicleDetection
from management.lifecycle import TrackLifecycle
from management.occlusion import OcclusionConfig, OcclusionManager
from management.target import TargetManager

from .association import AssociationResult, associate
from .identity import IdentityConfig


class TrackingError(RuntimeError):
    """跟踪输入或时间顺序不符合约束。"""


class MultiObjectTracker:
    """基于 8 维 Box Kalman 与 Hungarian 关联的多目标跟踪器。"""

    def __init__(
        self,
        config: TrackerConfig | None = None,
        *,
        box_config: BoxKalmanConfig | None = None,
        identity_config: IdentityConfig | None = None,
        occlusion_config: OcclusionConfig | None = None,
    ) -> None:
        self.config = config or TrackerConfig()
        self.box_config = box_config or BoxKalmanConfig()
        self.identity_config = identity_config or IdentityConfig()
        self.occlusion_manager = OcclusionManager(
            occlusion_config
            or OcclusionConfig.from_tracker_config(self.config)
        )
        self.targets = TargetManager(
            tracker_config=self.config,
            box_config=self.box_config,
            identity_config=self.identity_config,
        )
        self._last_timestamp_s: float | None = None
        self._last_frame_id: int | None = None
        self.last_association: AssociationResult | None = None

    @property
    def next_track_id(self) -> int:
        return self.targets._next_track_id

    def reset(self) -> None:
        self.targets.targets.clear()
        self.targets.identity_manager.accumulators.clear()
        self.targets._next_track_id = 1
        self._last_timestamp_s = None
        self._last_frame_id = None
        self.last_association = None
        self.occlusion_manager.occluded_track_ids.clear()

    def _next_clock(
        self, timestamp_s: float, frame_id: int | None
    ) -> tuple[float, int]:
        if (
            isinstance(timestamp_s, bool)
            or not isinstance(timestamp_s, (int, float))
            or not math.isfinite(float(timestamp_s))
            or timestamp_s < 0.0
        ):
            raise TrackingError("timestamp_s 必须是非负有限数值")
        timestamp = float(timestamp_s)
        if self._last_timestamp_s is not None:
            if timestamp <= self._last_timestamp_s:
                raise TrackingError(
                    f"timestamp_s 必须严格递增：{timestamp} <= {self._last_timestamp_s}"
                )
            dt = timestamp - self._last_timestamp_s
        else:
            dt = 0.0

        if frame_id is not None:
            if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 0:
                raise TrackingError("frame_id 必须是非负整数")
            if self._last_frame_id is not None and frame_id <= self._last_frame_id:
                raise TrackingError("frame_id 必须严格递增")
            next_frame_id = frame_id
        else:
            next_frame_id = 0 if self._last_frame_id is None else self._last_frame_id + 1
        return dt, next_frame_id

    def update(
        self,
        detections: Sequence[VehicleDetection],
        timestamp_s: float,
        *,
        frame_id: int | None = None,
    ) -> list[TrackState]:
        """处理一帧车辆检测并返回所有未删除轨迹的状态快照。"""

        if not isinstance(detections, Sequence) or isinstance(
            detections, (str, bytes)
        ):
            raise TrackingError("detections 必须是 VehicleDetection 序列")
        detections_list = list(detections)
        if not all(isinstance(item, VehicleDetection) for item in detections_list):
            raise TrackingError("detections 只能包含 VehicleDetection")

        dt, next_frame_id = self._next_clock(timestamp_s, frame_id)
        timestamp = float(timestamp_s)

        # 1) 对已有轨迹按真实时间间隔预测；新检测之前不更新其滤波器。
        ordered_ids = sorted(self.targets.targets)
        if ordered_ids and dt > 0.0:
            for track_id in ordered_ids:
                self.targets.targets[track_id].predict(dt)
        predicted_boxes = [
            self.targets.targets[track_id].bbox_xyxy for track_id in ordered_ids
        ]
        detection_boxes = [detection.bbox_xyxy for detection in detections_list]

        # 2) IoU 代价、门控和 Hungarian 分配。
        association = associate(
            predicted_boxes,
            detection_boxes,
            min_iou=self.config.min_iou,
        )
        self.last_association = association
        observations: dict[int, Sequence] = {}
        matched_track_ids: list[int] = []

        for track_row, detection_col in association.matches:
            track_id = ordered_ids[track_row]
            target = self.targets.targets[track_id]
            detection = detections_list[detection_col]
            cost = association.cost(track_row, detection_col)
            target.update(
                detection.bbox_xyxy,
                timestamp_s=timestamp,
                association_cost=cost,
            )
            observations[track_id] = detection.armor_candidates
            matched_track_ids.append(track_id)

        # 3) 未匹配轨迹只预测并推进丢失时间，绝不伪造检测更新。
        for track_row in association.unmatched_tracks:
            track_id = ordered_ids[track_row]
            if dt <= 0.0:
                raise TrackingError("未匹配轨迹需要正的帧间隔 dt")
            self.targets.targets[track_id].mark_missed(dt)
            observations[track_id] = ()

        # 4) 未匹配检测创建 tentative 轨迹；track_id 由跟踪器独立分配。
        for detection_col in association.unmatched_detections:
            detection = detections_list[detection_col]
            target = self.targets.create(
                detection.bbox_xyxy,
                timestamp_s=timestamp,
            )
            observations[target.track_id] = detection.armor_candidates

        # 5) 用预测框/匹配结果标记被其他轨迹遮挡的漏检轨迹。
        occluded = self.occlusion_manager.update(
            {
                track_id: target.bbox_xyxy
                for track_id, target in self.targets.targets.items()
            },
            matched_track_ids,
        )
        for track_id in occluded:
            target = self.targets.targets.get(track_id)
            if target is not None:
                target.occluded = True

        # 6) 先删除生命周期结束的轨迹，再对剩余轨迹执行身份全局抑制。
        deleted = self.targets.purge_deleted()
        for track_id in deleted:
            observations.pop(track_id, None)
        self.targets.update_identities(observations)
        self._last_timestamp_s = timestamp
        self._last_frame_id = next_frame_id
        return self.targets.states()

    step = update


Tracker = MultiObjectTracker
