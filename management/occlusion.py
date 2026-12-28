"""遮挡判定：漏检轨迹若被其他轨迹显著覆盖，只做预测而不重复更新。"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np

from core.config import TrackerConfig


def _finite_box(bbox_xyxy: Any) -> tuple[float, float, float, float]:
    if isinstance(bbox_xyxy, np.ndarray):
        bbox_xyxy = bbox_xyxy.tolist()
    if not isinstance(bbox_xyxy, (list, tuple)) or len(bbox_xyxy) != 4:
        raise ValueError("bbox_xyxy 必须是 (x1, y1, x2, y2)")
    values = []
    for index, value in enumerate(bbox_xyxy):
        if isinstance(value, bool):
            raise ValueError(f"bbox_xyxy[{index}] 必须是有限数值")
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"bbox_xyxy[{index}] 必须是有限数值") from error
        if not math.isfinite(number):
            raise ValueError(f"bbox_xyxy[{index}] 必须是有限数值")
        values.append(number)
    x1, y1, x2, y2 = values
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox_xyxy 必须满足 x2 > x1 且 y2 > y1")
    return x1, y1, x2, y2


def occlusion_fraction(target_bbox: Any, other_bbox: Any) -> float:
    """返回 ``other`` 覆盖 ``target`` 面积的比例，范围为 ``[0, 1]``。"""

    tx1, ty1, tx2, ty2 = _finite_box(target_bbox)
    ox1, oy1, ox2, oy2 = _finite_box(other_bbox)
    intersection_width = max(0.0, min(tx2, ox2) - max(tx1, ox1))
    intersection_height = max(0.0, min(ty2, oy2) - max(ty1, oy1))
    target_area = (tx2 - tx1) * (ty2 - ty1)
    return min(1.0, intersection_width * intersection_height / target_area)


@dataclass(frozen=True, slots=True)
class OcclusionConfig:
    overlap_threshold: float = 0.5
    max_predict_s: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.overlap_threshold)) or not 0.0 < self.overlap_threshold <= 1.0:
            raise ValueError("overlap_threshold 必须在 (0, 1] 内")
        if not math.isfinite(float(self.max_predict_s)) or self.max_predict_s < 0:
            raise ValueError("max_predict_s 必须是非负有限数值")

    @classmethod
    def from_tracker_config(cls, config: TrackerConfig) -> OcclusionConfig:
        return cls(max_predict_s=config.max_lost_s)


@dataclass(slots=True)
class OcclusionManager:
    """在一帧关联结束后标记被其他目标遮住的漏检轨迹。"""

    config: OcclusionConfig = field(default_factory=OcclusionConfig)
    occluded_track_ids: set[int] = field(default_factory=set, init=False)

    def update(
        self,
        track_boxes: Mapping[int, Any],
        matched_track_ids: Sequence[int],
    ) -> set[int]:
        matched = {int(track_id) for track_id in matched_track_ids}
        normalized = {
            int(track_id): _finite_box(bbox)
            for track_id, bbox in track_boxes.items()
        }
        occluded: set[int] = set()
        for track_id, target_box in normalized.items():
            if track_id in matched:
                continue
            for other_id, other_box in normalized.items():
                if other_id == track_id:
                    continue
                if (
                    occlusion_fraction(target_box, other_box)
                    >= self.config.overlap_threshold
                ):
                    occluded.add(track_id)
                    break
        self.occluded_track_ids = occluded
        return set(occluded)
