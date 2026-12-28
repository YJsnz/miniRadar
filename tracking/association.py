"""基于 IoU 的跟踪门控代价和匈牙利关联。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterator, Sequence

import numpy as np
from numpy.typing import NDArray

from .hungarian import linear_assignment


def _as_boxes(boxes: Any, label: str) -> NDArray[np.float64]:
    if isinstance(boxes, np.ndarray):
        array = np.asarray(boxes, dtype=np.float64)
        if array.size == 0:
            return np.empty((0, 4), dtype=np.float64)
        if array.shape == (4,):
            array = array.reshape(1, 4)
    else:
        if not isinstance(boxes, Sequence) or isinstance(boxes, (str, bytes)):
            raise ValueError(f"{label} 必须是边界框序列")
        if len(boxes) == 0:
            return np.empty((0, 4), dtype=np.float64)
        array = np.asarray(boxes, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError(f"{label} 必须是 N×4 边界框")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} 不能包含非有限数值")
    if np.any(array[:, 2] <= array[:, 0]) or np.any(array[:, 3] <= array[:, 1]):
        raise ValueError(f"{label} 必须满足 x2 > x1 且 y2 > y1")
    return array.copy()


def iou_matrix(track_boxes: Any, detection_boxes: Any) -> NDArray[np.float64]:
    """返回形状 ``(轨迹数, 检测数)`` 的 IoU 矩阵。"""

    tracks = _as_boxes(track_boxes, "track_boxes")
    detections = _as_boxes(detection_boxes, "detection_boxes")
    if len(tracks) == 0 or len(detections) == 0:
        return np.empty((len(tracks), len(detections)), dtype=np.float64)
    track_xyxy = tracks[:, None, :]
    detection_xyxy = detections[None, :, :]
    top_left = np.maximum(track_xyxy[..., :2], detection_xyxy[..., :2])
    bottom_right = np.minimum(track_xyxy[..., 2:4], detection_xyxy[..., 2:4])
    intersection_size = np.clip(bottom_right - top_left, 0.0, None)
    intersection = intersection_size[..., 0] * intersection_size[..., 1]
    track_area = (tracks[:, 2] - tracks[:, 0]) * (tracks[:, 3] - tracks[:, 1])
    detection_area = (
        (detections[:, 2] - detections[:, 0])
        * (detections[:, 3] - detections[:, 1])
    )
    union = track_area[:, None] + detection_area[None, :] - intersection
    return np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection),
        where=union > 0,
    )


def iou_xyxy(box: Any, boxes: Any) -> NDArray[np.float64]:
    """单个框对多个框的 IoU。"""

    return iou_matrix(np.asarray(box, dtype=np.float64).reshape(1, 4), boxes)[0]


@dataclass(frozen=True, slots=True)
class AssociationResult:
    matches: list[tuple[int, int]]
    unmatched_tracks: list[int]
    unmatched_detections: list[int]
    iou_matrix: NDArray[np.float64]
    cost_matrix: NDArray[np.float64]
    total_cost: float

    def __iter__(self) -> Iterator[list]:
        yield self.matches
        yield self.unmatched_tracks
        yield self.unmatched_detections

    def cost(self, track_index: int, detection_index: int) -> float:
        return float(self.cost_matrix[track_index, detection_index])


def associate(
    track_boxes: Any,
    detection_boxes: Any,
    *,
    min_iou: float = 0.2,
) -> AssociationResult:
    """以 ``cost=1-IoU`` 和一阶段门控关联预测框与检测框。"""

    if (
        isinstance(min_iou, bool)
        or not isinstance(min_iou, (int, float))
        or not math.isfinite(float(min_iou))
        or not 0.0 <= float(min_iou) <= 1.0
    ):
        raise ValueError("min_iou 必须在 [0, 1] 内")
    ious = iou_matrix(track_boxes, detection_boxes)
    costs = 1.0 - ious
    gated = np.where(ious >= float(min_iou), costs, np.inf)
    assignment = linear_assignment(
        gated,
        max_cost=1.0 - float(min_iou),
    )
    return AssociationResult(
        matches=assignment.matches,
        unmatched_tracks=assignment.unmatched_rows,
        unmatched_detections=assignment.unmatched_cols,
        iou_matrix=ious,
        cost_matrix=gated,
        total_cost=assignment.total_cost,
    )
