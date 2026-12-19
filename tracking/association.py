"""IoU 代价构造、门控与轨迹-检测关联。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from core.types import validate_bbox
from .hungarian import HungarianError, solve_assignment


class AssociationError(RuntimeError):
    """关联配置或输入错误。"""


@dataclass(frozen=True)
class AssociationConfig:
    metric: str = "iou"
    iou_gate: float = 0.2
    max_cost: float = 0.8
    allow_unmatched_detections: bool = True
    allow_unmatched_tracks: bool = True

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, Any] | None = None,
        *,
        default_iou_gate: float = 0.2,
        default_max_cost: float = 0.8,
    ) -> "AssociationConfig":
        mapping = dict(values or {})
        allowed = {
            "metric",
            "iou_gate",
            "max_cost",
            "allow_unmatched_detections",
            "allow_unmatched_tracks",
        }
        unknown = set(mapping) - allowed
        if unknown:
            raise AssociationError(
                "association 包含未知字段：" + ", ".join(sorted(unknown))
            )
        metric = str(mapping.get("metric", "iou")).lower()
        if metric != "iou":
            raise AssociationError("association.metric 当前仅支持 iou")
        iou_gate = float(mapping.get("iou_gate", default_iou_gate))
        max_cost = float(mapping.get("max_cost", default_max_cost))
        if not 0.0 <= iou_gate <= 1.0:
            raise AssociationError("association.iou_gate 必须在 [0, 1] 内")
        if not np.isfinite(max_cost) or max_cost <= 0.0:
            raise AssociationError("association.max_cost 必须是正有限数")
        return cls(
            metric=metric,
            iou_gate=iou_gate,
            max_cost=max_cost,
            allow_unmatched_detections=bool(
                mapping.get("allow_unmatched_detections", True)
            ),
            allow_unmatched_tracks=bool(
                mapping.get("allow_unmatched_tracks", True)
            ),
        )


@dataclass(frozen=True)
class Match:
    track_index: int
    detection_index: int
    iou: float
    cost: float


@dataclass(frozen=True)
class AssociationResult:
    matches: tuple[Match, ...]
    unmatched_tracks: tuple[int, ...]
    unmatched_detections: tuple[int, ...]
    cost_matrix: np.ndarray
    gated_cost_matrix: np.ndarray
    gate_mask: np.ndarray

    @property
    def match_map(self) -> dict[int, Match]:
        return {match.track_index: match for match in self.matches}


def _as_box_array(boxes: Sequence[Sequence[float]]) -> np.ndarray:
    if len(boxes) == 0:
        return np.empty((0, 4), dtype=np.float64)
    rows: list[tuple[float, float, float, float]] = []
    for index, box in enumerate(boxes):
        try:
            rows.append(validate_bbox(box, f"boxes[{index}]"))
        except ValueError as error:
            raise AssociationError(str(error)) from error
    return np.asarray(rows, dtype=np.float64)


def iou_matrix(
    track_boxes: Sequence[Sequence[float]],
    detection_boxes: Sequence[Sequence[float]],
) -> np.ndarray:
    """计算所有轨迹框与检测框的 IoU 矩阵，形状为 (T, D)。"""
    tracks = _as_box_array(track_boxes)
    detections = _as_box_array(detection_boxes)
    if len(tracks) == 0 or len(detections) == 0:
        return np.zeros((len(tracks), len(detections)), dtype=np.float64)
    tx1, ty1, tx2, ty2 = tracks.T
    dx1, dy1, dx2, dy2 = detections.T
    ix1 = np.maximum(tx1[:, None], dx1[None, :])
    iy1 = np.maximum(ty1[:, None], dy1[None, :])
    ix2 = np.minimum(tx2[:, None], dx2[None, :])
    iy2 = np.minimum(ty2[:, None], dy2[None, :])
    intersection = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    track_area = np.maximum(0.0, tx2 - tx1) * np.maximum(0.0, ty2 - ty1)
    det_area = np.maximum(0.0, dx2 - dx1) * np.maximum(0.0, dy2 - dy1)
    union = track_area[:, None] + det_area[None, :] - intersection
    result = np.zeros_like(intersection, dtype=np.float64)
    valid = union > 0.0
    result[valid] = intersection[valid] / union[valid]
    return np.clip(result, 0.0, 1.0)


def build_cost_matrix(
    track_boxes: Sequence[Sequence[float]],
    detection_boxes: Sequence[Sequence[float]],
    config: AssociationConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构造 ``cost=1-IoU`` 与门控掩码。"""
    ious = iou_matrix(track_boxes, detection_boxes)
    costs = 1.0 - ious
    gate_mask = (ious >= config.iou_gate - 1e-12) & (
        costs <= config.max_cost + 1e-12
    )
    return costs, ious, gate_mask


def associate_tracks(
    track_boxes: Sequence[Sequence[float]],
    detection_boxes: Sequence[Sequence[float]],
    config: AssociationConfig | None = None,
) -> AssociationResult:
    """执行带前后门控的匈牙利匹配。"""
    cfg = config or AssociationConfig()
    costs, ious, gate_mask = build_cost_matrix(track_boxes, detection_boxes, cfg)
    track_count, detection_count = costs.shape
    gated = np.full_like(costs, 1.0e6, dtype=np.float64)
    gated[gate_mask] = costs[gate_mask]

    if track_count == 0 or detection_count == 0:
        return AssociationResult(
            matches=(),
            unmatched_tracks=tuple(range(track_count)),
            unmatched_detections=tuple(range(detection_count)),
            cost_matrix=costs,
            gated_cost_matrix=gated,
            gate_mask=gate_mask,
        )

    try:
        rows, columns = solve_assignment(gated)
    except HungarianError as error:
        raise AssociationError(str(error)) from error
    matched_tracks: set[int] = set()
    matched_detections: set[int] = set()
    matches: list[Match] = []
    for row, column in zip(rows, columns):
        # 匹配后再次门控，绝不接受无效关联。
        if not gate_mask[row, column]:
            continue
        cost = float(costs[row, column])
        if cost > cfg.max_cost + 1e-12:
            continue
        matches.append(
            Match(
                track_index=row,
                detection_index=column,
                iou=float(ious[row, column]),
                cost=cost,
            )
        )
        matched_tracks.add(row)
        matched_detections.add(column)

    return AssociationResult(
        matches=tuple(matches),
        unmatched_tracks=tuple(
            index for index in range(track_count) if index not in matched_tracks
        ),
        unmatched_detections=tuple(
            index
            for index in range(detection_count)
            if index not in matched_detections
        ),
        cost_matrix=costs,
        gated_cost_matrix=gated,
        gate_mask=gate_mask,
    )


__all__ = [
    "AssociationConfig",
    "AssociationError",
    "AssociationResult",
    "Match",
    "associate_tracks",
    "build_cost_matrix",
    "iou_matrix",
]
