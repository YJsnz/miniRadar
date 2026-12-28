"""由车辆边界框估计车辆落地点。

默认落地点为边框底边中心 ``((x1+x2)/2, y2)``。该值是单平面、固定相机模型下的
近似地面接触点，会受车辆姿态、遮挡、框底边误差和相机视角影响。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .calibration import CalibrationError


@dataclass(frozen=True, slots=True)
class GroundPointConfig:
    """可在底边中心基础上增加人工标定的像素偏移。"""

    offset_px: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        offset = _finite_pair(self.offset_px, "offset_px")
        object.__setattr__(self, "offset_px", offset)


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise CalibrationError(f"{label} 必须是有限数值")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise CalibrationError(f"{label} 必须是有限数值") from error
    if not math.isfinite(result):
        raise CalibrationError(f"{label} 必须是有限数值")
    return result


def _finite_pair(value: Any, label: str) -> tuple[float, float]:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise CalibrationError(f"{label} 必须是二元素列表")
    return (
        _finite_number(value[0], f"{label}[0]"),
        _finite_number(value[1], f"{label}[1]"),
    )


def bottom_center(
    bbox_xyxy: Any,
    *,
    offset_px: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    """返回 ``bbox`` 底边中心像素坐标，并应用 ``(du, dv)`` 偏移。"""

    if isinstance(bbox_xyxy, np.ndarray):
        bbox_xyxy = bbox_xyxy.tolist()
    if not isinstance(bbox_xyxy, (list, tuple)) or len(bbox_xyxy) != 4:
        raise CalibrationError("bbox_xyxy 必须是 (x1, y1, x2, y2)")
    x1, y1, x2, y2 = (
        _finite_number(bbox_xyxy[index], f"bbox_xyxy[{index}]")
        for index in range(4)
    )
    if x2 <= x1 or y2 <= y1:
        raise CalibrationError("bbox_xyxy 必须满足 x2 > x1 且 y2 > y1")
    du, dv = _finite_pair(offset_px, "offset_px")
    return ((x1 + x2) / 2.0 + du, y2 + dv)


def ground_point_from_bbox(
    bbox_xyxy: Any,
    *,
    offset_px: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    """``bottom_center`` 的语义化别名。"""

    return bottom_center(bbox_xyxy, offset_px=offset_px)


def ground_point_from_config(
    bbox_xyxy: Any,
    config: GroundPointConfig,
) -> tuple[float, float]:
    return bottom_center(bbox_xyxy, offset_px=config.offset_px)


ground_point_from_detection = ground_point_from_bbox
compute_ground_point = bottom_center
