"""车辆落地点提取。

默认使用检测框底边中心 ``((x1+x2)/2, y2)`` 作为地面接地点近似；可通过
``offset_px`` 配置固定像素偏移，但需在文档和验证记录中注明近似误差。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from core.types import BoxXYXY, Point2D, validate_bbox


class GroundPointError(ValueError):
    """车辆框或偏移参数无效。"""


@dataclass(frozen=True)
class GroundPointConfig:
    offset_px: tuple[float, float] = (0.0, 0.0)

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "GroundPointConfig":
        raw = values.get("ground_point_offset_px", [0.0, 0.0])
        if (
            not isinstance(raw, Sequence)
            or isinstance(raw, (str, bytes))
            or len(raw) != 2
        ):
            raise GroundPointError("ground_point_offset_px 必须是两个数值")
        try:
            offset = (float(raw[0]), float(raw[1]))
        except (TypeError, ValueError) as error:
            raise GroundPointError("ground_point_offset_px 必须是两个数值") from error
        return cls(offset_px=offset)


def extract_ground_point(
    bbox_xyxy: Sequence[float],
    *,
    offset_px: Sequence[float] = (0.0, 0.0),
) -> Point2D:
    """从车辆 ``bbox_xyxy`` 提取落地点像素坐标。"""
    try:
        x1, _, x2, y2 = validate_bbox(bbox_xyxy)
    except ValueError as error:
        raise GroundPointError(str(error)) from error
    if (
        not isinstance(offset_px, Sequence)
        or isinstance(offset_px, (str, bytes))
        or len(offset_px) != 2
    ):
        raise GroundPointError("offset_px 必须是两个数值")
    dx, dy = float(offset_px[0]), float(offset_px[1])
    return ((x1 + x2) * 0.5 + dx, y2 + dy)


def extract_ground_point_from_bbox(
    bbox_xyxy: BoxXYXY,
    config: GroundPointConfig | None = None,
) -> Point2D:
    cfg = config or GroundPointConfig()
    return extract_ground_point(bbox_xyxy, offset_px=cfg.offset_px)


__all__ = [
    "GroundPointConfig",
    "GroundPointError",
    "extract_ground_point",
    "extract_ground_point_from_bbox",
]
