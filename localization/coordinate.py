"""地图显示坐标与米制世界坐标转换。

世界原点在左下，X 向右、Y 向上；地图图像原点在左上。地图图像边界线性对应
``[0, width_m] × [0, height_m]``，因此与分辨率无关。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from core.types import Point2D


class MapCoordinateError(ValueError):
    """地图尺寸或坐标参数无效。"""


def _positive(value: float, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise MapCoordinateError(f"{name} 必须是数值") from error
    if number <= 0.0 or number != number or abs(number) == float("inf"):
        raise MapCoordinateError(f"{name} 必须是正有限数")
    return number


def map_pixel_to_world(
    point: Sequence[float],
    image_width: int,
    image_height: int,
    width_m: float,
    height_m: float,
) -> Point2D:
    """将地图像素转换为世界米（左下角原点）。"""
    if len(point) != 2:
        raise MapCoordinateError("地图点必须是二维坐标")
    if image_width <= 0 or image_height <= 0:
        raise MapCoordinateError("地图图像尺寸必须为正")
    _positive(width_m, "width_m")
    _positive(height_m, "height_m")
    x, y = float(point[0]), float(point[1])
    world_x = x / max(image_width - 1, 1) * float(width_m)
    world_y = (1.0 - y / max(image_height - 1, 1)) * float(height_m)
    return world_x, world_y


def world_to_map_pixel(
    point: Sequence[float],
    image_width: int,
    image_height: int,
    width_m: float,
    height_m: float,
) -> Point2D:
    """将世界米转换为地图图像像素（左上角原点）。"""
    if len(point) != 2:
        raise MapCoordinateError("世界点必须是二维坐标")
    if image_width <= 0 or image_height <= 0:
        raise MapCoordinateError("地图图像尺寸必须为正")
    _positive(width_m, "width_m")
    _positive(height_m, "height_m")
    x, y = float(point[0]), float(point[1])
    return (
        x / float(width_m) * max(image_width - 1, 1),
        (1.0 - y / float(height_m)) * max(image_height - 1, 1),
    )


@dataclass(frozen=True)
class MapCoordinateTransformer:
    width_m: float
    height_m: float
    image_width: int
    image_height: int

    def __post_init__(self) -> None:
        _positive(self.width_m, "width_m")
        _positive(self.height_m, "height_m")
        if self.image_width <= 0 or self.image_height <= 0:
            raise MapCoordinateError("地图图像尺寸必须为正")

    def world_to_pixel(self, xy_m: Sequence[float]) -> Point2D:
        return world_to_map_pixel(
            xy_m,
            self.image_width,
            self.image_height,
            self.width_m,
            self.height_m,
        )

    def pixel_to_world(self, xy_px: Sequence[float]) -> Point2D:
        return map_pixel_to_world(
            xy_px,
            self.image_width,
            self.image_height,
            self.width_m,
            self.height_m,
        )

    def in_field(self, xy_m: Sequence[float], tolerance: float = 1e-9) -> bool:
        if len(xy_m) != 2:
            return False
        x, y = float(xy_m[0]), float(xy_m[1])
        return (
            -tolerance <= x <= self.width_m + tolerance
            and -tolerance <= y <= self.height_m + tolerance
        )


__all__ = [
    "MapCoordinateError",
    "MapCoordinateTransformer",
    "map_pixel_to_world",
    "world_to_map_pixel",
]
