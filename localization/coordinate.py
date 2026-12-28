"""世界坐标、场地图像素、边界检查与完整落地点定位。

世界坐标始终使用米：原点在场地左下角，X 向右，Y 向上。
地图底图像素坐标原点在左上角，因此显示转换需要翻转 Y 轴。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from core.config import HomographyConfig, MapConfig
from core.types import WorldMeasurement

from .calibration import (
    CalibrationError,
    HomographyCalibration,
    OutOfBoundsError,
    ProjectionError,
)
from .ground_point import bottom_center
from .perspective import (
    DEFAULT_DENOMINATOR_EPS,
    pixel_to_world,
    validate_homography_matrix,
)

BOUNDARY_EPSILON_M = 1e-9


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


def _point2d(value: Any, label: str) -> tuple[float, float]:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise CalibrationError(f"{label} 必须是二元素坐标")
    return (
        _finite_number(value[0], f"{label}[0]"),
        _finite_number(value[1], f"{label}[1]"),
    )


@dataclass(frozen=True, slots=True)
class WorldBounds:
    """以左下角为原点的米制场地区域。"""

    width_m: float
    height_m: float

    def __post_init__(self) -> None:
        width = _finite_number(self.width_m, "width_m")
        height = _finite_number(self.height_m, "height_m")
        if width <= 0 or height <= 0:
            raise CalibrationError("场地宽高必须大于 0")
        object.__setattr__(self, "width_m", width)
        object.__setattr__(self, "height_m", height)

    @classmethod
    def from_map_config(cls, config: MapConfig) -> WorldBounds:
        if (
            config.origin != "bottom_left"
            or config.x_axis != "right"
            or config.y_axis != "up"
        ):
            raise CalibrationError("地图坐标轴必须是左下原点、X 向右、Y 向上")
        return cls(config.width_m, config.height_m)

    def contains(self, xy_m: Any, *, margin_m: float = 0.0) -> bool:
        """检查坐标是否位于场地内；默认包含边界。"""

        margin = _finite_number(margin_m, "margin_m")
        if margin < 0:
            raise CalibrationError("margin_m 不能小于 0")
        x, y = _point2d(xy_m, "xy_m")
        if margin * 2.0 > min(self.width_m, self.height_m):
            return False
        epsilon = BOUNDARY_EPSILON_M if margin == 0.0 else 0.0
        return (
            margin - epsilon <= x <= self.width_m - margin + epsilon
            and margin - epsilon <= y <= self.height_m - margin + epsilon
        )

    def require(self, xy_m: Any) -> tuple[float, float]:
        xy = _point2d(xy_m, "xy_m")
        if not self.contains(xy):
            raise OutOfBoundsError(xy, (self.width_m, self.height_m))
        return xy


def world_to_map_pixel(
    point: Any,
    image_width: int,
    image_height: int,
    width_m: float,
    height_m: float,
) -> tuple[float, float]:
    """把世界坐标米转换为地图底图像素；Y 轴按图像原点翻转。"""

    x_m, y_m = _point2d(point, "world_xy_m")
    width_px = _finite_number(image_width, "image_width")
    height_px = _finite_number(image_height, "image_height")
    world_width = _finite_number(width_m, "width_m")
    world_height = _finite_number(height_m, "height_m")
    if width_px < 2 or height_px < 2 or world_width <= 0 or world_height <= 0:
        raise CalibrationError("地图像素尺寸必须至少为 2，场地宽高必须大于 0")
    return (
        x_m / world_width * (width_px - 1.0),
        (1.0 - y_m / world_height) * (height_px - 1.0),
    )


def map_pixel_to_world(
    point: Any,
    image_width: int,
    image_height: int,
    width_m: float,
    height_m: float,
) -> tuple[float, float]:
    """把地图底图像素转换为左下原点世界坐标米。"""

    pixel_x, pixel_y = _point2d(point, "map_pixel")
    width_px = _finite_number(image_width, "image_width")
    height_px = _finite_number(image_height, "image_height")
    world_width = _finite_number(width_m, "width_m")
    world_height = _finite_number(height_m, "height_m")
    if width_px < 2 or height_px < 2 or world_width <= 0 or world_height <= 0:
        raise CalibrationError("地图像素尺寸必须至少为 2，场地宽高必须大于 0")
    return (
        pixel_x / (width_px - 1.0) * world_width,
        (1.0 - pixel_y / (height_px - 1.0)) * world_height,
    )


@dataclass(frozen=True, slots=True)
class LocalizationResult:
    """一次原始落地点投影的结果；无定义投影的 ``xy_m`` 为 ``None``。"""

    ground_uv: tuple[float, float]
    xy_m: tuple[float, float] | None
    valid: bool
    reject_reason: str | None = None

    def to_world_measurement(
        self, *, track_id: int, timestamp_s: float
    ) -> WorldMeasurement:
        return WorldMeasurement(
            track_id=track_id,
            timestamp_s=timestamp_s,
            ground_uv=self.ground_uv,
            xy_m=self.xy_m,
            valid=self.valid,
            reject_reason=self.reject_reason,
        )


class WorldLocator:
    """绑定有效单应性与场地边界的像素到世界定位器。"""

    def __init__(
        self,
        homography: HomographyCalibration | HomographyConfig,
        bounds: WorldBounds,
        *,
        denominator_epsilon: float = DEFAULT_DENOMINATOR_EPS,
    ) -> None:
        if isinstance(homography, HomographyConfig):
            homography = HomographyCalibration.from_config(homography)
        if not isinstance(homography, HomographyCalibration):
            raise TypeError(
                "homography 必须是 HomographyCalibration 或 HomographyConfig"
            )
        if not isinstance(bounds, WorldBounds):
            raise TypeError("bounds 必须是 WorldBounds")
        if (
            isinstance(denominator_epsilon, bool)
            or not isinstance(denominator_epsilon, (int, float))
            or not math.isfinite(float(denominator_epsilon))
            or denominator_epsilon <= 0
        ):
            raise CalibrationError("denominator_epsilon 必须是有限正数")
        if homography.map_size is not None and (
            not math.isclose(
                homography.map_size[0],
                bounds.width_m,
                rel_tol=1e-9,
                abs_tol=1e-9,
            )
            or not math.isclose(
                homography.map_size[1],
                bounds.height_m,
                rel_tol=1e-9,
                abs_tol=1e-9,
            )
        ):
            raise CalibrationError(
                f"单应性 map_size={homography.map_size} 与场地边界 "
                f"{(bounds.width_m, bounds.height_m)} 不一致"
            )
        self.homography = homography
        self.H = validate_homography_matrix(homography.H)
        self.bounds = bounds
        self.geometry_id = homography.geometry_id
        self.image_size = homography.image_size
        self.denominator_epsilon = float(denominator_epsilon)

    @classmethod
    def from_configs(
        cls,
        homography_config: HomographyConfig,
        map_config: MapConfig,
        *,
        expected_image_size: tuple[int, int] | None = None,
    ) -> WorldLocator:
        homography = HomographyCalibration.from_config(homography_config)
        if expected_image_size is not None:
            homography.require_frame_size(expected_image_size)
        bounds = WorldBounds.from_map_config(map_config)
        if homography.map_size is not None and (
            not math.isclose(
                homography.map_size[0],
                bounds.width_m,
                rel_tol=1e-9,
                abs_tol=1e-9,
            )
            or not math.isclose(
                homography.map_size[1],
                bounds.height_m,
                rel_tol=1e-9,
                abs_tol=1e-9,
            )
        ):
            raise CalibrationError(
                f"单应性 map_size={homography.map_size} 与 map.yaml "
                f"{(bounds.width_m, bounds.height_m)} 不一致"
            )
        return cls(homography, bounds)

    def contains_world(self, xy_m: Any, *, margin_m: float = 0.0) -> bool:
        return self.bounds.contains(xy_m, margin_m=margin_m)

    def pixel_to_world(
        self,
        ground_uv: Any,
        *,
        check_bounds: bool = True,
    ) -> tuple[float, float]:
        """投影一个像素点；投影无定义或越界时抛出异常。"""

        xy = pixel_to_world(
            self.H,
            ground_uv,
            denominator_epsilon=self.denominator_epsilon,
        )
        if check_bounds and not self.bounds.contains(xy):
            raise OutOfBoundsError(xy, (self.bounds.width_m, self.bounds.height_m))
        return xy

    def locate_ground_point(self, ground_uv: Any) -> LocalizationResult:
        """返回带拒绝原因的结果，供逐帧测量链路使用而不抛出常规无效输入。"""

        try:
            uv = _point2d(ground_uv, "ground_uv")
        except CalibrationError as error:
            # WorldMeasurement 要求 ground_uv 有限；无效框/点应在更早阶段拒绝。
            raise error
        try:
            xy = pixel_to_world(
                self.H,
                uv,
                denominator_epsilon=self.denominator_epsilon,
            )
        except ProjectionError as error:
            return LocalizationResult(
                ground_uv=uv,
                xy_m=None,
                valid=False,
                reject_reason=str(error),
            )
        if not self.bounds.contains(xy):
            return LocalizationResult(
                ground_uv=uv,
                xy_m=xy,
                valid=False,
                reject_reason=(
                    f"世界坐标 ({xy[0]:.4f}, {xy[1]:.4f}) m 超出 "
                    f"X=[0, {self.bounds.width_m}], "
                    f"Y=[0, {self.bounds.height_m}] m"
                ),
            )
        return LocalizationResult(ground_uv=uv, xy_m=xy, valid=True)

    def locate_bbox(
        self,
        bbox_xyxy: Any,
        *,
        offset_px: tuple[float, float] = (0.0, 0.0),
    ) -> LocalizationResult:
        """从车辆框底边中心计算落地点并转换到世界坐标。"""

        ground_uv = bottom_center(bbox_xyxy, offset_px=offset_px)
        return self.locate_ground_point(ground_uv)

    def to_world_measurement(
        self,
        *,
        track_id: int,
        timestamp_s: float,
        bbox_xyxy: Any,
        offset_px: tuple[float, float] = (0.0, 0.0),
    ) -> WorldMeasurement:
        """生成当前帧真实检测对应的 ``WorldMeasurement``。"""

        return self.locate_bbox(
            bbox_xyxy, offset_px=offset_px
        ).to_world_measurement(
            track_id=track_id,
            timestamp_s=timestamp_s,
        )
