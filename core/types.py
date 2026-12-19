"""MiniRadar 主流程统一数据类型。

所有模块间交换的数据使用明确的单位和坐标约定：

* 像素坐标：图像左上角为原点，u 向右、v 向下；
* 世界坐标：场地左下角为原点，X 向右、Y 向上，单位为米；
* 时间：单调时间戳，单位为秒。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable, Sequence

import numpy as np


BoxXYXY = tuple[float, float, float, float]
Point2D = tuple[float, float]


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是有限数值，不能是布尔值")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} 必须是有限数值") from error
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限数值")
    return number


def validate_point(point: Iterable[float], name: str = "point") -> Point2D:
    """校验并归一化二维点。"""
    values = tuple(point)
    if len(values) != 2:
        raise ValueError(f"{name} 必须包含两个数值")
    return (_finite_float(values[0], f"{name}[0]"), _finite_float(values[1], f"{name}[1]"))


def validate_bbox(bbox: Sequence[float], name: str = "bbox_xyxy") -> BoxXYXY:
    """校验并归一化 ``[x1, y1, x2, y2]`` 像素框。"""
    values = tuple(bbox)
    if len(values) != 4:
        raise ValueError(f"{name} 必须包含四个数值")
    x1, y1, x2, y2 = (_finite_float(item, name) for item in values)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"{name} 必须满足 x2 > x1 且 y2 > y1")
    return (x1, y1, x2, y2)


@dataclass
class ArmorDetection:
    """全图像素坐标中的装甲板检测结果。"""

    bbox_xyxy: BoxXYXY
    confidence: float
    robot_id: str | None = None
    class_id: int | None = None
    class_name: str | None = None
    simulated: bool = False

    def __post_init__(self) -> None:
        self.bbox_xyxy = validate_bbox(self.bbox_xyxy, "armor.bbox_xyxy")
        self.confidence = _finite_float(self.confidence, "armor.confidence")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("armor.confidence 必须在 [0, 1] 范围内")
        if self.robot_id is not None:
            self.robot_id = str(self.robot_id)

    @property
    def center_xy(self) -> Point2D:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


@dataclass
class VehicleDetection:
    """车辆检测结果及挂接的装甲板候选。"""

    bbox_xyxy: BoxXYXY
    confidence: float
    armor_candidates: list[ArmorDetection] = field(default_factory=list)
    class_id: int | None = None
    class_name: str | None = None
    simulated: bool = False

    def __post_init__(self) -> None:
        self.bbox_xyxy = validate_bbox(self.bbox_xyxy, "vehicle.bbox_xyxy")
        self.confidence = _finite_float(self.confidence, "vehicle.confidence")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("vehicle.confidence 必须在 [0, 1] 范围内")
        normalized: list[ArmorDetection] = []
        for armor in self.armor_candidates:
            if isinstance(armor, ArmorDetection):
                normalized.append(armor)
            else:
                normalized.append(
                    ArmorDetection(
                        bbox_xyxy=getattr(armor, "bbox_xyxy"),
                        confidence=getattr(armor, "confidence"),
                        robot_id=getattr(armor, "robot_id", None),
                        class_id=getattr(armor, "class_id", None),
                        class_name=getattr(armor, "class_name", None),
                        simulated=bool(getattr(armor, "simulated", False)),
                    )
                )
        self.armor_candidates = normalized

    @property
    def center_xy(self) -> Point2D:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    @property
    def ground_point_uv(self) -> Point2D:
        """车辆默认落地点：检测框底边中心。"""
        x1, _, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) * 0.5, y2)


@dataclass
class FramePacket:
    """一帧输入图像及源时间信息。"""

    frame_id: int
    timestamp_s: float
    image: np.ndarray
    source_id: str
    geometry_id: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.frame_id, bool) or not isinstance(self.frame_id, int):
            raise TypeError("frame_id 必须是整数")
        if self.frame_id < 0:
            raise ValueError("frame_id 不能小于 0")
        self.timestamp_s = _finite_float(self.timestamp_s, "timestamp_s")
        if self.timestamp_s < 0.0:
            raise ValueError("timestamp_s 不能小于 0")
        if not isinstance(self.image, np.ndarray) or self.image.ndim not in (2, 3):
            raise ValueError("image 必须是二维或三维 numpy 数组")
        if self.image.shape[0] <= 0 or self.image.shape[1] <= 0:
            raise ValueError("image 尺寸不能为空")
        if not isinstance(self.source_id, str) or not self.source_id:
            raise ValueError("source_id 必须是非空字符串")
        if self.geometry_id is not None:
            self.geometry_id = str(self.geometry_id)


@dataclass
class TrackState:
    """单帧中的一个跟踪轨迹状态。"""

    track_id: int
    bbox_xyxy: BoxXYXY
    robot_id: str | None
    matched_this_frame: bool
    age: int
    missed_time_s: float
    lifecycle: str = "tentative"
    association_cost: float | None = None
    armor_candidates: list[ArmorDetection] = field(default_factory=list)

    def __post_init__(self) -> None:
        if isinstance(self.track_id, bool) or not isinstance(self.track_id, int):
            raise TypeError("track_id 必须是整数")
        if self.track_id < 0:
            raise ValueError("track_id 不能小于 0")
        self.bbox_xyxy = validate_bbox(self.bbox_xyxy, "track.bbox_xyxy")
        if self.robot_id is not None:
            self.robot_id = str(self.robot_id)
        self.matched_this_frame = bool(self.matched_this_frame)
        if isinstance(self.age, bool) or not isinstance(self.age, int) or self.age < 0:
            raise ValueError("age 必须是非负整数")
        self.missed_time_s = _finite_float(self.missed_time_s, "missed_time_s")
        if self.missed_time_s < 0.0:
            raise ValueError("missed_time_s 不能小于 0")
        if self.association_cost is not None:
            self.association_cost = _finite_float(
                self.association_cost, "association_cost"
            )


@dataclass
class WorldMeasurement:
    """由当前帧真实匹配检测得到的落地点世界坐标测量。"""

    track_id: int
    timestamp_s: float
    ground_uv: Point2D | None
    xy_m: Point2D | None
    valid: bool
    reject_reason: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.track_id, bool) or not isinstance(self.track_id, int):
            raise TypeError("track_id 必须是整数")
        self.timestamp_s = _finite_float(self.timestamp_s, "timestamp_s")
        if self.ground_uv is not None:
            self.ground_uv = validate_point(self.ground_uv, "ground_uv")
        if self.xy_m is not None:
            self.xy_m = validate_point(self.xy_m, "xy_m")
        self.valid = bool(self.valid)
        if self.valid and self.xy_m is None:
            raise ValueError("valid 测量必须提供 xy_m")
        if self.reject_reason is not None:
            self.reject_reason = str(self.reject_reason)


@dataclass
class TargetState:
    """目标在世界坐标中的最终输出状态。"""

    track_id: int
    robot_id: str | None
    bbox_xyxy: BoxXYXY
    raw_xy_m: Point2D | None
    xy_m: Point2D | None
    velocity_mps: Point2D | None
    covariance: np.ndarray | None
    timestamp_s: float
    is_predicted: bool
    lifecycle: str
    measurement_present: bool = False
    measurement_accepted: bool = False
    reject_reason: str | None = None
    mahalanobis_sq: float | None = None
    prediction_age_s: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.track_id, bool) or not isinstance(self.track_id, int):
            raise TypeError("track_id 必须是整数")
        if self.robot_id is not None:
            self.robot_id = str(self.robot_id)
        self.bbox_xyxy = validate_bbox(self.bbox_xyxy, "target.bbox_xyxy")
        if self.raw_xy_m is not None:
            self.raw_xy_m = validate_point(self.raw_xy_m, "raw_xy_m")
        if self.xy_m is not None:
            self.xy_m = validate_point(self.xy_m, "xy_m")
        if self.velocity_mps is not None:
            self.velocity_mps = validate_point(self.velocity_mps, "velocity_mps")
        if self.covariance is not None:
            covariance = np.asarray(self.covariance, dtype=np.float64)
            if covariance.shape != (4, 4) or not np.isfinite(covariance).all():
                raise ValueError("covariance 必须是有限 4×4 矩阵")
            self.covariance = covariance
        self.timestamp_s = _finite_float(self.timestamp_s, "timestamp_s")
        self.is_predicted = bool(self.is_predicted)
        self.measurement_present = bool(self.measurement_present)
        self.measurement_accepted = bool(self.measurement_accepted)
        if self.mahalanobis_sq is not None:
            self.mahalanobis_sq = _finite_float(
                self.mahalanobis_sq, "mahalanobis_sq"
            )
        self.prediction_age_s = _finite_float(
            self.prediction_age_s, "prediction_age_s"
        )


__all__ = [
    "ArmorDetection",
    "BoxXYXY",
    "FramePacket",
    "Point2D",
    "TargetState",
    "TrackState",
    "VehicleDetection",
    "WorldMeasurement",
    "validate_bbox",
    "validate_point",
]
