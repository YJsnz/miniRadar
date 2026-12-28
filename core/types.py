"""MiniRadar 模块间共享的数据类型。

坐标约定：
* ``bbox_xyxy`` 使用输入图像像素坐标，格式为 ``(x1, y1, x2, y2)``。
* ``ground_uv`` 使用图像像素坐标 ``(u, v)``。
* ``xy_m`` 使用场地世界坐标米制 ``(X, Y)``，原点在场地左下角。
* ``velocity_mps`` 使用 ``(Vx, Vy)``，单位米/秒。
* 时间戳统一使用单调时钟，单位秒。

坐标字段使用有限的 Python 浮点数元组，便于记录为 JSON；图像和协方差矩阵
使用 NumPy 数组并显式校验形状与 dtype。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray


BBoxXYXY: TypeAlias = tuple[float, float, float, float]
Point2D: TypeAlias = tuple[float, float]

LIFECYCLE_STATES = frozenset({"tentative", "confirmed", "lost", "deleted"})


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是有限浮点数")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} 必须是有限浮点数") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} 必须是有限浮点数")
    return result


def _point2d(value: object, name: str) -> Point2D:
    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            raise ValueError(f"{name} 必须是一维二元素坐标")
        value = value.tolist()
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{name} 必须是 (x, y) 二元素坐标")
    return (
        _finite_float(value[0], f"{name}[0]"),
        _finite_float(value[1], f"{name}[1]"),
    )


def _bbox(value: object, name: str) -> BBoxXYXY:
    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            raise ValueError(f"{name} 必须是一维四元素边界框")
        value = value.tolist()
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        raise ValueError(f"{name} 必须是 (x1, y1, x2, y2) 四元素边界框")
    x1, y1, x2, y2 = (
        _finite_float(value[index], f"{name}[{index}]") for index in range(4)
    )
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"{name} 必须满足 x2 > x1 且 y2 > y1")
    return (x1, y1, x2, y2)


def _confidence(value: object) -> float:
    result = _finite_float(value, "confidence")
    if not 0.0 <= result <= 1.0:
        raise ValueError("confidence 必须在 [0, 1] 范围内")
    return result


def _non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} 必须是整数")
    if value < 0:
        raise ValueError(f"{name} 不能小于 0")
    return value


def _timestamp(value: object, name: str = "timestamp_s") -> float:
    result = _finite_float(value, name)
    if result < 0.0:
        raise ValueError(f"{name} 不能小于 0")
    return result


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} 必须是 bool")
    return value


@dataclass(slots=True)
class FramePacket:
    """一帧输入图像及其几何和时间上下文。"""

    frame_id: int
    timestamp_s: float
    image: NDArray[np.uint8]
    source_id: str
    geometry_id: str

    def __post_init__(self) -> None:
        self.frame_id = _non_negative_int(self.frame_id, "frame_id")
        self.timestamp_s = _timestamp(self.timestamp_s)
        if not isinstance(self.image, np.ndarray):
            raise TypeError("image 必须是 NumPy 数组")
        if self.image.dtype != np.uint8:
            raise ValueError("image 的 dtype 必须是 uint8")
        if self.image.ndim != 3 or self.image.shape[2] != 3:
            raise ValueError("image 必须是 H×W×3 的 BGR uint8 数组")
        if self.image.shape[0] <= 0 or self.image.shape[1] <= 0:
            raise ValueError("image 的宽高必须大于 0")
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise ValueError("source_id 必须是非空字符串")
        if not isinstance(self.geometry_id, str) or not self.geometry_id.strip():
            raise ValueError("geometry_id 必须是非空字符串")
        self.source_id = self.source_id.strip()
        self.geometry_id = self.geometry_id.strip()

    @property
    def image_size(self) -> tuple[int, int]:
        """返回 ``(width, height)``。"""

        return (int(self.image.shape[1]), int(self.image.shape[0]))


@dataclass(slots=True)
class ArmorDetection:
    """第二层模型识别出的装甲板，坐标已恢复到全图。"""

    bbox_xyxy: BBoxXYXY
    robot_id: str | None
    confidence: float

    def __post_init__(self) -> None:
        self.bbox_xyxy = _bbox(self.bbox_xyxy, "bbox_xyxy")
        if self.robot_id is not None:
            if not isinstance(self.robot_id, str) or not self.robot_id.strip():
                raise ValueError("robot_id 必须是非空字符串或 None")
            self.robot_id = self.robot_id.strip()
        self.confidence = _confidence(self.confidence)


@dataclass(slots=True)
class VehicleDetection:
    """第一层车辆检测；``armor_candidates`` 属于该车辆 ROI。"""

    bbox_xyxy: BBoxXYXY
    confidence: float
    armor_candidates: list[ArmorDetection] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.bbox_xyxy = _bbox(self.bbox_xyxy, "bbox_xyxy")
        self.confidence = _confidence(self.confidence)
        if not isinstance(self.armor_candidates, list):
            raise TypeError("armor_candidates 必须是 ArmorDetection 列表")
        if not all(isinstance(item, ArmorDetection) for item in self.armor_candidates):
            raise TypeError("armor_candidates 只能包含 ArmorDetection")


@dataclass(slots=True)
class TrackState:
    """跨帧跟踪状态；``track_id`` 与装甲板身份 ``robot_id`` 分离。"""

    track_id: int
    bbox_xyxy: BBoxXYXY
    robot_id: str | None
    matched_this_frame: bool
    age: int
    missed_time_s: float
    hits: int = 0
    lifecycle: str = "tentative"
    association_cost: float | None = None
    occluded: bool = False

    def __post_init__(self) -> None:
        self.track_id = _non_negative_int(self.track_id, "track_id")
        self.bbox_xyxy = _bbox(self.bbox_xyxy, "bbox_xyxy")
        if self.robot_id is not None:
            if not isinstance(self.robot_id, str) or not self.robot_id.strip():
                raise ValueError("robot_id 必须是非空字符串或 None")
            self.robot_id = self.robot_id.strip()
        self.matched_this_frame = _require_bool(
            self.matched_this_frame, "matched_this_frame"
        )
        self.age = _non_negative_int(self.age, "age")
        self.missed_time_s = _timestamp(self.missed_time_s, "missed_time_s")
        self.hits = _non_negative_int(self.hits, "hits")
        if self.lifecycle not in LIFECYCLE_STATES:
            allowed = ", ".join(sorted(LIFECYCLE_STATES))
            raise ValueError(f"lifecycle 必须是以下之一：{allowed}")
        if self.association_cost is not None:
            self.association_cost = _finite_float(
                self.association_cost, "association_cost"
            )
        self.occluded = _require_bool(self.occluded, "occluded")


@dataclass(slots=True)
class WorldMeasurement:
    """当前帧真实关联检测生成的原始世界坐标测量。

    无效测量的 ``xy_m`` 可以是 ``None``；预测值不得写入此对象。
    """

    track_id: int
    timestamp_s: float
    ground_uv: Point2D
    xy_m: Point2D | None
    valid: bool
    reject_reason: str | None = None

    def __post_init__(self) -> None:
        self.track_id = _non_negative_int(self.track_id, "track_id")
        self.timestamp_s = _timestamp(self.timestamp_s)
        self.ground_uv = _point2d(self.ground_uv, "ground_uv")
        if self.xy_m is not None:
            self.xy_m = _point2d(self.xy_m, "xy_m")
        self.valid = _require_bool(self.valid, "valid")
        if self.valid and self.xy_m is None:
            raise ValueError("valid=True 时 xy_m 不能为 None")
        if self.reject_reason is not None:
            if not isinstance(self.reject_reason, str) or not self.reject_reason.strip():
                raise ValueError("reject_reason 必须是非空字符串或 None")
            self.reject_reason = self.reject_reason.strip()


@dataclass(slots=True)
class TargetState:
    """对外的目标状态快照；缺失原始测量时 ``raw_xy_m`` 必须为 ``None``。"""

    track_id: int
    robot_id: str | None
    bbox_xyxy: BBoxXYXY
    raw_xy_m: Point2D | None
    xy_m: Point2D | None
    velocity_mps: Point2D | None
    covariance: NDArray[np.float64] | None
    timestamp_s: float
    is_predicted: bool
    lifecycle: str

    def __post_init__(self) -> None:
        self.track_id = _non_negative_int(self.track_id, "track_id")
        if self.robot_id is not None:
            if not isinstance(self.robot_id, str) or not self.robot_id.strip():
                raise ValueError("robot_id 必须是非空字符串或 None")
            self.robot_id = self.robot_id.strip()
        self.bbox_xyxy = _bbox(self.bbox_xyxy, "bbox_xyxy")
        if self.raw_xy_m is not None:
            self.raw_xy_m = _point2d(self.raw_xy_m, "raw_xy_m")
        if self.xy_m is not None:
            self.xy_m = _point2d(self.xy_m, "xy_m")
        if self.velocity_mps is not None:
            self.velocity_mps = _point2d(self.velocity_mps, "velocity_mps")
        if self.covariance is not None:
            covariance = np.asarray(self.covariance, dtype=np.float64)
            if covariance.shape != (4, 4):
                raise ValueError("covariance 必须是 4×4 数组")
            if not np.isfinite(covariance).all():
                raise ValueError("covariance 不能包含非有限数值")
            self.covariance = covariance.copy()
        self.timestamp_s = _timestamp(self.timestamp_s)
        self.is_predicted = _require_bool(self.is_predicted, "is_predicted")
        if self.lifecycle not in LIFECYCLE_STATES:
            allowed = ", ".join(sorted(LIFECYCLE_STATES))
            raise ValueError(f"lifecycle 必须是以下之一：{allowed}")
