"""确定性合成相机：不依赖硬件、模型权重或系统时钟。"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Sequence

import cv2
import numpy as np

from .base import Camera, CameraError


SYNTHETIC_WIDTH = 1280
SYNTHETIC_HEIGHT = 720
SYNTHETIC_FPS = 30.0
SYNTHETIC_SEED = 2027
SYNTHETIC_FIELD_MIN_M = 0.35
SYNTHETIC_FIELD_MAX_M = 7.65

# 场地世界坐标 (X 向右、Y 向上) 到 1280×720 模拟图像像素。
# 与 config/synthetic.yaml 中 H 的逆矩阵一致。
_BASE_WORLD_TO_IMAGE = np.array(
    [
        [85.0, 49.52380952380953, 300.0],
        [0.0, -61.01190476190476, 650.0],
        [0.0, 0.07738095238095238, 1.0],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True, slots=True)
class SyntheticVehicle:
    """模拟场景中的一个已知目标，不表示真实检测结果。"""

    ground_truth_id: str
    robot_id: str
    start_xy_m: tuple[float, float]
    velocity_mps: tuple[float, float]

    def __post_init__(self) -> None:
        if not isinstance(self.ground_truth_id, str) or not self.ground_truth_id.strip():
            raise ValueError("ground_truth_id 不能为空")
        if not isinstance(self.robot_id, str) or not self.robot_id.strip():
            raise ValueError("robot_id 不能为空")
        for name, pair in (
            ("start_xy_m", self.start_xy_m),
            ("velocity_mps", self.velocity_mps),
        ):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"{name} 必须是二元素坐标")
            if not all(
                isinstance(item, (int, float))
                and not isinstance(item, bool)
                and math.isfinite(float(item))
                for item in pair
            ):
                raise ValueError(f"{name} 必须是有限数值")


DEFAULT_SYNTHETIC_VEHICLES = (
    SyntheticVehicle("vehicle_a", "R3", (1.0, 2.0), (0.8, 0.35)),
    SyntheticVehicle("vehicle_b", "R4", (7.0, 6.0), (-0.6, -0.25)),
)


@dataclass(frozen=True, slots=True)
class SyntheticVehicleBox:
    """模拟场景中一个目标的已知边界框；仅用于模拟检测对照。"""

    ground_truth_id: str
    robot_id: str
    bbox_xyxy: tuple[float, float, float, float]
    world_xy_m: tuple[float, float]
    velocity_mps: tuple[float, float]


def synthetic_geometry_id(width: int, height: int) -> str:
    """生成仅属于模拟相机尺寸的几何 ID，与正式标定 ID 保持同格式。"""

    if width <= 0 or height <= 0:
        raise ValueError("模拟图像宽高必须大于 0")
    scale_x = width / SYNTHETIC_WIDTH
    scale_y = height / SYNTHETIC_HEIGHT
    profile: dict[str, Any] = {
        "camera_mode": "synthetic",
        "image_size": [width, height],
        "K": [
            [1000.0 * scale_x, 0.0, width / 2.0],
            [0.0, 1000.0 * scale_y, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        "D": [0.0, 0.0, 0.0, 0.0, 0.0],
        "K_new": [
            [1000.0 * scale_x, 0.0, width / 2.0],
            [0.0, 1000.0 * scale_y, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        "distortion_model": "opencv_pinhole_5",
    }
    canonical = json.dumps(
        profile, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


SYNTHETIC_GEOMETRY_ID = synthetic_geometry_id(
    SYNTHETIC_WIDTH, SYNTHETIC_HEIGHT
)


def _reflecting_position(value: float) -> float:
    """将超出一维场地范围的位置按匀速运动轨迹镜像回场地。"""

    low = SYNTHETIC_FIELD_MIN_M
    high = SYNTHETIC_FIELD_MAX_M
    span = high - low
    phase = (value - low) % (2.0 * span)
    return low + (phase if phase <= span else 2.0 * span - phase)


class SyntheticCamera(Camera):
    """输出确定性 BGR 图像的模拟相机。

    相同构造参数、帧号与对象配置始终生成完全相同的像素。模拟时钟直接由
    ``frame_id / fps`` 得出，不使用系统墙钟，因此适用于离线回归测试。
    """

    def __init__(
        self,
        width: int = SYNTHETIC_WIDTH,
        height: int = SYNTHETIC_HEIGHT,
        fps: float = SYNTHETIC_FPS,
        seed: int = SYNTHETIC_SEED,
        start_frame_id: int = 0,
        vehicles: Sequence[SyntheticVehicle] | None = None,
        annotate: bool = True,
    ) -> None:
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError("width 必须是正整数")
        if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
            raise ValueError("height 必须是正整数")
        if (
            isinstance(fps, bool)
            or not isinstance(fps, (int, float))
            or not math.isfinite(float(fps))
            or fps <= 0
        ):
            raise ValueError("fps 必须是有限正数")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed 必须是非负整数")
        if (
            isinstance(start_frame_id, bool)
            or not isinstance(start_frame_id, int)
            or start_frame_id < 0
        ):
            raise ValueError("start_frame_id 必须是非负整数")

        self.width = width
        self.height = height
        self.fps = float(fps)
        self.seed = seed
        self.start_frame_id = start_frame_id
        self.annotate = bool(annotate)
        self.vehicles = tuple(
            DEFAULT_SYNTHETIC_VEHICLES if vehicles is None else vehicles
        )
        if not all(isinstance(item, SyntheticVehicle) for item in self.vehicles):
            raise TypeError("vehicles 只能包含 SyntheticVehicle")
        self.geometry_id = synthetic_geometry_id(width, height)
        scale = np.diag(
            [width / SYNTHETIC_WIDTH, height / SYNTHETIC_HEIGHT, 1.0]
        )
        self._world_to_image = scale @ _BASE_WORLD_TO_IMAGE
        self._is_open = False
        self.frame_id = start_frame_id
        self.last_timestamp_s: float | None = None

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def image_size(self) -> tuple[int, int]:
        return (self.width, self.height)

    def open(self) -> None:
        if self._is_open:
            return
        self.frame_id = self.start_frame_id
        self.last_timestamp_s = None
        self._is_open = True

    def close(self) -> None:
        self._is_open = False

    def _project_world(self, x_m: float, y_m: float) -> tuple[float, float]:
        point = self._world_to_image @ np.array([x_m, y_m, 1.0])
        if abs(float(point[2])) < 1e-12:
            raise CameraError("模拟目标投影到无穷远")
        return (float(point[0] / point[2]), float(point[1] / point[2]))

    def _project_polygon(
        self, points: Sequence[tuple[float, float]]
    ) -> np.ndarray:
        projected = [self._project_world(x, y) for x, y in points]
        return np.rint(projected).astype(np.int32).reshape(-1, 1, 2)

    def _vehicle_motion(
        self, vehicle: SyntheticVehicle, frame_id: int
    ) -> tuple[float, float, float, float]:
        phase_s = (self.seed % 1000) / 1000.0
        timestamp_s = phase_s + frame_id / self.fps
        raw_x = vehicle.start_xy_m[0] + vehicle.velocity_mps[0] * timestamp_s
        raw_y = vehicle.start_xy_m[1] + vehicle.velocity_mps[1] * timestamp_s
        x_m = _reflecting_position(raw_x)
        y_m = _reflecting_position(raw_y)
        low = SYNTHETIC_FIELD_MIN_M
        high = SYNTHETIC_FIELD_MAX_M
        span = high - low
        x_forward = ((raw_x - low) % (2.0 * span)) <= span
        y_forward = ((raw_y - low) % (2.0 * span)) <= span
        return (
            x_m,
            y_m,
            vehicle.velocity_mps[0] * (1.0 if x_forward else -1.0),
            vehicle.velocity_mps[1] * (1.0 if y_forward else -1.0),
        )

    def _vehicle_box(
        self,
        vehicle: SyntheticVehicle,
        index: int,
        frame_id: int,
    ) -> SyntheticVehicleBox:
        x_m, y_m, vx_mps, vy_mps = self._vehicle_motion(vehicle, frame_id)
        center_x, center_y = self._project_world(x_m, y_m)
        perspective = float(np.clip(center_y / max(self.height, 1), 0.0, 1.0))
        box_height = int(round(self.height * (0.038 + 0.034 * perspective)))
        box_width = int(round(box_height * 1.55))
        x1 = int(round(center_x - box_width / 2))
        x2 = x1 + box_width
        # 底边中心对应地面接触点，与 localization.ground_point 的约定一致。
        y2 = int(round(center_y))
        y1 = y2 - box_height
        return SyntheticVehicleBox(
            ground_truth_id=vehicle.ground_truth_id,
            robot_id=vehicle.robot_id,
            bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
            world_xy_m=(x_m, y_m),
            velocity_mps=(vx_mps, vy_mps),
        )

    def ground_truth_boxes(self, frame_id: int) -> tuple[SyntheticVehicleBox, ...]:
        """返回指定帧的解析真值框；不读取像素，也不代表真实模型输出。"""

        if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 0:
            raise ValueError("frame_id 必须是非负整数")
        return tuple(
            self._vehicle_box(vehicle, index, frame_id)
            for index, vehicle in enumerate(self.vehicles)
        )

    def _draw_field(self, image: np.ndarray) -> None:
        corners_world = [(0.0, 0.0), (8.0, 0.0), (8.0, 8.0), (0.0, 8.0)]
        corners_image = self._project_polygon(corners_world)
        cv2.fillConvexPoly(image, corners_image, (38, 55, 43), lineType=cv2.LINE_AA)
        for index in range(1, 8):
            major = index % 2 == 0
            color = (78, 98, 82) if major else (56, 76, 61)
            vertical = self._project_polygon([(float(index), 0.0), (float(index), 8.0)])
            horizontal = self._project_polygon([(0.0, float(index)), (8.0, float(index))])
            cv2.polylines(image, [vertical, horizontal], False, color, 1, cv2.LINE_AA)
            center = self._project_world(float(index), float(index))
            cv2.circle(
                image,
                (int(round(center[0])), int(round(center[1]))),
                3,
                (100, 122, 102),
                -1,
                cv2.LINE_AA,
            )
        cv2.polylines(
            image, [corners_image], True, (182, 205, 185), 2, cv2.LINE_AA
        )

    def _draw_vehicle(
        self,
        image: np.ndarray,
        vehicle: SyntheticVehicle,
        index: int,
        frame_id: int,
    ) -> None:
        synthetic_box = self._vehicle_box(vehicle, index, frame_id)
        x1, y1, x2, y2 = (int(round(value)) for value in synthetic_box.bbox_xyxy)
        center_x = (x1 + x2) / 2.0
        center_y = float(y2)
        palette = ((42, 58, 226), (226, 142, 48), (72, 190, 94), (180, 88, 196))
        color = palette[index % len(palette)]
        cv2.circle(
            image,
            (int(round(center_x)), int(round(center_y))),
            4,
            (230, 240, 235),
            -1,
            cv2.LINE_AA,
        )
        cv2.rectangle(image, (x1, y1), (x2, y2), color, -1, cv2.LINE_AA)
        cv2.rectangle(
            image, (x1, y1), (x2, y2), (232, 240, 236), 1, cv2.LINE_AA
        )
        if not self.annotate:
            return
        label = f"{vehicle.ground_truth_id} {vehicle.robot_id}"
        text_y = max(18, y1 - 7)
        cv2.putText(
            image,
            label,
            (max(6, x1), text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.35, self.height / 1800.0),
            (235, 241, 238),
            1,
            cv2.LINE_AA,
        )

    def render_frame(self, frame_id: int) -> np.ndarray:
        """渲染指定帧；不改变相机当前帧计数。"""

        if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 0:
            raise ValueError("frame_id 必须是非负整数")
        image = np.full((self.height, self.width, 3), (24, 29, 36), dtype=np.uint8)
        self._draw_field(image)
        for index, vehicle in enumerate(self.vehicles):
            self._draw_vehicle(image, vehicle, index, frame_id)

        timestamp_s = frame_id / self.fps
        if self.annotate:
            cv2.putText(
                image,
                "SYNTHETIC INPUT / ANALYTIC SIMULATION",
                (18, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (230, 237, 243),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                f"frame={frame_id} t={timestamp_s:.3f}s seed={self.seed}",
                (18, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (159, 175, 188),
                1,
                cv2.LINE_AA,
            )
        return image

    def read(self, timeout_s: float = 1.0) -> np.ndarray:
        if not self._is_open:
            raise CameraError("模拟相机尚未打开")
        if timeout_s <= 0 or not math.isfinite(float(timeout_s)):
            raise ValueError("timeout_s 必须是有限正数")
        frame_id = self.frame_id
        image = self.render_frame(frame_id)
        self.last_timestamp_s = frame_id / self.fps
        self.frame_id += 1
        return image

    def get_metadata(self) -> dict[str, Any]:
        return {
            "camera_mode": "synthetic",
            "simulated": True,
            "device": {
                "friendly_name": "MiniRadar deterministic synthetic camera",
                "serial": f"synthetic-{self.seed}",
            },
            "output_format": "BGR8",
            "image_size": [self.width, self.height],
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "seed": self.seed,
            "annotate": self.annotate,
            "frame_id": self.frame_id,
            "timestamp_s": self.frame_id / self.fps,
            "geometry_id": self.geometry_id,
            "vehicles": [
                {
                    "ground_truth_id": item.ground_truth_id,
                    "robot_id": item.robot_id,
                    "start_xy_m": list(item.start_xy_m),
                    "velocity_mps": list(item.velocity_mps),
                }
                for item in self.vehicles
            ],
        }

    def __enter__(self) -> SyntheticCamera:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()
