"""不依赖模型的确定性模拟检测器。"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .armor import ArmorDetection
from .detector import DetectionResult, draw_detections
from .roi import Box, validate_image
from .vehicle import VehicleDetection


class SyntheticDetectorError(RuntimeError):
    """模拟检测器参数或取数失败。"""


def _jitter(frame_id: int, channel: int) -> float:
    return math.sin(frame_id * 0.73 + channel * 1.91)


def _camera_scene_boxes(
    frame_id: int,
    width: int,
    height: int,
) -> tuple[Box, Box]:
    """生成与 ``camera.synthetic`` 默认画面相吻合的两个车辆框。"""
    margin = max(24, min(width, height) // 20)
    center_x = margin + int(
        (width - 2 * margin - 1)
        * (0.5 + 0.42 * math.sin(frame_id / 28.0))
    )
    center_y = int(height * (0.5 + 0.16 * math.sin(frame_id / 19.0)))
    vehicle_w = max(18, min(width, height) // 11)
    vehicle_h = max(12, vehicle_w * 2 // 3)
    first = (
        float(center_x - vehicle_w // 2),
        float(center_y - vehicle_h // 2),
        float(center_x + vehicle_w // 2),
        float(center_y + vehicle_h // 2),
    )

    second_progress = ((frame_id * 5) % max(width, 1)) / max(width, 1)
    second_x = int(width * (0.22 + 0.58 * second_progress))
    second_y = int(height * (0.74 + 0.06 * math.cos(frame_id / 23.0)))
    second_size = max(10, vehicle_w // 2)
    second = (
        float(second_x - second_size),
        float(second_y - second_size // 2),
        float(second_x + second_size),
        float(second_y + second_size // 2),
    )
    return first, second


def _armor_in_vehicle(
    vehicle: VehicleDetection,
    robot_id: str,
    confidence: float,
    *,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> ArmorDetection:
    x1, y1, x2, y2 = vehicle.bbox_xyxy
    width = x2 - x1
    height = y2 - y1
    center_x = (x1 + x2) * 0.5 + offset_x * width * 0.12
    center_y = (y1 + y2) * 0.5 + offset_y * height * 0.08
    armor_width = max(4.0, width * 0.32)
    armor_height = max(3.0, height * 0.20)
    return ArmorDetection(
        bbox_xyxy=(
            center_x - armor_width * 0.5,
            center_y - armor_height * 0.5,
            center_x + armor_width * 0.5,
            center_y + armor_height * 0.5,
        ),
        confidence=confidence,
        robot_id=robot_id,
        class_id=None,
        class_name=robot_id,
        simulated=True,
    )


class SyntheticDetector:
    """返回与真实 ``Detector`` 同格式的假检测结果。

    该检测器不读取模型权重，也不从像素中识别目标。默认结果与
    ``camera.synthetic`` 的确定性目标位置一致，主要用于验证 ROI、跟踪、
    定位、可视化和记录链路。所有结果均标记 ``simulated=True``。
    """

    def __init__(
        self,
        *,
        start_frame: int = 0,
        dropout_every: int = 0,
        noise_px: float = 0.0,
        max_vehicles: int = 2,
    ) -> None:
        if not isinstance(start_frame, int) or start_frame < 0:
            raise ValueError("start_frame 必须是非负整数")
        if not isinstance(dropout_every, int) or dropout_every < 0:
            raise ValueError("dropout_every 必须是非负整数")
        if not math.isfinite(float(noise_px)) or float(noise_px) < 0:
            raise ValueError("noise_px 必须是非负有限数")
        if max_vehicles not in (1, 2):
            raise ValueError("SyntheticDetector 的 max_vehicles 只能是 1 或 2")
        self.frame_id = int(start_frame)
        self.dropout_every = int(dropout_every)
        self.noise_px = float(noise_px)
        self.max_vehicles = int(max_vehicles)

    def reset(self, start_frame: int = 0) -> None:
        if not isinstance(start_frame, int) or start_frame < 0:
            raise ValueError("start_frame 必须是非负整数")
        self.frame_id = start_frame

    def get_metadata(self) -> dict[str, Any]:
        return {
            "detector_mode": "synthetic",
            "simulated": True,
            "start_or_current_frame": self.frame_id,
            "dropout_every": self.dropout_every,
            "noise_px": self.noise_px,
            "max_vehicles": self.max_vehicles,
        }

    def detect(self, image: np.ndarray) -> DetectionResult:
        validate_image(image, "image")
        height, width = image.shape[:2]
        current_frame = self.frame_id
        self.frame_id += 1
        if self.dropout_every and current_frame % self.dropout_every == 0:
            return DetectionResult(
                frame_size=(width, height),
                simulated=True,
                metadata={"synthetic_frame_id": current_frame, "dropped": True},
            )

        first_box, second_box = _camera_scene_boxes(
            current_frame,
            width,
            height,
        )
        boxes = [first_box, second_box][: self.max_vehicles]
        vehicles: list[VehicleDetection] = []
        for index, box in enumerate(boxes):
            jitter_x = _jitter(current_frame + index * 7, index) * self.noise_px
            jitter_y = _jitter(current_frame + index * 11, index + 3) * self.noise_px
            shifted = (
                max(0.0, min(float(width), box[0] + jitter_x)),
                max(0.0, min(float(height), box[1] + jitter_y)),
                max(0.0, min(float(width), box[2] + jitter_x)),
                max(0.0, min(float(height), box[3] + jitter_y)),
            )
            if shifted[2] <= shifted[0] or shifted[3] <= shifted[1]:
                continue
            confidence = 0.98 - index * 0.04
            vehicle = VehicleDetection(
                bbox_xyxy=tuple(float(value) for value in shifted),
                confidence=confidence,
                class_id=0,
                class_name="car",
                simulated=True,
            )
            robot_id = "R3" if index == 0 else ("B2" if current_frame % 2 else "B1")
            armor = _armor_in_vehicle(
                vehicle,
                robot_id,
                confidence=0.92 - index * 0.05,
                offset_x=_jitter(current_frame, index + 5),
                offset_y=_jitter(current_frame, index + 9),
            )
            vehicle.armor_candidates = [armor]
            vehicles.append(vehicle)
        return DetectionResult(
            frame_size=(width, height),
            vehicles=vehicles,
            simulated=True,
            metadata={
                "synthetic_frame_id": current_frame,
                "dropped": False,
                "detector_mode": "synthetic",
            },
        )

    @staticmethod
    def draw(image: np.ndarray, result: DetectionResult) -> np.ndarray:
        return draw_detections(image, result)


__all__ = ["SyntheticDetector", "SyntheticDetectorError"]
