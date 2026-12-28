"""真实双层 YOLOv5 检测器：车辆检测 → 车辆 ROI → 装甲板及身份识别。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torchvision.ops import nms

from core.config import DetectorConfig, load_detector_config, resolve_path
from core.types import ArmorDetection, VehicleDetection

from .armor import ArmorDetector
from .roi import crop_roi, map_roi_box_to_frame
from .vehicle import VehicleDetector


@dataclass(frozen=True, slots=True)
class _OwnedArmor:
    owner_index: int
    detection: ArmorDetection


def _validate_frame(frame_bgr: np.ndarray) -> None:
    if (
        not isinstance(frame_bgr, np.ndarray)
        or frame_bgr.dtype != np.uint8
        or frame_bgr.ndim != 3
        or frame_bgr.shape[2] != 3
        or frame_bgr.shape[0] <= 0
        or frame_bgr.shape[1] <= 0
    ):
        raise ValueError("检测输入必须是 H×W×3 的 BGR uint8 数组")


class Detector:
    """加载两层真实模型并输出带装甲板候选的车辆检测结果。"""

    simulated = False
    model_format = "yolov5_pt"

    def __init__(
        self,
        vehicle_detector: VehicleDetector,
        armor_detector: ArmorDetector,
    ) -> None:
        if not isinstance(vehicle_detector, VehicleDetector):
            raise TypeError("vehicle_detector 必须是 VehicleDetector")
        if not isinstance(armor_detector, ArmorDetector):
            raise TypeError("armor_detector 必须是 ArmorDetector")
        self.vehicle_detector = vehicle_detector
        self.armor_detector = armor_detector

    @classmethod
    def from_files(
        cls,
        vehicle_model: str | Path | None = None,
        armor_model: str | Path | None = None,
        config: str | Path | DetectorConfig = "config/detector.yaml",
        device: str | torch.device | None = "auto",
    ) -> Detector:
        """按工具约定加载配置和两层权重；显式路径可覆盖配置中的路径。"""

        detector_config = (
            config
            if isinstance(config, DetectorConfig)
            else load_detector_config(config)
        )
        vehicle_weights = (
            resolve_path(vehicle_model)
            if vehicle_model is not None
            else detector_config.vehicle.weights
        )
        armor_weights = (
            resolve_path(armor_model)
            if armor_model is not None
            else detector_config.armor.weights
        )
        vehicle = VehicleDetector.from_config(
            detector_config.vehicle,
            weights=vehicle_weights,
            device=device,
        )
        armor = ArmorDetector.from_config(
            detector_config.armor,
            weights=armor_weights,
            device=device,
        )
        return cls(vehicle_detector=vehicle, armor_detector=armor)

    @property
    def device(self) -> torch.device:
        return self.vehicle_detector.device

    @staticmethod
    def _deduplicate_armors(items: Sequence[_OwnedArmor]) -> list[_OwnedArmor]:
        """对重叠车辆 ROI 产生的重复装甲板做全局 IoU 去重。"""

        if len(items) <= 1:
            return list(items)
        boxes = torch.tensor(
            [item.detection.bbox_xyxy for item in items],
            dtype=torch.float32,
        )
        scores = torch.tensor(
            [item.detection.confidence for item in items],
            dtype=torch.float32,
        )
        selected = nms(boxes, scores, 0.5)
        return [items[int(index)] for index in selected.tolist()]

    def detect(self, frame_bgr: np.ndarray) -> list[VehicleDetection]:
        """执行两层推理，并把所有装甲板坐标恢复到全图。"""

        _validate_frame(frame_bgr)
        vehicles = self.vehicle_detector.detect(frame_bgr)
        if not vehicles:
            return []
        frame_height, frame_width = frame_bgr.shape[:2]
        frame_size = (frame_width, frame_height)
        owned_armors: list[_OwnedArmor] = []

        for owner_index, vehicle in enumerate(vehicles):
            crop = crop_roi(
                frame_bgr,
                vehicle.bbox_xyxy,
                margin_ratio=self.armor_detector.margin_ratio,
            )
            if crop is None:
                continue
            local_armors = self.armor_detector.detect(crop.image)
            for local_armor in local_armors:
                mapped = map_roi_box_to_frame(
                    local_armor.bbox_xyxy,
                    crop,
                    frame_size,
                    clip=True,
                )
                if mapped is None:
                    continue
                try:
                    global_armor = ArmorDetection(
                        bbox_xyxy=mapped,
                        robot_id=local_armor.robot_id,
                        confidence=local_armor.confidence,
                    )
                except (TypeError, ValueError):
                    continue
                owned_armors.append(
                    _OwnedArmor(
                        owner_index=owner_index,
                        detection=global_armor,
                    )
                )

        selected = self._deduplicate_armors(owned_armors)
        grouped: list[list[ArmorDetection]] = [[] for _ in vehicles]
        for item in selected:
            grouped[item.owner_index].append(item.detection)
        return [
            VehicleDetection(
                bbox_xyxy=vehicle.bbox_xyxy,
                confidence=vehicle.confidence,
                armor_candidates=grouped[index],
            )
            for index, vehicle in enumerate(vehicles)
        ]

    def draw(
        self,
        image: np.ndarray,
        result: Sequence[VehicleDetection] | None = None,
    ) -> np.ndarray:
        """绘制车辆框、装甲板框、机器人身份与置信度。"""

        output = image.copy()
        if not result:
            return output
        thickness = max(1, round(min(output.shape[:2]) / 500.0))
        for index, vehicle in enumerate(result):
            x1, y1, x2, y2 = (int(round(value)) for value in vehicle.bbox_xyxy)
            cv2.rectangle(output, (x1, y1), (x2, y2), (70, 220, 70), thickness)
            cv2.putText(
                output,
                f"vehicle#{index} {vehicle.confidence:.2f}",
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (70, 220, 70),
                1,
                cv2.LINE_AA,
            )
            for armor in vehicle.armor_candidates:
                ax1, ay1, ax2, ay2 = (
                    int(round(value)) for value in armor.bbox_xyxy
                )
                cv2.rectangle(output, (ax1, ay1), (ax2, ay2), (40, 80, 240), thickness)
                label = armor.robot_id or "unknown"
                cv2.putText(
                    output,
                    f"{label} {armor.confidence:.2f}",
                    (ax1, max(16, ay1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (40, 80, 240),
                    1,
                    cv2.LINE_AA,
                )
        return output
