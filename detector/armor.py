"""第二层车辆 ROI 装甲板与身份检测适配器。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .roi import Box, validate_image
from .vehicle import RawDetection, VehicleDetectorError, YOLOv5Detector


class ArmorDetectorError(VehicleDetectorError):
    """装甲板模型加载或 ROI 推理失败。"""


@dataclass
class ArmorDetection:
    """装甲板检测；bbox 使用调用方所传图像的全图像素坐标。"""

    bbox_xyxy: Box
    confidence: float
    robot_id: str | None = None
    class_id: int | None = None
    class_name: str | None = None
    simulated: bool = False

    @property
    def center_xy(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return (x1 + x2) * 0.5, (y1 + y2) * 0.5


class ArmorDetector:
    """在单个车辆 ROI 画布内执行第二层检测。"""

    def __init__(
        self,
        weights: str | Path,
        input_size: Sequence[int],
        class_names: Sequence[str],
        *,
        confidence_threshold: float = 0.4,
        iou_threshold: float = 0.45,
        max_detections: int = 20,
        device: str = "auto",
    ) -> None:
        self.class_names = [str(name) for name in class_names]
        if not self.class_names:
            raise ArmorDetectorError("装甲板 class_names 不能为空")
        if len(set(self.class_names)) != len(self.class_names):
            raise ArmorDetectorError("装甲板 class_names 不能包含重复名称")
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.max_detections = int(max_detections)
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ArmorDetectorError("装甲板 confidence_threshold 必须在 [0, 1] 范围内")
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ArmorDetectorError("装甲板 iou_threshold 必须在 [0, 1] 范围内")
        if self.max_detections <= 0:
            raise ArmorDetectorError("装甲板 max_detections 必须大于 0")
        self.predictor = YOLOv5Detector(
            weights,
            input_size,
            self.class_names,
            device=device,
        )

    @property
    def device_name(self) -> str:
        return self.predictor.device_name

    @staticmethod
    def _robot_id(item: RawDetection) -> str | None:
        name = item.class_name
        if not name or name.lower().startswith("class_"):
            return None
        return name

    def detect(self, roi_image: np.ndarray) -> list[ArmorDetection]:
        """返回 ROI 画布坐标中的装甲板，坐标还原由 ``VehicleRoi`` 完成。"""
        validate_image(roi_image, "roi_image")
        raw = self.predictor.predict(
            roi_image,
            confidence_threshold=self.confidence_threshold,
            iou_threshold=self.iou_threshold,
            target_class_ids=range(len(self.class_names)),
            max_detections=self.max_detections,
        )
        return [
            ArmorDetection(
                bbox_xyxy=item.bbox_xyxy,
                confidence=item.confidence,
                robot_id=self._robot_id(item),
                class_id=item.class_id,
                class_name=item.class_name,
            )
            for item in raw
        ]


__all__ = ["ArmorDetection", "ArmorDetector", "ArmorDetectorError"]
