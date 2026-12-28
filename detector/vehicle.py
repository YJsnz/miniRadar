"""第一层车辆检测器：封装真实 YOLOv5 `.pt` 模型。"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from core.config import ModelConfig
from core.types import VehicleDetection

from .yolov5 import YoloV5Detector


class VehicleDetector:
    """只保留配置指定车辆类别的第一层检测器。"""

    def __init__(
        self,
        weights: str | Path,
        *,
        input_size: tuple[int, int],
        class_names: Sequence[str],
        target_classes: Sequence[str],
        confidence_threshold: float,
        nms_iou_threshold: float,
        model_format: str = "yolov5_pt",
        device: str | torch.device | None = "auto",
    ) -> None:
        self.config = ModelConfig(
            weights=Path(weights).expanduser().resolve(),
            format=model_format,
            input_size=tuple(input_size),
            class_names=tuple(class_names),
            target_classes=tuple(target_classes),
            confidence_threshold=float(confidence_threshold),
            nms_iou_threshold=float(nms_iou_threshold),
        )
        self.inference = YoloV5Detector(
            weights,
            input_size=tuple(input_size),
            class_names=class_names,
            target_classes=target_classes,
            confidence_threshold=confidence_threshold,
            nms_iou_threshold=nms_iou_threshold,
            device=device,
            model_format=model_format,
        )

    @classmethod
    def from_config(
        cls,
        config: ModelConfig,
        *,
        weights: str | Path | None = None,
        device: str | torch.device | None = "auto",
    ) -> VehicleDetector:
        return cls(
            weights or config.weights,
            input_size=config.input_size,
            class_names=config.class_names,
            target_classes=config.target_classes,
            confidence_threshold=config.confidence_threshold,
            nms_iou_threshold=config.nms_iou_threshold,
            model_format=config.format,
            device=device,
        )

    @property
    def device(self) -> torch.device:
        return self.inference.device

    def detect(self, frame_bgr: np.ndarray) -> list[VehicleDetection]:
        raw = self.inference.predict(frame_bgr)
        return [
            VehicleDetection(
                bbox_xyxy=item.bbox_xyxy,
                confidence=item.confidence,
                armor_candidates=[],
            )
            for item in raw
        ]
