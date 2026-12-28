"""第二层装甲板检测器：在车辆 ROI 图像内识别装甲板与机器人身份。"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from core.config import ModelConfig
from core.types import ArmorDetection

from .yolov5 import YoloV5Detector


class ArmorDetector:
    """真实装甲板 YOLOv5 模型；返回坐标相对于传入 ROI 图像。"""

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
        roi_canvas_size: tuple[int, int] | None = None,
        roi_margin_ratio: float = 0.0,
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
            roi_canvas_size=tuple(roi_canvas_size)
            if roi_canvas_size is not None
            else None,
            roi_margin_ratio=float(roi_margin_ratio),
        )
        self.inference = YoloV5Detector(
            weights,
            input_size=tuple(input_size),
            class_names=class_names,
            target_classes=target_classes,
            confidence_threshold=confidence_threshold,
            nms_iou_threshold=nms_iou_threshold,
            device=device,
            roi_canvas_size=roi_canvas_size,
            model_format=model_format,
        )

    @classmethod
    def from_config(
        cls,
        config: ModelConfig,
        *,
        weights: str | Path | None = None,
        device: str | torch.device | None = "auto",
    ) -> ArmorDetector:
        return cls(
            weights or config.weights,
            input_size=config.input_size,
            class_names=config.class_names,
            target_classes=config.target_classes,
            confidence_threshold=config.confidence_threshold,
            nms_iou_threshold=config.nms_iou_threshold,
            model_format=config.format,
            roi_canvas_size=config.roi_canvas_size,
            roi_margin_ratio=config.roi_margin_ratio,
            device=device,
        )

    @property
    def device(self) -> torch.device:
        return self.inference.device

    @property
    def margin_ratio(self) -> float:
        return self.config.roi_margin_ratio

    def detect(self, roi_bgr: np.ndarray) -> list[ArmorDetection]:
        if not isinstance(roi_bgr, np.ndarray):
            raise TypeError("ROI 必须是 NumPy BGR 数组")
        if roi_bgr.ndim != 3 or roi_bgr.shape[2] != 3 or roi_bgr.shape[0] == 0 or roi_bgr.shape[1] == 0:
            return []
        raw = self.inference.predict(roi_bgr)
        return [
            ArmorDetection(
                bbox_xyxy=item.bbox_xyxy,
                robot_id=item.class_name,
                confidence=item.confidence,
            )
            for item in raw
        ]
