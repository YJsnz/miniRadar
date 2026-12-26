"""车辆与装甲板双层检测。"""

from .armor import ArmorDetection, ArmorDetector, ArmorDetectorError
from .detector import (
    DetectionResult,
    Detector,
    DetectorError,
    VehicleOnlyDetector,
    draw_detections,
)
from .roi import (
    Box,
    LetterboxTransform,
    VehicleRoi,
    clip_bbox,
    letterbox,
    make_vehicle_roi,
    parse_image_size,
    restore_roi_boxes,
)
from .synthetic import SyntheticDetector, SyntheticDetectorError
from .vehicle import (
    RawDetection,
    VehicleDetection,
    VehicleDetector,
    VehicleDetectorError,
    YOLOv5Detector,
    box_iou,
    non_max_suppression,
)

__all__ = [
    "ArmorDetection",
    "ArmorDetector",
    "ArmorDetectorError",
    "Box",
    "DetectionResult",
    "Detector",
    "DetectorError",
    "LetterboxTransform",
    "RawDetection",
    "SyntheticDetector",
    "SyntheticDetectorError",
    "VehicleDetection",
    "VehicleDetector",
    "VehicleDetectorError",
    "VehicleOnlyDetector",
    "VehicleRoi",
    "YOLOv5Detector",
    "box_iou",
    "clip_bbox",
    "draw_detections",
    "letterbox",
    "make_vehicle_roi",
    "non_max_suppression",
    "parse_image_size",
    "restore_roi_boxes",
]
