"""车辆 ROI 裁剪、letterbox 和坐标还原工具。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import cv2
import numpy as np


Box = tuple[float, float, float, float]
Point = tuple[float, float]
ImageSize = tuple[int, int]


def parse_image_size(value: Sequence[int], name: str = "size") -> ImageSize:
    """把配置中的 ``[height, width]`` 转成 OpenCV 使用的 ``(width, height)``。"""
    if isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError(f"{name} 必须包含两个整数")
    height, width = value
    if (
        isinstance(height, bool)
        or isinstance(width, bool)
        or int(height) != height
        or int(width) != width
        or int(width) <= 0
        or int(height) <= 0
    ):
        raise ValueError(f"{name} 必须是两个正整数")
    return int(width), int(height)


def validate_image(image: np.ndarray, name: str = "image") -> None:
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
        raise ValueError(f"{name} 必须是二维或三维图像数组")
    if image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError(f"{name} 尺寸不能为空")


def validate_box(box: Iterable[float]) -> Box:
    values = tuple(float(value) for value in box)
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        raise ValueError("bbox_xyxy 必须包含四个有限数值")
    x1, y1, x2, y2 = values
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"无效 bbox_xyxy：{values}")
    return values


def clip_bbox(bbox: Sequence[float], width: int, height: int) -> Box:
    """裁剪车辆框到图像范围；裁剪后为空时抛出 ``ValueError``。"""
    if width <= 0 or height <= 0:
        raise ValueError("width 和 height 必须大于 0")
    x1, y1, x2, y2 = validate_box(bbox)
    if x2 <= 0.0 or y2 <= 0.0 or x1 >= float(width) or y1 >= float(height):
        raise ValueError(f"bbox_xyxy 裁剪后为空：{tuple(bbox)}")
    clipped = (
        min(max(x1, 0.0), float(width - 1)),
        min(max(y1, 0.0), float(height - 1)),
        min(max(x2, 0.0), float(width)),
        min(max(y2, 0.0), float(height)),
    )
    if clipped[2] - clipped[0] < 1.0 or clipped[3] - clipped[1] < 1.0:
        raise ValueError(f"bbox_xyxy 裁剪后为空：{tuple(bbox)}")
    return clipped


@dataclass(frozen=True)
class LetterboxTransform:
    """描述原图到 letterbox 图像的可逆坐标变换。"""

    source_size: ImageSize
    target_size: ImageSize
    resized_size: ImageSize
    scale_x: float
    scale_y: float
    pad_x: int
    pad_y: int

    def to_source_box(self, box: Sequence[float]) -> Box:
        x1, y1, x2, y2 = validate_box(box)
        source_width, source_height = self.source_size
        return (
            min(max((x1 - self.pad_x) / self.scale_x, 0.0), float(source_width - 1)),
            min(max((y1 - self.pad_y) / self.scale_y, 0.0), float(source_height - 1)),
            min(max((x2 - self.pad_x) / self.scale_x, 0.0), float(source_width)),
            min(max((y2 - self.pad_y) / self.scale_y, 0.0), float(source_height)),
        )

    def to_source_boxes(self, boxes: np.ndarray) -> np.ndarray:
        array = np.asarray(boxes, dtype=np.float32)
        if array.size == 0:
            return array.reshape(0, 4)
        if array.ndim != 2 or array.shape[1] != 4:
            raise ValueError("boxes 必须是 N×4 数组")
        output = array.copy()
        output[:, (0, 2)] = (output[:, (0, 2)] - self.pad_x) / self.scale_x
        output[:, (1, 3)] = (output[:, (1, 3)] - self.pad_y) / self.scale_y
        source_width, source_height = self.source_size
        output[:, (0, 2)] = output[:, (0, 2)].clip(0, source_width)
        output[:, (1, 3)] = output[:, (1, 3)].clip(0, source_height)
        return output


def letterbox(
    image: np.ndarray,
    target_size: ImageSize,
    *,
    color: int | tuple[int, int, int] = 114,
) -> tuple[np.ndarray, LetterboxTransform]:
    """保持宽高比缩放并居中补边，返回图像及坐标变换。"""
    validate_image(image)
    target_width, target_height = int(target_size[0]), int(target_size[1])
    if target_width <= 0 or target_height <= 0:
        raise ValueError("target_size 必须大于 0")
    source_height, source_width = image.shape[:2]
    scale = min(target_width / source_width, target_height / source_height)
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=interpolation,
    )
    pad_width = max(0, target_width - resized_width)
    pad_height = max(0, target_height - resized_height)
    pad_left = pad_width // 2
    pad_top = pad_height // 2
    pad_right = pad_width - pad_left
    pad_bottom = pad_height - pad_top
    canvas = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=color,
    )
    transform = LetterboxTransform(
        source_size=(source_width, source_height),
        target_size=(target_width, target_height),
        resized_size=(resized_width, resized_height),
        scale_x=resized_width / source_width,
        scale_y=resized_height / source_height,
        pad_x=pad_left,
        pad_y=pad_top,
    )
    return canvas, transform


@dataclass
class VehicleRoi:
    """一块车辆 ROI 画布及其到原始全图的逆变换。"""

    image: np.ndarray
    bbox_xyxy: Box
    transform: LetterboxTransform
    source_image_size: ImageSize

    def restore_box(self, box: Sequence[float]) -> Box:
        crop_box = self.transform.to_source_box(box)
        offset_x, offset_y = self.bbox_xyxy[:2]
        restored = (
            crop_box[0] + offset_x,
            crop_box[1] + offset_y,
            crop_box[2] + offset_x,
            crop_box[3] + offset_y,
        )
        return clip_bbox(restored, *self.source_image_size)


def make_vehicle_roi(
    image: np.ndarray,
    bbox_xyxy: Sequence[float],
    canvas_size: ImageSize,
    *,
    pad_value: int = 114,
) -> VehicleRoi:
    """裁剪车辆并将 ROI 保持宽高比缩放到第二层画布。"""
    validate_image(image)
    height, width = image.shape[:2]
    clipped = clip_bbox(bbox_xyxy, width, height)
    x1, y1, x2, y2 = (
        int(math.floor(clipped[0])),
        int(math.floor(clipped[1])),
        int(math.ceil(clipped[2])),
        int(math.ceil(clipped[3])),
    )
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError("车辆 ROI 为空")
    canvas, transform = letterbox(crop, canvas_size, color=pad_value)
    return VehicleRoi(
        image=canvas,
        bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
        transform=transform,
        source_image_size=(width, height),
    )


def restore_roi_boxes(roi: VehicleRoi, boxes: np.ndarray) -> np.ndarray:
    """把 ROI 画布坐标中的 N×4 框批量还原到全图像素坐标。"""
    array = np.asarray(boxes, dtype=np.float32)
    if array.size == 0:
        return array.reshape(0, 4)
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError("boxes 必须是 N×4 数组")
    source_boxes = roi.transform.to_source_boxes(array)
    source_boxes[:, (0, 2)] += roi.bbox_xyxy[0]
    source_boxes[:, (1, 3)] += roi.bbox_xyxy[1]
    full_width, full_height = roi.source_image_size
    source_boxes[:, (0, 2)] = source_boxes[:, (0, 2)].clip(0, full_width)
    source_boxes[:, (1, 3)] = source_boxes[:, (1, 3)].clip(0, full_height)
    return source_boxes


__all__ = [
    "Box",
    "ImageSize",
    "LetterboxTransform",
    "Point",
    "VehicleRoi",
    "clip_bbox",
    "letterbox",
    "make_vehicle_roi",
    "parse_image_size",
    "restore_roi_boxes",
    "validate_box",
    "validate_image",
]
