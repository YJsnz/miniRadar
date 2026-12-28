"""YOLOv5 letterbox、ROI 裁剪和局部/全图坐标恢复。

坐标统一使用 ``bbox_xyxy`` 且右下边界为排他语义。所有逆变换都会严格按
letterbox 记录的缩放比例与左上 padding 恢复，并在恢复后裁剪到有效图像范围。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray


DEFAULT_PAD_COLOR = (114, 114, 114)


def _hw(value: int | tuple[int, int], label: str) -> tuple[int, int]:
    if isinstance(value, int) and not isinstance(value, bool):
        if value <= 0:
            raise ValueError(f"{label} 必须大于 0")
        return (value, value)
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{label} 必须是正整数或 [height, width]")
    height, width = value
    if any(
        isinstance(item, bool) or not isinstance(item, int) or item <= 0
        for item in (height, width)
    ):
        raise ValueError(f"{label} 必须是正整数或 [height, width]")
    return (int(height), int(width))


def _image_hw(image: np.ndarray, label: str = "image") -> tuple[int, int]:
    if not isinstance(image, np.ndarray):
        raise TypeError(f"{label} 必须是 NumPy 数组")
    if (
        image.ndim not in (2, 3)
        or image.shape[0] <= 0
        or image.shape[1] <= 0
        or (image.ndim == 3 and image.shape[2] not in (1, 3, 4))
    ):
        raise ValueError(f"{label} 必须是 H×W 或 H×W×C 图像")
    return int(image.shape[0]), int(image.shape[1])


@dataclass(frozen=True, slots=True)
class LetterboxTransform:
    """源图像像素到模型输入像素的 letterbox 变换。"""

    source_hw: tuple[int, int]
    target_hw: tuple[int, int]
    ratio: float
    padding: tuple[float, float]

    @property
    def source_size(self) -> tuple[int, int]:
        """返回源图像 ``(width, height)``。"""

        return (self.source_hw[1], self.source_hw[0])

    @property
    def target_size(self) -> tuple[int, int]:
        return (self.target_hw[1], self.target_hw[0])

    def boxes_to_target(self, boxes_xyxy: Any) -> NDArray[np.float64]:
        boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4).copy()
        pad_x, pad_y = self.padding
        boxes[:, [0, 2]] = boxes[:, [0, 2]] * self.ratio + pad_x
        boxes[:, [1, 3]] = boxes[:, [1, 3]] * self.ratio + pad_y
        return boxes

    def boxes_to_source(self, boxes_xyxy: Any) -> NDArray[np.float64]:
        boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4).copy()
        pad_x, pad_y = self.padding
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / self.ratio
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / self.ratio
        return boxes


def letterbox_transform(
    image: np.ndarray,
    new_shape: int | tuple[int, int] = 640,
    *,
    color: tuple[int, int, int] = DEFAULT_PAD_COLOR,
    scale_up: bool = True,
    stride: int = 32,
) -> tuple[NDArray[np.uint8], LetterboxTransform]:
    """缩放并居中填充图像，返回图像和可逆变换信息。"""

    source_hw = _image_hw(image)
    target_hw = _hw(new_shape, "new_shape")
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError("stride 必须是正整数")
    source_height, source_width = source_hw
    target_height, target_width = target_hw
    ratio = min(target_height / source_height, target_width / source_width)
    if not scale_up:
        ratio = min(ratio, 1.0)
    resized_width = max(1, int(round(source_width * ratio)))
    resized_height = max(1, int(round(source_height * ratio)))
    resized = cv2.resize(
        image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
    )

    pad_width = target_width - resized_width
    pad_height = target_height - resized_height
    left = int(round(pad_width / 2.0 - 0.1))
    right = int(round(pad_width / 2.0 + 0.1))
    top = int(round(pad_height / 2.0 - 0.1))
    bottom = int(round(pad_height / 2.0 + 0.1))
    padded = cv2.copyMakeBorder(
        resized,
        max(top, 0),
        max(bottom, 0),
        max(left, 0),
        max(right, 0),
        cv2.BORDER_CONSTANT,
        value=color,
    )

    extra_h = (-padded.shape[0]) % stride
    extra_w = (-padded.shape[1]) % stride
    if extra_h or extra_w:
        padded = cv2.copyMakeBorder(
            padded,
            0,
            extra_h,
            0,
            extra_w,
            cv2.BORDER_CONSTANT,
            value=color,
        )
    transform = LetterboxTransform(
        source_hw=source_hw,
        target_hw=(padded.shape[0], padded.shape[1]),
        ratio=float(ratio),
        padding=(float(left), float(top)),
    )
    return padded, transform


def letterbox(
    image: np.ndarray,
    new_shape: int | tuple[int, int] = 640,
    color: tuple[int, int, int] = DEFAULT_PAD_COLOR,
    scale_up: bool = True,
    stride: int = 32,
) -> tuple[NDArray[np.uint8], float, tuple[float, float]]:
    """兼容 YOLOv5 风格的 ``(padded, ratio, (pad_x, pad_y))`` 返回值。"""

    padded, transform = letterbox_transform(
        image,
        new_shape,
        color=color,
        scale_up=scale_up,
        stride=stride,
    )
    return padded, transform.ratio, transform.padding


def restore_boxes(
    boxes_xyxy: Any,
    ratio: float,
    padding: tuple[float, float],
    original_size: tuple[int, int],
    *,
    clip: bool = True,
) -> NDArray[np.float64]:
    """将 letterbox 输入坐标恢复到原始图像坐标，可选边界裁剪。"""

    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4).copy()
    if (
        isinstance(ratio, bool)
        or not isinstance(ratio, (int, float))
        or not math.isfinite(float(ratio))
        or ratio <= 0
    ):
        raise ValueError("ratio 必须是有限正数")
    if not isinstance(padding, (list, tuple)) or len(padding) != 2:
        raise ValueError("padding 必须是 (pad_x, pad_y)")
    pad_x, pad_y = float(padding[0]), float(padding[1])
    if not math.isfinite(pad_x) or not math.isfinite(pad_y):
        raise ValueError("padding 不能包含非有限数值")
    if not isinstance(original_size, (list, tuple)) or len(original_size) != 2:
        raise ValueError("original_size 必须是 (width, height)")
    width, height = original_size
    if width <= 0 or height <= 0:
        raise ValueError("original_size 的宽高必须大于 0")
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / float(ratio)
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / float(ratio)
    if clip:
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(width))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(height))
    return boxes


@dataclass(frozen=True, slots=True)
class RoiCrop:
    """从整帧裁剪出的 ROI 及其整数像素偏移。"""

    image: NDArray[np.uint8]
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def offset(self) -> tuple[int, int]:
        return (self.x1, self.y1)


def _finite_bbox(bbox_xyxy: Any) -> tuple[float, float, float, float]:
    if isinstance(bbox_xyxy, np.ndarray):
        bbox_xyxy = bbox_xyxy.tolist()
    if not isinstance(bbox_xyxy, (list, tuple)) or len(bbox_xyxy) != 4:
        raise ValueError("bbox_xyxy 必须是 (x1, y1, x2, y2)")
    values: list[float] = []
    for index, item in enumerate(bbox_xyxy):
        if isinstance(item, bool):
            raise ValueError(f"bbox_xyxy[{index}] 必须是有限数值")
        try:
            number = float(item)
        except (TypeError, ValueError) as error:
            raise ValueError(f"bbox_xyxy[{index}] 必须是有限数值") from error
        if not math.isfinite(number):
            raise ValueError(f"bbox_xyxy[{index}] 必须是有限数值")
        values.append(number)
    return values[0], values[1], values[2], values[3]


def crop_roi(
    frame: np.ndarray,
    bbox_xyxy: Any,
    *,
    margin_px: int = 0,
    margin_ratio: float = 0.0,
) -> RoiCrop | None:
    """按边框裁剪 ROI；边界被裁剪后为空时返回 ``None``。"""

    height, width = _image_hw(frame, "frame")
    if isinstance(margin_px, bool) or not isinstance(margin_px, int) or margin_px < 0:
        raise ValueError("margin_px 必须是非负整数")
    if (
        isinstance(margin_ratio, bool)
        or not isinstance(margin_ratio, (int, float))
        or not math.isfinite(float(margin_ratio))
        or not 0.0 <= float(margin_ratio) <= 0.5
    ):
        raise ValueError("margin_ratio 必须在 [0, 0.5] 内")
    x1, y1, x2, y2 = _finite_bbox(bbox_xyxy)
    if x2 <= x1 or y2 <= y1:
        return None
    margin_x = margin_px + (x2 - x1) * float(margin_ratio)
    margin_y = margin_px + (y2 - y1) * float(margin_ratio)
    left = max(0, int(math.floor(x1 - margin_x)))
    top = max(0, int(math.floor(y1 - margin_y)))
    right = min(width, int(math.ceil(x2 + margin_x)))
    bottom = min(height, int(math.ceil(y2 + margin_y)))
    if right <= left or bottom <= top:
        return None
    return RoiCrop(
        image=frame[top:bottom, left:right],
        x1=left,
        y1=top,
        x2=right,
        y2=bottom,
    )


def map_roi_box_to_frame(
    bbox_xyxy: Any,
    crop: RoiCrop,
    frame_size: tuple[int, int],
    *,
    clip: bool = True,
) -> tuple[float, float, float, float] | None:
    """把 ROI 局部框恢复为全图坐标并裁剪到帧边界。"""

    if not isinstance(crop, RoiCrop):
        raise TypeError("crop 必须是 RoiCrop")
    x1, y1, x2, y2 = _finite_bbox(bbox_xyxy)
    if x2 <= x1 or y2 <= y1:
        return None
    left = x1 + crop.x1
    top = y1 + crop.y1
    right = x2 + crop.x1
    bottom = y2 + crop.y1
    frame_width, frame_height = frame_size
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame_size 的宽高必须大于 0")
    if clip:
        left = max(float(crop.x1), 0.0, left)
        top = max(float(crop.y1), 0.0, top)
        right = min(float(crop.x2), float(frame_width), right)
        bottom = min(float(crop.y2), float(frame_height), bottom)
    if right <= left or bottom <= top:
        return None
    return (left, top, right, bottom)


def map_roi_boxes_to_frame(
    boxes_xyxy: Any,
    crop: RoiCrop,
    frame_size: tuple[int, int],
    *,
    clip: bool = True,
) -> tuple[NDArray[np.float64], list[int]]:
    """批量恢复 ROI 框，并返回保留下来的原始下标。"""

    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    mapped: list[tuple[float, float, float, float]] = []
    indices: list[int] = []
    for index, box in enumerate(boxes):
        result = map_roi_box_to_frame(
            box, crop, frame_size, clip=clip
        )
        if result is not None:
            mapped.append(result)
            indices.append(index)
    if not mapped:
        return np.empty((0, 4), dtype=np.float64), []
    return np.asarray(mapped, dtype=np.float64), indices
