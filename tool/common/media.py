"""仅供工具离线演练使用的输入辅助；真实相机统一走 MindVision SDK。"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import cv2
import numpy as np

from camera import MindVisionCamera


def synthetic_frame(frame_id: int, width: int = 1280, height: int = 720) -> np.ndarray:
    image = np.full((height, width, 3), (26, 34, 43), dtype=np.uint8)
    for x in range(0, width, 80):
        cv2.line(image, (x, 0), (x, height - 1), (45, 55, 66), 1)
    for y in range(0, height, 80):
        cv2.line(image, (0, y), (width - 1, y), (45, 55, 66), 1)
    center_x = int((frame_id * 7) % max(width, 1))
    center_y = height // 2 + int(70 * np.sin(frame_id / 15.0))
    cv2.rectangle(image, (center_x - 30, center_y - 20), (center_x + 30, center_y + 20), (60, 190, 245), 2)
    cv2.putText(image, f"SYNTHETIC FRAME {frame_id}", (24, 42), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (225, 235, 242), 2, cv2.LINE_AA)
    return image


class SyntheticToolCamera:
    """显式离线源；不会在 MindVision 打不开时被自动选择。"""

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self.frame_id = 0
        self.is_open = False

    def open(self) -> None:
        self.is_open = True

    def read(self, timeout_s: float = 1.0) -> np.ndarray:
        if not self.is_open:
            raise RuntimeError("模拟输入尚未打开")
        frame = synthetic_frame(self.frame_id, self.width, self.height)
        self.frame_id += 1
        return frame

    def close(self) -> None:
        self.is_open = False

    def get_metadata(self) -> dict:
        return {
            "camera_mode": "synthetic",
            "device": {"friendly_name": "MiniRadar explicit tool pattern", "serial": None},
            "output_format": "BGR8",
            "image_size": [self.width, self.height],
            "simulated": True,
        }


@contextmanager
def camera_source(
    source: str = "mindvision",
    exposure_us: int = 11000,
    serial: str | None = None,
    timeout_ms: int = 1000,
    analog_gain: int | float | None = None,
) -> Iterator[MindVisionCamera | SyntheticToolCamera]:
    if source == "mindvision":
        camera = MindVisionCamera(
            exposure_us,
            serial,
            timeout_ms=timeout_ms,
            analog_gain=analog_gain,
        )
    elif source == "synthetic":
        camera = SyntheticToolCamera()
    else:
        raise ValueError(f"不支持的相机源：{source}")
    camera.open()
    try:
        yield camera
    finally:
        camera.close()
