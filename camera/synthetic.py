"""确定性的模拟相机输入。"""

from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np

from .base import Camera, CameraError


class SyntheticCameraError(CameraError):
    """模拟相机参数或取流失败。"""


def synthetic_frame(frame_id: int, width: int = 1280, height: int = 720) -> np.ndarray:
    """生成一帧不依赖外部资源的确定性 BGR 图像。

    画面包含场地网格、两个不同大小的运动目标和帧号文字，可用于检查取流、
    检测框绘制与录像流程。函数不访问随机数或系统时间，同一参数始终得到
    同一内容。
    """
    if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 0:
        raise ValueError("frame_id 必须是非负整数")
    if width <= 0 or height <= 0:
        raise ValueError("width 和 height 必须大于 0")

    image = np.full((height, width, 3), (24, 31, 39), dtype=np.uint8)
    grid_spacing = max(32, min(width, height) // 9)
    for x in range(0, width, grid_spacing):
        cv2.line(image, (x, 0), (x, height - 1), (42, 52, 63), 1)
    for y in range(0, height, grid_spacing):
        cv2.line(image, (0, y), (width - 1, y), (42, 52, 63), 1)

    margin = max(24, min(width, height) // 20)
    center_x = margin + int(
        (width - 2 * margin - 1) * (0.5 + 0.42 * math.sin(frame_id / 28.0))
    )
    center_y = int(height * (0.5 + 0.16 * math.sin(frame_id / 19.0)))
    vehicle_w = max(18, min(width, height) // 11)
    vehicle_h = max(12, vehicle_w * 2 // 3)
    cv2.rectangle(
        image,
        (center_x - vehicle_w // 2, center_y - vehicle_h // 2),
        (center_x + vehicle_w // 2, center_y + vehicle_h // 2),
        (48, 175, 238),
        2,
        cv2.LINE_AA,
    )
    cv2.circle(image, (center_x, center_y), 3, (48, 175, 238), -1, cv2.LINE_AA)

    second_progress = ((frame_id * 5) % max(width, 1)) / max(width, 1)
    second_x = int(width * (0.22 + 0.58 * second_progress))
    second_y = int(height * (0.74 + 0.06 * math.cos(frame_id / 23.0)))
    second_size = max(10, vehicle_w // 2)
    cv2.rectangle(
        image,
        (second_x - second_size, second_y - second_size // 2),
        (second_x + second_size, second_y + second_size // 2),
        (235, 120, 70),
        2,
        cv2.LINE_AA,
    )

    label_y = min(height - 14, max(26, height // 18))
    cv2.putText(
        image,
        f"MINIRADAR SYNTHETIC | FRAME {frame_id}",
        (margin, label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.42, min(width, height) / 1000.0),
        (225, 235, 242),
        1,
        cv2.LINE_AA,
    )
    return image


class SyntheticCamera(Camera):
    """无需硬件和外部文件的模拟相机。

    默认尽快返回帧；``realtime=True`` 时按 ``fps`` 节流。帧号从
    ``start_frame`` 开始，仿真时间固定为 ``frame_id / fps``，与主机处理
    速度无关。
    """

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fps: float = 30.0,
        *,
        start_frame: int = 0,
        realtime: bool = False,
        max_frames: int | None = None,
        loop: bool = False,
    ) -> None:
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError("width 必须是正整数")
        if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
            raise ValueError("height 必须是正整数")
        if not math.isfinite(float(fps)) or float(fps) <= 0:
            raise ValueError("fps 必须是大于 0 的有限数")
        if (
            isinstance(start_frame, bool)
            or not isinstance(start_frame, int)
            or start_frame < 0
        ):
            raise ValueError("start_frame 必须是非负整数")
        if max_frames is not None and (
            isinstance(max_frames, bool)
            or not isinstance(max_frames, int)
            or max_frames <= 0
        ):
            raise ValueError("max_frames 必须是正整数或 None")

        self.width = width
        self.height = height
        self.fps = float(fps)
        self.start_frame = start_frame
        self.realtime = bool(realtime)
        self.max_frames = max_frames
        self.loop = bool(loop)

        self._open = False
        self._next_frame_id = start_frame
        self._generated = 0
        self._next_deadline: float | None = None
        self.last_frame_id: int | None = None
        self.last_timestamp_s: float | None = None

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def image_size(self) -> tuple[int, int]:
        return self.width, self.height

    @property
    def frame_id(self) -> int | None:
        """最近一次成功生成的帧号。"""
        return self.last_frame_id

    @property
    def timestamp_s(self) -> float | None:
        """最近一次成功生成帧的仿真时间戳（秒）。"""
        return self.last_timestamp_s

    def open(self) -> None:
        if self._open:
            return
        self._open = True
        self._next_frame_id = self.start_frame
        self._generated = 0
        self._next_deadline = time.monotonic() if self.realtime else None
        self.last_frame_id = None
        self.last_timestamp_s = None

    def read(self, timeout_s: float = 1.0) -> np.ndarray:
        if not self._open:
            raise SyntheticCameraError("模拟输入尚未打开")
        if not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0:
            raise ValueError("timeout_s 必须是大于 0 的有限数")
        if self.max_frames is not None and self._generated >= self.max_frames:
            if not self.loop:
                raise SyntheticCameraError("模拟视频流已结束")
            self._generated = 0

        if self.realtime:
            assert self._next_deadline is not None
            delay_s = self._next_deadline - time.monotonic()
            if delay_s > 0:
                time.sleep(delay_s)

        frame_id = self._next_frame_id
        frame = synthetic_frame(frame_id, self.width, self.height)
        timestamp = frame_id / self.fps

        self.last_frame_id = frame_id
        self.last_timestamp_s = timestamp
        self._next_frame_id += 1
        self._generated += 1
        if self.realtime:
            assert self._next_deadline is not None
            self._next_deadline += 1.0 / self.fps
        return frame

    def get_metadata(self) -> dict[str, Any]:
        if not self._open:
            raise SyntheticCameraError("模拟输入尚未打开")
        return {
            "camera_mode": "synthetic",
            "device": {
                "friendly_name": "MiniRadar deterministic synthetic camera",
                "serial": None,
            },
            "output_format": "BGR8",
            "image_size": [self.width, self.height],
            "fps": self.fps,
            "realtime": self.realtime,
            "max_frames": self.max_frames,
            "loop": self.loop,
            "last_frame_id": self.last_frame_id,
            "last_timestamp_s": self.last_timestamp_s,
            "timestamp_source": "synthetic_frame_number",
            "simulated": True,
        }

    def close(self) -> None:
        self._open = False
        self._next_deadline = None

    def __enter__(self) -> SyntheticCamera:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()


SyntheticSource = SyntheticCamera
SyntheticVideoSource = SyntheticCamera

__all__ = [
    "SyntheticCamera",
    "SyntheticCameraError",
    "SyntheticSource",
    "SyntheticVideoSource",
    "synthetic_frame",
]
