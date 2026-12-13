"""OpenCV USB/UVC 摄像头适配器。"""

from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np

from .base import Camera, CameraError


class WebcamCameraError(CameraError):
    """USB 摄像头无法打开或读取帧。"""


def _fourcc_value(value: str | int) -> int:
    if isinstance(value, str):
        if len(value) != 4:
            raise ValueError("fourcc 字符串必须正好包含 4 个字符")
        return cv2.VideoWriter_fourcc(*value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("fourcc 必须是 4 字符字符串或整数")
    return value


def _capture_number(capture: cv2.VideoCapture, property_id: int) -> float:
    try:
        value = float(capture.get(property_id))
    except (TypeError, ValueError, cv2.error):
        return 0.0
    return value if math.isfinite(value) else 0.0


class WebcamCamera(Camera):
    """通过 OpenCV VideoCapture 读取普通 USB 摄像头。"""

    def __init__(
        self,
        device_index: int = 0,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
        fourcc: str | int | None = None,
        backend: int | None = None,
        buffer_size: int | None = None,
        warmup_frames: int = 0,
    ) -> None:
        if isinstance(device_index, bool) or not isinstance(device_index, int):
            raise TypeError("device_index 必须是整数")
        if device_index < 0:
            raise ValueError("device_index 不能小于 0")
        for name, value in (("width", width), ("height", height)):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
            ):
                raise ValueError(f"{name} 必须是正整数")
        if fps is not None and (not math.isfinite(float(fps)) or float(fps) <= 0):
            raise ValueError("fps 必须是大于 0 的有限数")
        if buffer_size is not None and (
            isinstance(buffer_size, bool)
            or not isinstance(buffer_size, int)
            or buffer_size <= 0
        ):
            raise ValueError("buffer_size 必须是正整数")
        if (
            isinstance(warmup_frames, bool)
            or not isinstance(warmup_frames, int)
            or warmup_frames < 0
        ):
            raise ValueError("warmup_frames 必须是非负整数")
        if backend is not None and (
            isinstance(backend, bool) or not isinstance(backend, int)
        ):
            raise TypeError("backend 必须是 OpenCV 后端编号")

        self.device_index = device_index
        self.requested_width = width
        self.requested_height = height
        self.requested_fps = float(fps) if fps is not None else None
        self.requested_fourcc = fourcc
        self.backend = backend
        self.buffer_size = buffer_size
        self.warmup_frames = warmup_frames

        self._capture: cv2.VideoCapture | None = None
        self._fps = 0.0
        self._width = 0
        self._height = 0
        self._next_frame_id = 0
        self.last_frame_id: int | None = None
        self.last_timestamp_s: float | None = None

    @property
    def is_open(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_id(self) -> int | None:
        """最近一次成功采集的帧号。"""
        return self.last_frame_id

    @property
    def timestamp_s(self) -> float | None:
        """最近一次成功采集的单调时间戳（秒）。"""
        return self.last_timestamp_s

    @property
    def image_size(self) -> tuple[int, int] | None:
        if self._width <= 0 or self._height <= 0:
            return None
        return self._width, self._height

    def _set_optional_properties(self, capture: cv2.VideoCapture) -> None:
        properties = (
            (cv2.CAP_PROP_FRAME_WIDTH, self.requested_width),
            (cv2.CAP_PROP_FRAME_HEIGHT, self.requested_height),
            (cv2.CAP_PROP_FPS, self.requested_fps),
            (cv2.CAP_PROP_BUFFERSIZE, self.buffer_size),
        )
        for property_id, value in properties:
            if value is not None:
                capture.set(property_id, float(value))
        if self.requested_fourcc is not None:
            capture.set(cv2.CAP_PROP_FOURCC, float(_fourcc_value(self.requested_fourcc)))

    def open(self) -> None:
        if self.is_open:
            return
        self.close()
        try:
            capture = (
                cv2.VideoCapture(self.device_index)
                if self.backend is None
                else cv2.VideoCapture(self.device_index, self.backend)
            )
        except (cv2.error, OSError, ValueError) as error:
            raise WebcamCameraError(
                f"无法创建 USB 摄像头解码器：index={self.device_index}"
            ) from error
        if not capture.isOpened():
            capture.release()
            raise WebcamCameraError(
                f"无法打开 USB 摄像头 index={self.device_index}；"
                "请检查设备占用、权限和 /dev/video* 节点"
            )

        self._capture = capture
        try:
            self._next_frame_id = 0
            self.last_frame_id = None
            self.last_timestamp_s = None
            self._set_optional_properties(capture)
            for _ in range(self.warmup_frames):
                ok, _ = capture.read()
                if not ok:
                    raise WebcamCameraError("USB 摄像头预热取帧失败")
            self._width = max(
                0, int(round(_capture_number(capture, cv2.CAP_PROP_FRAME_WIDTH)))
            )
            self._height = max(
                0, int(round(_capture_number(capture, cv2.CAP_PROP_FRAME_HEIGHT)))
            )
            self._fps = _capture_number(capture, cv2.CAP_PROP_FPS)
        except Exception:
            self.close()
            raise

    def read(self, timeout_s: float = 1.0) -> np.ndarray:
        """读取一帧；OpenCV 后端没有通用超时参数，timeout_s 仅做校验。"""
        if not self.is_open or self._capture is None:
            raise WebcamCameraError("USB 摄像头尚未打开")
        if not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0:
            raise ValueError("timeout_s 必须是大于 0 的有限数")
        try:
            ok, frame = self._capture.read()
        except cv2.error as error:
            raise WebcamCameraError("USB 摄像头取帧失败") from error
        if not ok or frame is None:
            raise WebcamCameraError(
                "USB 摄像头没有返回图像；设备可能已断开或被其他程序占用"
            )
        if not isinstance(frame, np.ndarray) or frame.ndim not in (2, 3):
            raise WebcamCameraError("USB 摄像头返回了无效图像")
        if frame.dtype != np.uint8:
            frame = frame.astype(np.uint8, copy=False)
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        elif frame.shape[2] != 3:
            raise WebcamCameraError(f"不支持的摄像头通道数：{frame.shape[2]}")

        frame = np.ascontiguousarray(frame)
        self.last_frame_id = self._next_frame_id
        # OpenCV 的 CAP_PROP_POS_MSEC 对实时设备不可靠，使用采集完成时钟。
        self.last_timestamp_s = time.monotonic()
        self._next_frame_id += 1
        self._height, self._width = frame.shape[:2]
        return frame

    def get_metadata(self) -> dict[str, Any]:
        if not self.is_open or self._capture is None:
            raise WebcamCameraError("USB 摄像头尚未打开，无法读取设备信息")
        fourcc = int(
            round(_capture_number(self._capture, cv2.CAP_PROP_FOURCC))
        )
        actual_fourcc = (
            "".join(chr((fourcc >> (8 * index)) & 0xFF) for index in range(4))
            if fourcc
            else None
        )
        return {
            "camera_mode": "webcam",
            "device": {
                "friendly_name": f"USB camera index {self.device_index}",
                "serial": None,
                "device_index": self.device_index,
                "backend": self.backend,
            },
            "output_format": "BGR8",
            "image_size": list(self.image_size) if self.image_size else None,
            "fps": self._fps if self._fps > 0 else None,
            "fourcc": actual_fourcc,
            "requested": {
                "width": self.requested_width,
                "height": self.requested_height,
                "fps": self.requested_fps,
                "fourcc": self.requested_fourcc,
                "buffer_size": self.buffer_size,
            },
            "last_frame_id": self.last_frame_id,
            "last_timestamp_s": self.last_timestamp_s,
            "timestamp_source": "monotonic_capture",
            "simulated": False,
        }

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> WebcamCamera:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()


USBCamera = WebcamCamera
OpenCVCamera = WebcamCamera

__all__ = [
    "OpenCVCamera",
    "USBCamera",
    "WebcamCamera",
    "WebcamCameraError",
]
