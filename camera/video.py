"""视频文件相机适配器。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .base import Camera, CameraError


class VideoCameraError(CameraError):
    """视频文件无法打开、解码或定位。"""


def _capture_number(capture: cv2.VideoCapture, property_id: int) -> float:
    """读取 OpenCV 属性，并把后端返回的 NaN/Inf 统一为零。"""
    try:
        value = float(capture.get(property_id))
    except (TypeError, ValueError, cv2.error):
        return 0.0
    return value if math.isfinite(value) else 0.0


class VideoCamera(Camera):
    """顺序读取视频文件，并按视频源时间记录 PTS。

    ``read`` 仍遵循统一的 ``Camera`` 接口并返回 BGR 图像。调用方可从
    ``last_frame_id``、``last_timestamp_s`` 获取刚才这一帧的元数据。时间
    优先使用 ``CAP_PROP_POS_MSEC``，因此不依赖处理程序的运行速度。
    """

    def __init__(
        self,
        video_path: str | Path,
        loop: bool = False,
        start_frame: int = 0,
        backend: int | None = None,
    ) -> None:
        if not isinstance(video_path, (str, Path)):
            raise TypeError("video_path 必须是字符串或 pathlib.Path")
        if isinstance(start_frame, bool) or int(start_frame) != start_frame:
            raise TypeError("start_frame 必须是整数")
        if int(start_frame) < 0:
            raise ValueError("start_frame 不能小于 0")
        if backend is not None and isinstance(backend, bool):
            raise TypeError("backend 必须是 OpenCV 后端编号")

        self.video_path = Path(video_path).expanduser()
        self.loop = bool(loop)
        self.start_frame = int(start_frame)
        self.backend = backend

        self._capture: cv2.VideoCapture | None = None
        self._next_frame_id = self.start_frame
        self._loop_count = 0
        self._loop_offset_s = 0.0
        self._last_timestamp_s: float | None = None
        self._fps = 0.0
        self._frame_count = 0
        self._width = 0
        self._height = 0
        self._duration_s = 0.0
        self.last_frame_id: int | None = None
        self.last_timestamp_s: float | None = None

    @property
    def is_open(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def frame_id(self) -> int | None:
        """最近一次成功读取的帧号。"""
        return self.last_frame_id

    @property
    def timestamp_s(self) -> float | None:
        """最近一次成功读取帧的源时间戳（秒）。"""
        return self.last_timestamp_s

    @property
    def image_size(self) -> tuple[int, int] | None:
        if self._width <= 0 or self._height <= 0:
            return None
        return self._width, self._height

    def open(self) -> None:
        """打开视频并定位到 ``start_frame``；重复调用不会重新打开。"""
        if self.is_open:
            return
        self.close()
        if not self.video_path.is_file():
            raise VideoCameraError(f"视频文件不存在：{self.video_path}")

        try:
            capture = (
                cv2.VideoCapture(str(self.video_path))
                if self.backend is None
                else cv2.VideoCapture(str(self.video_path), int(self.backend))
            )
        except (cv2.error, OSError, ValueError) as error:
            raise VideoCameraError(f"无法创建视频解码器：{self.video_path}") from error
        if not capture.isOpened():
            capture.release()
            raise VideoCameraError(f"无法打开视频：{self.video_path}")

        self._capture = capture
        try:
            self._next_frame_id = self.start_frame
            self._loop_count = 0
            self._loop_offset_s = 0.0
            self._last_timestamp_s = None
            self.last_frame_id = None
            self.last_timestamp_s = None
            self._fps = _capture_number(capture, cv2.CAP_PROP_FPS)
            self._frame_count = max(
                0, int(round(_capture_number(capture, cv2.CAP_PROP_FRAME_COUNT)))
            )
            self._width = max(
                0, int(round(_capture_number(capture, cv2.CAP_PROP_FRAME_WIDTH)))
            )
            self._height = max(
                0, int(round(_capture_number(capture, cv2.CAP_PROP_FRAME_HEIGHT)))
            )
            nominal_fps = self._fps if self._fps > 0 else 30.0
            self._duration_s = (
                self._frame_count / nominal_fps if self._frame_count > 0 else 0.0
            )
            if self.start_frame > 0:
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame):
                    raise VideoCameraError(
                        f"无法定位到视频第 {self.start_frame} 帧：{self.video_path}"
                    )
                actual = int(round(_capture_number(capture, cv2.CAP_PROP_POS_FRAMES)))
                if self._frame_count > 0 and actual != self.start_frame:
                    raise VideoCameraError(
                        f"视频定位失败，期望第 {self.start_frame} 帧，实际为第 {actual} 帧"
                    )
        except Exception:
            self.close()
            raise

    def seek(self, frame_index: int) -> None:
        """跳转到文件内的绝对帧号，并重置后续输出的帧号。"""
        if not self.is_open or self._capture is None:
            raise VideoCameraError("视频尚未打开")
        if isinstance(frame_index, bool) or int(frame_index) != frame_index:
            raise TypeError("frame_index 必须是整数")
        if int(frame_index) < 0:
            raise ValueError("frame_index 不能小于 0")
        if self._frame_count > 0 and int(frame_index) >= self._frame_count:
            raise ValueError("frame_index 超出视频范围")
        if not self._capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index)):
            raise VideoCameraError(f"无法定位到视频第 {frame_index} 帧")
        self._next_frame_id = int(frame_index)
        self._loop_count = 0
        self._loop_offset_s = 0.0
        self._last_timestamp_s = None
        self.last_frame_id = None
        self.last_timestamp_s = None

    def _rewind(self) -> bool:
        if self._capture is None:
            return False
        if self._duration_s > 0:
            self._loop_offset_s += self._duration_s
        self._loop_count += 1
        return bool(self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0))

    def _frame_timestamp(self, capture: cv2.VideoCapture) -> float:
        position_s = _capture_number(capture, cv2.CAP_PROP_POS_MSEC) / 1000.0
        nominal_fps = self._fps if self._fps > 0 else 30.0
        # 部分后端不提供 PTS，此时按声明帧率生成源时间。
        if position_s <= 0 and self._next_frame_id > 0:
            position_s = self._next_frame_id / nominal_fps
        timestamp = max(0.0, self._loop_offset_s + position_s)
        if self._last_timestamp_s is not None:
            timestamp = max(timestamp, self._last_timestamp_s + 1e-9)
        return timestamp

    def read(self, timeout_s: float = 1.0) -> np.ndarray:
        """读取下一帧；文件读取本身不受 ``timeout_s`` 阻塞。"""
        if not self.is_open or self._capture is None:
            raise VideoCameraError("视频尚未打开")
        if not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0:
            raise ValueError("timeout_s 必须是大于 0 的有限数")

        timestamp = self._frame_timestamp(self._capture)
        try:
            ok, frame = self._capture.read()
        except cv2.error as error:
            raise VideoCameraError(f"视频解码失败：{self.video_path}") from error

        if not ok or frame is None:
            if not self.loop or not self._rewind():
                raise VideoCameraError(f"视频已结束：{self.video_path}")
            # 循环后的第一帧时间从上一轮末尾继续递增。
            if self._duration_s <= 0 and self._last_timestamp_s is not None:
                fps = self._fps if self._fps > 0 else 30.0
                self._loop_offset_s = self._last_timestamp_s + 1.0 / fps
            try:
                ok, frame = self._capture.read()
            except cv2.error as error:
                raise VideoCameraError(f"循环读取视频失败：{self.video_path}") from error
            if not ok or frame is None:
                raise VideoCameraError(f"视频无法从开头重新读取：{self.video_path}")
            timestamp = max(0.0, self._loop_offset_s)
            if self._last_timestamp_s is not None:
                nominal_fps = self._fps if self._fps > 0 else 30.0
                timestamp = max(
                    timestamp,
                    self._last_timestamp_s + 1.0 / nominal_fps,
                )

        if not isinstance(frame, np.ndarray) or frame.ndim not in (2, 3):
            raise VideoCameraError("视频解码器返回了无效图像")
        if frame.dtype != np.uint8:
            frame = frame.astype(np.uint8, copy=False)
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        elif frame.shape[2] != 3:
            raise VideoCameraError(f"不支持的视频通道数：{frame.shape[2]}")

        self.last_frame_id = self._next_frame_id
        self.last_timestamp_s = timestamp
        self._last_timestamp_s = timestamp
        self._next_frame_id += 1
        self._height, self._width = frame.shape[:2]
        return np.ascontiguousarray(frame)

    def get_metadata(self) -> dict[str, Any]:
        if not self.is_open or self._capture is None:
            raise VideoCameraError("视频尚未打开，无法读取媒体信息")
        return {
            "camera_mode": "video",
            "device": {
                "friendly_name": self.video_path.name,
                "serial": None,
                "path": str(self.video_path),
            },
            "output_format": "BGR8",
            "image_size": list(self.image_size) if self.image_size else None,
            "fps": self._fps if self._fps > 0 else None,
            "frame_count": self._frame_count,
            "duration_s": self._duration_s if self._duration_s > 0 else None,
            "loop": self.loop,
            "loop_count": self._loop_count,
            "start_frame": self.start_frame,
            "last_frame_id": self.last_frame_id,
            "last_timestamp_s": self.last_timestamp_s,
            "timestamp_source": "video_pts",
            "simulated": False,
        }

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> VideoCamera:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()


VideoFileCamera = VideoCamera

__all__ = ["VideoCamera", "VideoCameraError", "VideoFileCamera"]
