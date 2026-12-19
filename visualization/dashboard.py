"""相机画面、俯视地图与运行状态面板组合显示。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import cv2
import numpy as np


@dataclass
class DashboardStats:
    frame_id: int = 0
    timestamp_s: float = 0.0
    source: str = ""
    capture_fps: float = 0.0
    processing_fps: float = 0.0
    end_to_end_ms: float | None = None
    target_count: int = 0
    dropped_frames: int = 0
    calibration_status: str = ""
    simulated: bool = False
    stage_ms: Mapping[str, float] = field(default_factory=dict)
    notes: str = ""


def _resize_to(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def compose_dashboard(
    camera_image: np.ndarray,
    map_image: np.ndarray,
    stats: DashboardStats,
    *,
    camera_size: tuple[int, int] = (960, 540),
    map_size: tuple[int, int] = (720, 720),
) -> np.ndarray:
    """组合成左侧相机、右侧地图、顶部状态的单帧界面。"""
    map_img = _resize_to(map_image, map_size)
    camera_img = _resize_to(camera_image, camera_size)
    camera_w, camera_h = camera_size
    map_w, map_h = map_size
    content_h = max(camera_h, map_h)
    header_h = 60
    footer_h = 24
    canvas = np.full(
        (header_h + content_h + footer_h, camera_w + map_w, 3),
        (22, 27, 33),
        dtype=np.uint8,
    )
    cv2.rectangle(canvas, (0, 0), (camera_w + map_w, header_h), (28, 35, 43), -1)
    cv2.line(canvas, (camera_w, header_h), (camera_w, header_h + content_h), (80, 90, 100), 1)

    camera_y = header_h + (content_h - camera_h) // 2
    map_y = header_h + (content_h - map_h) // 2
    canvas[camera_y:camera_y + camera_h, 0:camera_w] = camera_img
    canvas[map_y:map_y + map_h, camera_w:camera_w + map_w] = map_img

    e2e = "n/a" if stats.end_to_end_ms is None else f"{stats.end_to_end_ms:.1f} ms"
    line1 = (
        f"MiniRadar | {stats.source} | frame {stats.frame_id} | "
        f"t={stats.timestamp_s:.3f}s | targets {stats.target_count} | "
        f"dropped {stats.dropped_frames}"
    )
    if stats.simulated:
        line1 += " | SIMULATED"
    cv2.putText(canvas, line1, (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 238, 244), 1, cv2.LINE_AA)
    stage_parts = " ".join(
        f"{name}:{value:.1f}"
        for name, value in stats.stage_ms.items()
        if name != "total"
    )
    line2 = (
        f"capture {stats.capture_fps:.1f} FPS | process {stats.processing_fps:.1f} FPS | "
        f"E2E {e2e} | {stage_parts} | cal: {stats.calibration_status}"
    )
    cv2.putText(canvas, line2, (14, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (175, 210, 230), 1, cv2.LINE_AA)
    if stats.notes:
        cv2.putText(
            canvas,
            stats.notes,
            (12, header_h + content_h + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 190, 200),
            1,
            cv2.LINE_AA,
        )
    return canvas


class MiniRadarWindow:
    """只负责显示与按键轮询，和推理/跟踪解耦。"""

    def __init__(self, window_name: str = "MiniRadar", headless: bool = False) -> None:
        self.window_name = window_name
        self.headless = bool(headless)
        self._created = False

    def show(self, frame: np.ndarray) -> bool:
        """显示一帧；返回 True 表示用户请求退出。"""
        if self.headless:
            return False
        if not self._created:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            self._created = True
        cv2.imshow(self.window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        return key in (ord("q"), 27)

    def close(self) -> None:
        if self._created:
            try:
                cv2.destroyWindow(self.window_name)
                cv2.waitKey(1)
            except cv2.error:
                pass
            self._created = False


__all__ = ["DashboardStats", "MiniRadarWindow", "compose_dashboard"]
