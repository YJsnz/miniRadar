"""相机/地图同屏仪表盘与独立 GUI 刷新线程。

推理线程只负责把不可变 ``DisplaySnapshot`` 放入有界最新项队列；GUI 线程只从
队列取最新快照并绘图。两者不直接调用彼此，不会因窗口刷新慢而阻塞推理。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Mapping, Sequence

import cv2
import numpy as np

from core.config import MapConfig
from core.pipeline import BoundedLatestQueue
from core.types import (
    TargetState,
    TrackState,
    VehicleDetection,
    WorldMeasurement,
)

from .camera_view import draw_camera_view
from .map_view import MapView
from .text import draw_chinese_texts
from .trajectory import TrajectoryBuffer


@dataclass(frozen=True, slots=True)
class ProcessingStatus:
    source: str = "unknown"
    mode: str = "unknown"
    calibration_status: str = "uncalibrated"
    geometry_id: str = ""
    capture_fps: float | None = None
    processing_fps: float | None = None
    end_to_end_ms: float | None = None
    dropped_frames: int = 0
    target_count: int = 0
    stage_timings_ms: Mapping[str, float] = field(default_factory=dict)
    message: str = ""


@dataclass(frozen=True, slots=True)
class DisplaySnapshot:
    frame_id: int
    timestamp_s: float
    frame_bgr: np.ndarray
    vehicles: Sequence[VehicleDetection] = ()
    tracks: Sequence[TrackState] = ()
    targets: Sequence[TargetState] = ()
    measurements: Sequence[WorldMeasurement] = ()
    status: ProcessingStatus = field(default_factory=ProcessingStatus)
    track_for_vehicle: Mapping[int, int] | Sequence[int | None] | None = None


def _fit_panel(image: np.ndarray, width: int, height: int) -> np.ndarray:
    canvas = np.full((height, width, 3), (20, 25, 31), dtype=np.uint8)
    source_height, source_width = image.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    left = (width - resized_width) // 2
    top = (height - resized_height) // 2
    canvas[top:top + resized_height, left:left + resized_width] = resized
    return canvas


class DashboardRenderer:
    """纯 NumPy/OpenCV 渲染器，可在无显示环境下测试。"""

    def __init__(
        self,
        map_config: MapConfig,
        *,
        camera_panel_size: tuple[int, int] = (800, 640),
        map_panel_size: tuple[int, int] = (640, 640),
        status_height: int = 112,
        trail_length: int = 300,
        velocity_scale_s: float = 1.0,
    ) -> None:
        if status_height <= 0:
            raise ValueError("status_height 必须大于 0")
        self.camera_panel_size = camera_panel_size
        self.map_panel_size = map_panel_size
        self.status_height = int(status_height)
        self.velocity_scale_s = float(velocity_scale_s)
        self.map_view = MapView(map_config, panel_size=map_panel_size)
        self.trajectories = TrajectoryBuffer(max_points=trail_length)

    def render(self, snapshot: DisplaySnapshot) -> np.ndarray:
        if not isinstance(snapshot, DisplaySnapshot):
            raise TypeError("snapshot 必须是 DisplaySnapshot")
        self.trajectories.update(
            snapshot.targets,
            prune_missing=True,
            include_predicted=False,
        )
        camera = draw_camera_view(
            snapshot.frame_bgr,
            snapshot.vehicles,
            snapshot.tracks,
            snapshot.targets,
            track_for_vehicle=snapshot.track_for_vehicle,
        )
        camera_panel = _fit_panel(
            camera,
            self.camera_panel_size[0],
            self.camera_panel_size[1],
        )
        map_panel = self.map_view.render(
            snapshot.targets,
            trajectories=self.trajectories.snapshot(),
            velocity_scale_s=self.velocity_scale_s,
        )
        top = np.hstack((camera_panel, map_panel))
        status = self._render_status(snapshot)
        return np.vstack((top, status))

    def _render_status(self, snapshot: DisplaySnapshot) -> np.ndarray:
        width = self.camera_panel_size[0] + self.map_panel_size[0]
        height = self.status_height
        panel = np.full((height, width, 3), (24, 30, 37), dtype=np.uint8)
        status = snapshot.status
        capture = (
            f"{status.capture_fps:.1f}"
            if status.capture_fps is not None
            else "--"
        )
        processing = (
            f"{status.processing_fps:.1f}"
            if status.processing_fps is not None
            else "--"
        )
        latency = (
            f"{status.end_to_end_ms:.1f} ms"
            if status.end_to_end_ms is not None
            else "--"
        )
        stage_text = "  ".join(
            f"{dict(detect='检测', track='跟踪', loc='定位', est='估计').get(name, name)}"
            f":{value:.1f}ms"
            for name, value in status.stage_timings_ms.items()
        )
        geo = (
            status.geometry_id[:16] + "…"
            if len(status.geometry_id) > 16
            else status.geometry_id
        )
        lines = [
            (
                f"输入：{status.source} | 模式：{status.mode} | "
                f"帧：{snapshot.frame_id} | 时间：{snapshot.timestamp_s:.3f}s | "
                f"标定：{status.calibration_status}"
            ),
            (
                f"采集：{capture} FPS  处理：{processing} FPS  "
                f"端到端：{latency}  丢帧：{status.dropped_frames}  "
                f"目标：{status.target_count}"
            ),
            stage_text or "阶段耗时：暂无",
            f"几何ID：{geo or '未知'}  {status.message}".rstrip(),
        ]
        draw_chinese_texts(
            panel,
            [
                (14, 8 + index * 24, line, 17 if index < 3 else 15, (222, 231, 238), "lt")
                for index, line in enumerate(lines)
            ],
        )
        return panel


class DashboardWindow:
    """只消费最新快照的 GUI 循环，不执行任何采集或推理。"""

    def __init__(
        self,
        queue: BoundedLatestQueue[DisplaySnapshot],
        renderer: DashboardRenderer,
        *,
        window_name: str = "MiniRadar Dashboard",
        refresh_hz: float = 30.0,
        stop_event: threading.Event | None = None,
    ) -> None:
        if refresh_hz <= 0:
            raise ValueError("refresh_hz 必须大于 0")
        self.queue = queue
        self.renderer = renderer
        self.window_name = window_name
        self.refresh_hz = float(refresh_hz)
        self.stop_event = stop_event or threading.Event()
        self.last_image: np.ndarray | None = None
        self.refresh_count = 0

    def refresh_once(self, timeout_s: float | None = 0.0) -> np.ndarray | None:
        """拉取队列最新快照并渲染一次；无新帧返回 None。"""

        snapshot = self.queue.get_latest(timeout_s)
        if snapshot is None:
            return None
        image = self.renderer.render(snapshot)
        self.last_image = image
        self.refresh_count += 1
        return image

    def run(self, *, destroy_window: bool = True) -> int:
        """运行 OpenCV 窗口循环；按 Q/ESC 或 stop_event 退出。"""

        interval_ms = max(1, int(round(1000.0 / self.refresh_hz)))
        try:
            while not self.stop_event.is_set():
                started = time.monotonic()
                snapshot = self.queue.get_latest(1.0 / self.refresh_hz)
                if snapshot is not None:
                    image = self.renderer.render(snapshot)
                    self.last_image = image
                    self.refresh_count += 1
                    try:
                        cv2.imshow(self.window_name, image)
                    except cv2.error as error:
                        raise RuntimeError(
                            "无法显示 MiniRadar GUI；无桌面环境时请使用 --headless"
                        ) from error
                elif self.queue.closed:
                    break
                remaining_ms = max(
                    1,
                    int(round((1.0 / self.refresh_hz - (time.monotonic() - started)) * 1000)),
                )
                key = cv2.waitKey(min(interval_ms, remaining_ms)) & 0xFF
                if key in (ord("q"), 27):
                    self.stop_event.set()
                    break
            return 0
        finally:
            if destroy_window:
                try:
                    cv2.destroyWindow(self.window_name)
                except cv2.error:
                    pass


DashboardApp = DashboardWindow
