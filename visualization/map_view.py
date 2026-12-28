"""俯视场地地图：目标、原始/估计/预测状态、历史轨迹和速度箭头。"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

from core.config import MapConfig
from core.types import TargetState
from localization.coordinate import world_to_map_pixel

from .camera_view import COLOR_MEASURED, COLOR_PREDICTED, COLOR_TENTATIVE
from .text import draw_chinese_texts


COLOR_RAW = (235, 190, 60)
COLOR_TRAIL = (170, 145, 90)
COLOR_LABEL = (238, 242, 245)


class MapView:
    """可复用的米制地图渲染器。"""

    def __init__(
        self,
        config: MapConfig,
        *,
        panel_size: tuple[int, int] = (720, 720),
        background_path: str | Path | None = None,
    ) -> None:
        width, height = panel_size
        if width <= 0 or height <= 0:
            raise ValueError("panel_size 的宽高必须大于 0")
        self.config = config
        self.panel_size = (int(width), int(height))
        path = Path(background_path) if background_path else config.image
        self._background_source = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if self._background_source is None:
            self._background_source = self._make_background()

    @staticmethod
    def _make_background() -> np.ndarray:
        image = np.full((800, 800, 3), (248, 248, 245), dtype=np.uint8)
        for value in range(0, 801, 100):
            cv2.line(image, (value, 0), (value, 800), (212, 216, 215), 1)
            cv2.line(image, (0, value), (800, value), (212, 216, 215), 1)
        cv2.rectangle(image, (0, 0), (799, 799), (60, 70, 75), 2)
        return image

    def _to_pixel(self, xy_m: tuple[float, float]) -> tuple[int, int] | None:
        x, y = xy_m
        epsilon = 1e-9
        if not (
            -epsilon <= x <= self.config.width_m + epsilon
            and -epsilon <= y <= self.config.height_m + epsilon
        ):
            return None
        px, py = world_to_map_pixel(
            xy_m,
            self.panel_size[0],
            self.panel_size[1],
            self.config.width_m,
            self.config.height_m,
        )
        return (
            int(np.clip(round(px), 0, self.panel_size[0] - 1)),
            int(np.clip(round(py), 0, self.panel_size[1] - 1)),
        )

    def render(
        self,
        targets: Sequence[TargetState] = (),
        *,
        trajectories: Mapping[int, Sequence[tuple[float, float]]] | None = None,
        velocity_scale_s: float = 1.0,
    ) -> np.ndarray:
        if velocity_scale_s <= 0:
            raise ValueError("velocity_scale_s 必须大于 0")
        canvas = cv2.resize(
            self._background_source,
            self.panel_size,
            interpolation=cv2.INTER_AREA,
        )
        trajectories = trajectories or {}

        # 历史轨迹只来自真实接受估计，颜色与当前位置一致。
        for target in targets:
            history = trajectories.get(target.track_id, ())
            pixels = [
                point
                for world_point in history
                if (point := self._to_pixel(world_point)) is not None
            ]
            if len(pixels) > 1:
                cv2.polylines(
                    canvas,
                    [np.asarray(pixels, dtype=np.int32)],
                    False,
                    COLOR_TRAIL,
                    2,
                    cv2.LINE_AA,
                )

        for target in targets:
            if target.raw_xy_m is not None:
                raw_pixel = self._to_pixel(target.raw_xy_m)
                if raw_pixel is not None:
                    cv2.drawMarker(
                        canvas,
                        raw_pixel,
                        COLOR_RAW,
                        cv2.MARKER_CROSS,
                        12,
                        1,
                        cv2.LINE_AA,
                    )
            if target.xy_m is None:
                if (
                    target.is_predicted
                    and target.raw_xy_m is not None
                    and self._to_pixel(target.raw_xy_m)
                ):
                    pixel = self._to_pixel(target.raw_xy_m)
                    assert pixel is not None
                    cv2.putText(
                        canvas,
                        f"T{target.track_id} predicted timeout",
                        (pixel[0] + 8, pixel[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        COLOR_PREDICTED,
                        1,
                        cv2.LINE_AA,
                    )
                continue
            pixel = self._to_pixel(target.xy_m)
            if pixel is None:
                continue
            color = COLOR_PREDICTED if target.is_predicted else COLOR_MEASURED
            if target.lifecycle == "tentative":
                color = COLOR_TENTATIVE
            cv2.circle(canvas, pixel, 7, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, pixel, 8, (245, 245, 245), 1, cv2.LINE_AA)
            if target.velocity_mps is not None:
                vx, vy = target.velocity_mps
                endpoint = self._to_pixel(
                    (
                        target.xy_m[0] + vx * velocity_scale_s,
                        target.xy_m[1] + vy * velocity_scale_s,
                    )
                )
                if endpoint is not None:
                    cv2.arrowedLine(
                        canvas,
                        pixel,
                        endpoint,
                        color,
                        2,
                        cv2.LINE_AA,
                        tipLength=0.25,
                    )
            label = f"T{target.track_id} {target.robot_id or '?'}"
            if target.is_predicted:
                label += " P"
            cv2.putText(
                canvas,
                label,
                (pixel[0] + 10, max(16, pixel[1] - 9)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                cv2.LINE_AA,
            )

        self._draw_legend(canvas)
        return canvas

    @staticmethod
    def _draw_legend(canvas: np.ndarray) -> None:
        overlay = canvas.copy()
        cv2.rectangle(overlay, (10, 10), (310, 92), (22, 28, 34), -1)
        canvas[:] = cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0)
        entries = (
            (COLOR_MEASURED, "实测 / 已确认"),
            (COLOR_PREDICTED, "预测"),
            (COLOR_RAW, "当前原始测量"),
            (COLOR_TRAIL, "历史轨迹"),
        )
        text_entries = []
        for index, (color, label) in enumerate(entries):
            y = 30 + index * 18
            cv2.circle(canvas, (24, y - 3), 4, color, -1)
            text_entries.append(
                (36, y - 12, label, 14, COLOR_LABEL, "lt")
            )
        draw_chinese_texts(canvas, text_entries)
