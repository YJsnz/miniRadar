"""俯视地图渲染：目标、速度箭头、原始测量与历史轨迹。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

from core.config import MapConfig, project_path
from core.types import TargetState
from localization.coordinate import world_to_map_pixel
from visualization.trajectory import TrajectoryHistory


COLOR_RAW = (40, 220, 245)
COLOR_ESTIMATED = (60, 220, 100)
COLOR_PREDICTED = (40, 150, 245)
COLOR_VELOCITY = (60, 70, 240)
COLOR_GRID = (78, 86, 94)
COLOR_TEXT = (232, 238, 242)


def _generate_grid(width_px: int, height_px: int) -> np.ndarray:
    image = np.full((height_px, width_px, 3), (31, 38, 45), dtype=np.uint8)
    return image


class MapViewRenderer:
    """加载地图底图并在其上绘制世界坐标目标。"""

    def __init__(
        self,
        map_config: MapConfig,
        *,
        root: str | Path | None = None,
        map_image: np.ndarray | None = None,
        output_size: tuple[int, int] = (720, 720),
        velocity_arrow_s: float = 0.3,
    ) -> None:
        self.width_m = float(map_config.width_m)
        self.height_m = float(map_config.height_m)
        self.grid_cells = tuple(map_config.grid_cells)
        self.output_size = (int(output_size[0]), int(output_size[1]))
        if self.output_size[0] <= 0 or self.output_size[1] <= 0:
            raise ValueError("output_size 必须为正")
        if map_image is None and map_config.image:
            image_path = project_path(map_config.image, root)
            if image_path.is_file():
                loaded = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if loaded is not None:
                    map_image = loaded
        if map_image is None:
            base = _generate_grid(*self.output_size)
        else:
            if not isinstance(map_image, np.ndarray) or map_image.ndim != 3:
                raise ValueError("map_image 必须是 BGR 图像")
            base = cv2.resize(
                map_image,
                self.output_size,
                interpolation=cv2.INTER_AREA,
            )
            # 地图底图可能是亮色，仅叠加淡网格与标记，不改变底图主体。
        self.map_image = base.copy()
        self.velocity_arrow_s = float(velocity_arrow_s)
        self._overlay_grid()

    def _overlay_grid(self) -> None:
        height, width = self.map_image.shape[:2]
        # 在独立图层上绘制网格，再半透明叠加，避免破坏底图。
        overlay = self.map_image.copy()
        cells_x, cells_y = self.grid_cells
        for index in range(cells_x + 1):
            x = int(round(index / cells_x * (width - 1)))
            cv2.line(overlay, (x, 0), (x, height - 1), COLOR_GRID, 1)
        for index in range(cells_y + 1):
            y = int(round((1.0 - index / cells_y) * (height - 1)))
            cv2.line(overlay, (0, y), (width - 1, y), COLOR_GRID, 1)
        mean_luma = float(self.map_image.mean())
        alpha = 0.20 if mean_luma > 150 else 0.55
        self.map_image = cv2.addWeighted(overlay, alpha, self.map_image, 1.0 - alpha, 0.0)

    def world_to_pixel(self, xy_m: Sequence[float]) -> tuple[int, int]:
        height, width = self.map_image.shape[:2]
        px, py = world_to_map_pixel(
            xy_m,
            width,
            height,
            self.width_m,
            self.height_m,
        )
        return int(round(px)), int(round(py))

    def render(
        self,
        targets: Sequence[TargetState],
        histories: Mapping[int, Sequence[tuple[float, float]]]
        | TrajectoryHistory
        | None = None,
        *,
        simulated: bool = False,
    ) -> np.ndarray:
        image = self.map_image.copy()
        height, width = image.shape[:2]
        if isinstance(histories, TrajectoryHistory):
            history_map: Mapping[int, Sequence[tuple[float, float]]] = histories.as_dict()
        else:
            history_map = histories or {}

        palette = (
            (80, 190, 250),
            (120, 230, 130),
            (230, 150, 220),
            (240, 200, 90),
            (180, 150, 250),
        )
        for index, (track_id, points) in enumerate(sorted(history_map.items())):
            if len(points) < 2:
                continue
            color = palette[index % len(palette)]
            pixel_points = np.asarray(
                [self.world_to_pixel(point) for point in points],
                dtype=np.int32,
            ).reshape(-1, 1, 2)
            cv2.polylines(image, [pixel_points], False, color, 2, cv2.LINE_AA)

        for target in targets:
            if target.raw_xy_m is not None:
                raw_px = self.world_to_pixel(target.raw_xy_m)
                cv2.circle(image, raw_px, 6, COLOR_RAW, 2, cv2.LINE_AA)
            if target.xy_m is None:
                continue
            position = self.world_to_pixel(target.xy_m)
            color = COLOR_PREDICTED if target.is_predicted else COLOR_ESTIMATED
            if target.is_predicted:
                cv2.drawMarker(
                    image,
                    position,
                    color,
                    cv2.MARKER_DIAMOND,
                    14,
                    2,
                )
            else:
                cv2.circle(image, position, 7, color, -1, cv2.LINE_AA)
            if target.velocity_mps is not None:
                tip_world = (
                    target.xy_m[0] + target.velocity_mps[0] * self.velocity_arrow_s,
                    target.xy_m[1] + target.velocity_mps[1] * self.velocity_arrow_s,
                )
                tip = self.world_to_pixel(tip_world)
                if tip != position:
                    cv2.arrowedLine(
                        image,
                        position,
                        tip,
                        COLOR_VELOCITY,
                        2,
                        cv2.LINE_AA,
                        tipLength=0.25,
                    )
            identity = target.robot_id or "?"
            label = f"T{target.track_id} {identity}"
            if target.is_predicted:
                label += " pred"
            label_x = min(max(6, position[0] + 10), width - 120)
            label_y = min(max(16, position[1] - 10), height - 8)
            text_color = (20, 20, 20) if float(self.map_image.mean()) > 150 else COLOR_TEXT
            cv2.putText(
                image,
                label,
                (label_x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                text_color,
                2 if float(self.map_image.mean()) > 150 else 1,
                cv2.LINE_AA,
            )

        self._draw_legend(image, simulated=simulated)
        return image

    @staticmethod
    def _draw_legend(image: np.ndarray, *, simulated: bool) -> None:
        height, width = image.shape[:2]
        panel_w = min(width - 16, 360)
        panel_h = 30 if not simulated else 54
        overlay = image.copy()
        cv2.rectangle(
            overlay,
            (8, 8),
            (8 + panel_w, 8 + panel_h),
            (20, 26, 32),
            -1,
        )
        image[:] = cv2.addWeighted(overlay, 0.78, image, 0.22, 0.0)
        y = 27
        cv2.circle(image, (24, y), 5, COLOR_RAW, 2, cv2.LINE_AA)
        cv2.putText(image, "Raw", (35, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_TEXT, 1, cv2.LINE_AA)
        cv2.circle(image, (94, y), 5, COLOR_ESTIMATED, -1, cv2.LINE_AA)
        cv2.putText(image, "Estimated", (105, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_TEXT, 1, cv2.LINE_AA)
        cv2.drawMarker(image, (205, y), COLOR_PREDICTED, cv2.MARKER_DIAMOND, 10, 1)
        cv2.putText(image, "Predicted", (216, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_TEXT, 1, cv2.LINE_AA)
        cv2.arrowedLine(image, (302, y), (332, y), COLOR_VELOCITY, 2, cv2.LINE_AA, tipLength=0.3)
        if simulated:
            cv2.putText(
                image,
                "SIMULATED GEOMETRY / DATA",
                (14, 49),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (0, 210, 255),
                1,
                cv2.LINE_AA,
            )


__all__ = ["MapViewRenderer"]
