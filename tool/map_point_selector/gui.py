"""实际相机图像/地图对应点交互选择与 H 实时拟合预览。"""

from __future__ import annotations

import time
from typing import Callable

import cv2
import numpy as np

from core.config import WorldKalmanConfig
from core.types import TargetState
from estimation import WorldEstimator
from localization import (
    HomographyCalibration,
    HomographyError,
    ProjectionError,
    WorldBounds,
    WorldLocator,
)
from localization.coordinate import map_pixel_to_world, world_to_map_pixel
from localization.ground_point import bottom_center
from localization.perspective import (
    fit_homography,
    pixels_to_world,
    validate_mapping,
    validation_statistics,
)
from tool.common.chinese_text import chinese_text_size, draw_chinese_texts
from tool.map_point_selector.detection import DetectionPreview
from tool.map_point_selector.image_canvas import screen_to_image, zoom_transform
from tool.map_point_selector.point_manager import PointManager
from visualization.camera_view import (
    COLOR_MEASURED,
    COLOR_PREDICTED,
    draw_camera_view,
)
from visualization.trajectory import TrajectoryBuffer


def _truncate_text(text: str, max_width: int, size: int) -> str:
    if chinese_text_size(text, size)[0] <= max_width:
        return text
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if chinese_text_size(text[:middle] + "…", size)[0] <= max_width:
            low = middle
        else:
            high = middle - 1
    return text[:low].rstrip() + "…"


class View:
    def __init__(self, image: np.ndarray, panel_width: int, panel_height: int) -> None:
        self.image = image
        self.panel_width = panel_width
        self.panel_height = panel_height
        self.scale = min(panel_width / image.shape[1], panel_height / image.shape[0])
        self.offset_x = (panel_width - image.shape[1] * self.scale) / 2
        self.offset_y = (panel_height - image.shape[0] * self.scale) / 2

    def draw(self) -> np.ndarray:
        canvas = np.full((self.panel_height, self.panel_width, 3), (32, 39, 46), np.uint8)
        width = max(1, round(self.image.shape[1] * self.scale))
        height = max(1, round(self.image.shape[0] * self.scale))
        resized = cv2.resize(self.image, (width, height), interpolation=cv2.INTER_AREA)
        x, y = round(self.offset_x), round(self.offset_y)
        sx0, sy0 = max(0, -x), max(0, -y)
        dx0, dy0 = max(0, x), max(0, y)
        copy_w = min(width - sx0, self.panel_width - dx0)
        copy_h = min(height - sy0, self.panel_height - dy0)
        if copy_w > 0 and copy_h > 0:
            canvas[dy0:dy0 + copy_h, dx0:dx0 + copy_w] = resized[
                sy0:sy0 + copy_h, sx0:sx0 + copy_w
            ]
        return canvas

    def image_point(self, x: float, y: float) -> tuple[float, float] | None:
        return screen_to_image(
            x,
            y,
            self.scale,
            self.offset_x,
            self.offset_y,
            self.image.shape[1],
            self.image.shape[0],
        )

    def zoom_at(self, x: int, y: int, factor: float) -> None:
        self.scale, self.offset_x, self.offset_y = zoom_transform(
            x,
            y,
            self.scale,
            self.offset_x,
            self.offset_y,
            factor,
        )

    def screen(self, x: float, y: float) -> tuple[int, int]:
        return (
            round(self.offset_x + x * self.scale),
            round(self.offset_y + y * self.scale),
        )


class PointSelector:
    """四边配对选择，4 个标定点后实时拟合 H，并可独立验证确认。"""

    COLORS = {
        "fit": (40, 80, 255),
        "validation": (220, 80, 220),
        "predicted": (0, 220, 255),
    }

    def __init__(
        self,
        image: np.ndarray,
        map_image: np.ndarray,
        width_m: float,
        height_m: float,
        *,
        ransac_threshold_m: float = 0.05,
        max_error_m: float | None = None,
        world_config: WorldKalmanConfig | None = None,
    ) -> None:
        self.image = image
        self.map_image = map_image
        self.width_m = width_m
        self.height_m = height_m
        self.ransac_threshold_m = ransac_threshold_m
        self.max_error_m = max_error_m
        self.world_config = world_config or WorldKalmanConfig()
        self.window = "MiniRadar Camera-Map Homography Selector"
        self.panel_width = 800
        self.panel_height = 700
        self.footer_height = 128
        self.left = View(map_image, self.panel_width, self.panel_height)
        self.right = View(image, self.panel_width, self.panel_height)
        self.points = PointManager()
        self.drag_view: View | None = None
        self.last_xy: tuple[int, int] | None = None
        self.dragged = False
        self.accepted = False
        self.should_exit = False
        self.H: np.ndarray | None = None
        self.inliers: list[int] = []
        self.fit_validation: list[dict] = []
        self.fit_mean_error_m: float | None = None
        self.fit_max_error_m: float | None = None
        self.validation_results: list[dict] = []
        self.validation_mean_error_m: float | None = None
        self.validation_max_error_m: float | None = None
        self.confirmed = False
        self.live_mode = False
        self.live_fps: float | None = None
        self._live_frame_count = 0
        self._last_periodic_log_at: float | None = None
        self._last_live_timestamp: float | None = None
        self.hover_description = "鼠标移到按钮上可查看功能说明"
        self.logs: list[str] = []
        self.detection_preview: DetectionPreview | None = None
        self.detection_targets: list[TargetState] = []
        self.detection_objects = ()
        self.detection_tracks = ()
        self._detection_track_map: dict[int, int] = {}
        self.world_estimator = WorldEstimator(self.world_config)
        self._locator: WorldLocator | None = None
        self._locator_h: np.ndarray | None = None
        self.trajectories = TrajectoryBuffer(max_points=300)
        self._last_detection_frame_id: int | None = None
        self._detection_fps: float | None = None
        self._detection_error_logged: str | None = None
        self._last_detection_count: int | None = None
        self._last_world_target_count: int | None = None
        self.message = ""
        self._log("每次启动重新选点：请先在右侧实际相机画面点地面点，再在左侧地图点对应位置")

    def _log(self, text: str) -> None:
        self.message = text
        self.logs.append(f"[{time.strftime('%H:%M:%S')}] {text}")
        if len(self.logs) > 5:
            del self.logs[:-5]

    def _periodic_status_text(self) -> str:
        mode_text = "独立验证" if self.points.mode == "validation" else "标定"
        detection_fps_text = (
            f"{self._detection_fps:.1f}"
            if self._detection_fps is not None
            else "--"
        )
        h_state = (
            "已确认"
            if self.confirmed
            else ("已拟合" if self.H is not None else "未拟合")
        )
        fps = f"{self.live_fps:.1f}" if self.live_fps is not None else "--"
        detection_fps = (
            f"{self._detection_fps:.1f}"
            if self._detection_fps is not None
            else "--"
        )
        return (
            f"实时：{fps} FPS，刷新 {self._live_frame_count} 帧；"
            f"检测：{detection_fps} FPS，车辆 {len(self.detection_objects)}，"
            f"地图 {len(self.detection_targets)}；{mode_text}，"
            f"标定 {len(self.points.pairs)} 对，H {h_state}"
        )

    def button_layout(self) -> list[dict]:
        """返回底部可点击按钮的屏幕区域与启用状态。"""

        labels = [
            ("fit", "计算/更新 H"),
            (
                "validation",
                "返回标定模式"
                if self.points.mode == "validation"
                else "进入独立验证",
            ),
            ("confirm", "确认验证"),
            ("undo", "撤销上一步"),
            ("reset", "清空并重置"),
            ("save", "保存配置并退出"),
            ("cancel", "取消且不保存"),
        ]
        descriptions = {
            "fit": "根据当前至少 4 对标定点计算或更新 H，并显示拟合残差",
            "validation": (
                "返回标定模式，继续选点会更新 H"
                if self.points.mode == "validation"
                else "进入独立验证模式，之后选择的点不参与 H 拟合"
            ),
            "confirm": "用独立验证点确认标定结果，超过允许误差时不会确认",
            "undo": "撤销当前模式下最后一次选择的图像点/地图点对应",
            "reset": "清空全部标定点、验证点、H 和确认状态",
            "save": "保存 H、点位、验证结果和当前实时帧，然后关闭界面",
            "cancel": "放弃本次操作并关闭界面，已有配置文件保持不变",
        }
        current_size = 0 if self.points.pending_image is None else 1
        if self.points.mode == "validation":
            current_size += len(self.points.validation_pairs)
        else:
            current_size += len(self.points.pairs)
        enabled = {
            "fit": len(self.points.pairs) >= 4,
            "validation": len(self.points.pairs) >= 4,
            "confirm": (
                self.H is not None
                and bool(self.points.validation_pairs)
            ),
            "undo": current_size > 0,
            "reset": bool(
                self.points.pairs
                or self.points.validation_pairs
                or self.points.pending_image
            ),
            "save": self.H is not None or len(self.points.pairs) >= 4,
            "cancel": True,
        }
        gap = 8
        left = 12
        buttons = []
        rows = (labels[:3], labels[3:])
        for row_index, row_labels in enumerate(rows):
            button_width = (
                self.panel_width - 2 * left - gap * (len(row_labels) - 1)
            ) // len(row_labels)
            y1 = self.panel_height + 10 + row_index * 48
            y2 = y1 + 38
            for column, (key, label) in enumerate(row_labels):
                x1 = left + column * (button_width + gap)
                buttons.append(
                    {
                        "key": key,
                        "label": label,
                        "x1": x1,
                        "y1": y1,
                        "x2": x1 + button_width,
                        "y2": y2,
                        "enabled": enabled[key],
                        "description": descriptions[key],
                    }
                )
        return buttons

    def _handle_action(self, action: str) -> None:
        if action == "fit":
            if len(self.points.pairs) >= 4:
                self.fit()
            else:
                self._log("至少选择 4 对标定点后才能拟合 H")
        elif action == "validation":
            if len(self.points.pairs) >= 4:
                self.points.toggle_mode()
                self._log(
                    "独立验证模式：H 保持不变，请继续选择独立验证点"
                    if self.points.mode == "validation"
                    else "标定模式：新增点会重新计算 H"
                )
            else:
                self._log("请先完成至少 4 对标定点")
        elif action == "confirm":
            self.confirm()
        elif action == "undo":
            self.points.undo()
            if self.points.mode == "calibration":
                if len(self.points.pairs) >= 4:
                    self.fit()
                else:
                    self.H = None
                    self.inliers = []
                    self._reset_world_preview()
                    self._log(
                        f"还需要 {4 - len(self.points.pairs)} 对标定点"
                    )
            else:
                self.update_validation()
        elif action == "reset":
            self.points.reset()
            self.H = None
            self.inliers = []
            self.confirmed = False
            self.validation_results = []
            self._reset_world_preview()
            self._log("已重置；请重新选择至少 4 对标定点")
        elif action == "save":
            if self.H is None:
                self.fit()
            if self.H is None:
                return
            if self.points.validation_pairs and not self.confirmed:
                if not self.confirm():
                    return
            self._log("正在保存 H、点位和验证结果，并退出")
            self.accepted = True
            self.should_exit = True
        elif action == "cancel":
            self._log("已取消，本次结果不会写入配置文件")
            self.accepted = False
            self.should_exit = True

    def _map_screen(self, world_xy: tuple[float, float]) -> tuple[int, int]:
        map_x, map_y = world_to_map_pixel(
            world_xy,
            self.map_image.shape[1],
            self.map_image.shape[0],
            self.width_m,
            self.height_m,
        )
        return self.left.screen(map_x, map_y)

    def update_image(self, frame: np.ndarray) -> None:
        """更新右侧实时相机图像，不改变已选择点、H 或验证状态。"""

        if not isinstance(frame, np.ndarray) or frame.ndim != 3:
            raise ValueError("实时相机帧必须是 BGR 图像")
        if frame.shape != self.image.shape:
            raise ValueError(
                f"实时相机帧尺寸 {frame.shape[1]}×{frame.shape[0]} "
                f"与初始化尺寸 {self.image.shape[1]}×{self.image.shape[0]} 不一致"
            )
        self.image = frame.copy()
        self.right.image = self.image

    def _reset_world_preview(self) -> None:
        self.detection_targets = []
        self.world_estimator.reset()
        self.trajectories.clear()
        self._locator = None
        self._locator_h = None
        self._last_detection_frame_id = None
        self._last_world_target_count = None

    def set_detection_preview(
        self,
        preview: DetectionPreview | None,
    ) -> None:
        if preview is None:
            return
        self.detection_preview = preview
        self.detection_objects = preview.vehicles
        self.detection_tracks = preview.tracks
        self._detection_track_map = preview.vehicle_for_track
        self._detection_fps = preview.detection_fps
        if preview.error and preview.error != self._detection_error_logged:
            self._detection_error_logged = preview.error
            self._log(f"车辆检测失败：{preview.error}")
        if preview.frame_id == self._last_detection_frame_id:
            return
        self._last_detection_frame_id = preview.frame_id
        if len(preview.vehicles) != self._last_detection_count:
            self._last_detection_count = len(preview.vehicles)
            if preview.vehicles:
                message = f"实时检测到 {len(preview.vehicles)} 辆车"
                if self.H is not None:
                    message += "，正在映射到地图"
                else:
                    message += "，计算 H 后将显示地图位置"
                self._log(message)
            else:
                self._log("实时检测已运行：当前画面未检测到车辆")
        if self.H is None:
            self.detection_targets = []
            self._last_world_target_count = 0
            return
        if self._locator is None or self._locator_h is None or not np.allclose(
            self._locator_h,
            self.H,
        ):
            calibration = HomographyCalibration(
                H=self.H,
                image_size=(self.image.shape[1], self.image.shape[0]),
                geometry_id=f"live-preview:{self.image.shape[1]}x{self.image.shape[0]}",
                map_size=(self.width_m, self.height_m),
            )
            self._locator = WorldLocator(
                calibration,
                WorldBounds(self.width_m, self.height_m),
            )
            self._locator_h = self.H.copy()
            self.world_estimator.reset()
            self.trajectories.clear()
        measurements = []
        for track in preview.tracks:
            vehicle_index = preview.vehicle_for_track.get(track.track_id)
            if vehicle_index is None:
                continue
            detection = preview.vehicles[vehicle_index]
            measurements.append(
                self._locator.to_world_measurement(
                    track_id=track.track_id,
                    timestamp_s=preview.timestamp_s,
                    bbox_xyxy=detection.bbox_xyxy,
                )
            )
        self.detection_targets = self.world_estimator.update(
            measurements,
            preview.tracks,
            preview.timestamp_s,
        )
        self.trajectories.update(
            self.detection_targets,
            prune_missing=True,
        )
        if len(self.detection_targets) != self._last_world_target_count:
            self._last_world_target_count = len(self.detection_targets)
            self._log(
                f"地图定位已更新：显示 {len(self.detection_targets)} 辆已定位车辆"
            )

    def fit(self) -> bool:
        if len(self.points.pairs) < 4:
            self.H = None
            self._log(f"还需要 {4 - len(self.points.pairs)} 对标定点")
            return False
        try:
            self.H, self.inliers = fit_homography(
                self.points.pairs,
                self.ransac_threshold_m,
            )
            self._reset_world_preview()
            self.fit_validation = validate_mapping(
                self.H,
                self.points.pairs,
                map_size=(self.width_m, self.height_m),
            )
            (
                self.fit_mean_error_m,
                self.fit_max_error_m,
            ) = validation_statistics(self.fit_validation)
            self.confirmed = False
            self._log(
                f"H 已拟合：内点 {len(self.inliers)}/{len(self.points.pairs)}，"
                f"拟合残差 平均/最大 "
                f"{self.fit_mean_error_m:.4f}/{self.fit_max_error_m:.4f} 米"
            )
            return True
        except (HomographyError, ProjectionError, ValueError) as error:
            self.H = None
            self._log(f"H 拟合失败：{error}")
            return False

    def update_validation(self) -> bool:
        self.confirmed = False
        if self.H is None or not self.points.validation_pairs:
            self.validation_results = []
            self.validation_mean_error_m = None
            self.validation_max_error_m = None
            return False
        try:
            self.validation_results = validate_mapping(
                self.H,
                self.points.validation_pairs,
                map_size=(self.width_m, self.height_m),
            )
            (
                self.validation_mean_error_m,
                self.validation_max_error_m,
            ) = validation_statistics(self.validation_results)
            self._log(
                f"独立验证 {len(self.validation_results)} 点：平均/最大误差 "
                f"{self.validation_mean_error_m:.4f}/"
                f"{self.validation_max_error_m:.4f} 米；请点击“确认验证”"
            )
            return True
        except (ProjectionError, HomographyError, ValueError) as error:
            self.validation_results = []
            self._log(f"独立验证失败：{error}")
            return False

    def confirm(self) -> bool:
        if self.H is None:
            self._log("请先拟合 H，再确认独立验证")
            return False
        if not self.points.validation_pairs:
            self._log("请先在独立验证模式中选择验证点")
            return False
        if not self.update_validation():
            return False
        if (
            self.max_error_m is not None
            and self.validation_max_error_m is not None
            and self.validation_max_error_m > self.max_error_m
        ):
            self.confirmed = False
            self._log(
                f"验证最大误差 {self.validation_max_error_m:.4f} 米，"
                f"超过允许值 {self.max_error_m:.4f} 米"
            )
            return False
        self.confirmed = True
        self._log(
            f"已确认独立验证：最大误差 {self.validation_max_error_m:.4f} 米"
        )
        return True

    def result(self) -> dict:
        return {
            "correspondences": list(self.points.pairs),
            "validation_points": list(self.validation_results),
            "H": self.H.copy() if self.H is not None else None,
            "inliers": list(self.inliers),
            "fit_mean_error_m": self.fit_mean_error_m,
            "fit_max_error_m": self.fit_max_error_m,
            "validation_mean_error_m": self.validation_mean_error_m,
            "validation_max_error_m": self.validation_max_error_m,
            "confirmed": bool(self.confirmed),
            "n_fit_points": len(self.points.pairs),
            "n_validation_points": len(self.points.validation_pairs),
        }

    def render(self) -> np.ndarray:
        left, right = self.left.draw(), self.right.draw()
        text_entries: list[tuple[int, int, str, int, tuple[int, int, int], str]] = []
        if self.detection_objects or self.detection_tracks:
            original_camera_image = self.right.image
            self.right.image = draw_camera_view(
                self.image,
                self.detection_objects,
                self.detection_tracks,
                self.detection_targets,
                track_for_vehicle=self._detection_track_map,
            )
            right = self.right.draw()
            self.right.image = original_camera_image

        # 当前 H 可用后，把真实车辆检测结果叠加到左侧地图。
        if self.detection_targets:
            for target in self.detection_targets:
                history = self.trajectories.get(target.track_id)
                history_pixels = [
                    self._map_screen(point) for point in history
                ]
                if len(history_pixels) > 1:
                    cv2.polylines(
                        left,
                        [np.asarray(history_pixels, dtype=np.int32)],
                        False,
                        (80, 210, 245),
                        2,
                        cv2.LINE_AA,
                    )
            for target in self.detection_targets:
                if target.xy_m is None:
                    continue
                px, py = self._map_screen(target.xy_m)
                if not (
                    0 <= px < self.panel_width
                    and 0 <= py < self.panel_height
                ):
                    continue
                color = COLOR_PREDICTED if target.is_predicted else COLOR_MEASURED
                cv2.circle(left, (px, py), 7, color, -1, cv2.LINE_AA)
                cv2.circle(left, (px, py), 8, (245, 245, 245), 1, cv2.LINE_AA)
                if target.raw_xy_m is not None:
                    raw_pixel = self._map_screen(target.raw_xy_m)
                    cv2.drawMarker(
                        left,
                        raw_pixel,
                        (235, 190, 60),
                        cv2.MARKER_CROSS,
                        10,
                        1,
                        cv2.LINE_AA,
                    )
                if target.velocity_mps is not None:
                    endpoint = self._map_screen(
                        (
                            target.xy_m[0] + target.velocity_mps[0],
                            target.xy_m[1] + target.velocity_mps[1],
                        )
                    )
                    cv2.arrowedLine(
                        left,
                        (px, py),
                        endpoint,
                        color,
                        2,
                        cv2.LINE_AA,
                        tipLength=0.25,
                    )
                label = f"T{target.track_id} {target.robot_id or '?'}"
                if target.is_predicted:
                    label += " 预测"
                text_entries.append(
                    (px + 10, max(4, py - 26), label, 15, color, "lt")
                )

        for index, pair in enumerate(self.points.pairs, 1):
            cx, cy = self.right.screen(*pair["image_px"])
            color = self.COLORS["fit"]
            cv2.circle(right, (cx, cy), 7, color, 2)
            cv2.putText(
                right,
                str(index),
                (cx + 8, cy - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
            mx, my = self._map_screen(tuple(pair["world_xy_m"]))
            cv2.circle(left, (mx, my), 7, color, 2)
            cv2.putText(
                left,
                str(index),
                (mx + 8, my - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

        for index, pair in enumerate(self.points.validation_pairs, 1):
            color = self.COLORS["validation"]
            cx, cy = self.right.screen(*pair["image_px"])
            cv2.drawMarker(right, (cx, cy), color, cv2.MARKER_TRIANGLE_UP, 14, 2)
            text_entries.append(
                (
                    self.panel_width + cx + 8,
                    cy - 22,
                    f"验{index}",
                    16,
                    color,
                    "lt",
                )
            )
            mx, my = self._map_screen(tuple(pair["world_xy_m"]))
            cv2.drawMarker(left, (mx, my), color, cv2.MARKER_TRIANGLE_UP, 14, 2)
            text_entries.append(
                (mx + 8, my - 22, f"验{index}", 16, color, "lt")
            )

        # 用当前 H 把标定点投影回地图，显示拟合误差方向（不是验证点）。
        if self.H is not None:
            for pair in self.points.pairs:
                world = pixels_to_world(self.H, pair["image_px"])
                px, py = self._map_screen(
                    (float(world[0, 0]), float(world[0, 1]))
                )
                cv2.drawMarker(
                    left,
                    (px, py),
                    self.COLORS["predicted"],
                    cv2.MARKER_CROSS,
                    10,
                    1,
                    cv2.LINE_AA,
                )

        if self.points.pending_image is not None:
            px, py = self.points.pending_image
            sx, sy = self.right.screen(px, py)
            cv2.drawMarker(right, (sx, sy), (0, 230, 255), cv2.MARKER_CROSS, 18, 2)

        mode_text = "独立验证" if self.points.mode == "validation" else "标定"
        detection_fps_text = (
            f"{self._detection_fps:.1f}"
            if self._detection_fps is not None
            else "--"
        )
        text_entries.append(
            (
                16,
                18,
                f"世界坐标（米）| 左侧地图 | 原点：左下角",
                20,
                (230, 240, 245),
                "lt",
            )
        )
        text_entries.append(
            (
                self.panel_width + 16,
                18,
                (
                    f"实际相机实时观测 | 相机 FPS：{self.live_fps:.1f} | "
                    f"检测 FPS：{detection_fps_text} | "
                    f"当前模式：{mode_text}"
                    if self.live_mode and self.live_fps is not None
                    else f"实际相机观测 | 当前模式：{mode_text}"
                ),
                19,
                (230, 240, 245),
                "lt",
            )
        )
        canvas = np.hstack((left, right))
        footer = np.full(
            (self.footer_height, canvas.shape[1], 3),
            (24, 30, 36),
            np.uint8,
        )
        cv2.line(
            footer,
            (self.panel_width, 0),
            (self.panel_width, self.footer_height - 1),
            (70, 78, 86),
            1,
        )
        palette = {
            "fit": (70, 110, 190),
            "validation": (150, 75, 165),
            "confirm": (60, 150, 85),
            "undo": (85, 95, 105),
            "reset": (85, 95, 105),
            "save": (55, 165, 80),
            "cancel": (75, 80, 170),
        }
        for button in self.button_layout():
            x1 = button["x1"]
            x2 = button["x2"]
            y1 = button["y1"] - self.panel_height
            y2 = button["y2"] - self.panel_height
            fill = (
                palette[button["key"]]
                if button["enabled"]
                else (48, 53, 59)
            )
            cv2.rectangle(footer, (x1, y1), (x2, y2), fill, -1)
            cv2.rectangle(
                footer,
                (x1, y1),
                (x2, y2),
                (135, 145, 155) if button["enabled"] else (70, 75, 80),
                1,
            )
            text_color = (240, 244, 248) if button["enabled"] else (125, 130, 136)
            text_entries.append(
                (
                    (x1 + x2) // 2,
                    self.panel_height + (y1 + y2) // 2,
                    button["label"],
                    17,
                    text_color,
                    "mm",
                )
            )
        text_entries.append(
            (
                12,
                self.panel_height + 108,
                _truncate_text(
                    self.hover_description,
                    self.panel_width - 24,
                    14,
                ),
                14,
                (190, 205, 220),
                "lt",
            )
        )
        # 右侧图片底部：运行日志与当前状态。
        log_x = self.panel_width + 14
        text_entries.append(
            (
                log_x,
                self.panel_height + 8,
                "运行日志 / 当前状态",
                17,
                (235, 240, 245),
                "lt",
            )
        )
        h_state = "已拟合并确认" if self.confirmed else (
            "已拟合未确认" if self.H is not None else "未拟合"
        )
        text_entries.append(
            (
                log_x,
                self.panel_height + 32,
                _truncate_text(
                    f"模式：{mode_text} | 标定：{len(self.points.pairs)} 对 | "
                    f"验证：{len(self.points.validation_pairs)} 点 | "
                    f"车辆：{len(self.detection_objects)} | "
                    f"地图：{len(self.detection_targets)} | H：{h_state}",
                    self.panel_width - 28,
                    15,
                ),
                15,
                (150, 210, 245) if self.H is None else (170, 230, 190),
                "lt",
            )
        )
        recent_logs = self.logs[-3:]
        for index, line in enumerate(recent_logs):
            color = (
                (70, 230, 100)
                if self.confirmed and index == len(recent_logs) - 1
                else (
                    (90, 190, 245)
                    if index == len(recent_logs) - 1
                    else (185, 195, 205)
                )
            )
            text_entries.append(
                (
                    log_x,
                    self.panel_height + 56 + index * 23,
                    _truncate_text(line, self.panel_width - 28, 14),
                    14,
                    color,
                    "lt",
                )
            )
        result = np.vstack((canvas, footer))
        draw_chinese_texts(result, text_entries)
        return result

    def on_mouse(self, event: int, x: int, y: int, flags: int, _: object) -> None:
        if event == cv2.EVENT_MOUSEMOVE:
            if y >= self.panel_height:
                for button in self.button_layout():
                    if (
                        button["x1"] <= x <= button["x2"]
                        and button["y1"] <= y <= button["y2"]
                    ):
                        prefix = "" if button["enabled"] else "当前不可用："
                        self.hover_description = (
                            prefix + button["description"]
                        )
                        return
            self.hover_description = "鼠标移到按钮上可查看功能说明"
            if self.drag_view is None:
                return
        if event == cv2.EVENT_LBUTTONDOWN and y >= self.panel_height:
            for button in self.button_layout():
                if (
                    button["x1"] <= x <= button["x2"]
                    and button["y1"] <= y <= button["y2"]
                ):
                    if button["enabled"]:
                        self._handle_action(button["key"])
                    return
            return
        left_active = x < self.panel_width
        view = self.left if left_active else self.right
        local_x = x if left_active else x - self.panel_width
        local_y = y
        if local_y >= self.panel_height:
            return
        if event == cv2.EVENT_MOUSEWHEEL:
            delta = (flags >> 16) & 0xFFFF
            if delta >= 0x8000:
                delta -= 0x10000
            view.zoom_at(local_x, local_y, 1.15 if delta > 0 else 1 / 1.15)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.drag_view, self.last_xy, self.dragged = view, (local_x, local_y), False
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_view is not None and self.last_xy is not None:
            local_x = x if self.drag_view is self.left else x - self.panel_width
            dx, dy = local_x - self.last_xy[0], local_y - self.last_xy[1]
            self.drag_view.offset_x += dx
            self.drag_view.offset_y += dy
            self.last_xy = local_x, local_y
            self.dragged = self.dragged or bool(dx or dy)
        elif event == cv2.EVENT_RBUTTONUP:
            self.drag_view, self.last_xy = None, None
        elif event == cv2.EVENT_LBUTTONDOWN:
            point = view.image_point(local_x, local_y)
            if point is None:
                return
            if view is self.right:
                self.points.select_image(point)
                self._log(
                    f"已选择实际相机点 ({point[0]:.2f}, {point[1]:.2f}) 像素；"
                    "请在左侧地图选择对应位置"
                )
            elif view is self.left and self.points.pending_image is not None:
                world_x, world_y = map_pixel_to_world(
                    point,
                    self.map_image.shape[1],
                    self.map_image.shape[0],
                    self.width_m,
                    self.height_m,
                )
                pair = self.points.select_world((world_x, world_y))
                if pair is not None:
                    if self.points.mode == "calibration":
                        self.fit()
                    else:
                        self.update_validation()
            else:
                self._log("请先在右侧实际相机画面选择地面点")

    def run(
        self,
        frame_provider: Callable[[], np.ndarray] | None = None,
        detection_provider: Callable[[], DetectionPreview | None] | None = None,
    ) -> dict:
        self.live_mode = frame_provider is not None
        self._last_live_timestamp = None
        self.live_fps = None
        self._live_frame_count = 0
        self._last_periodic_log_at = None
        self.detection_preview = None
        self.detection_objects = ()
        self.detection_tracks = ()
        self.detection_targets = []
        self._last_detection_count = None
        self._last_world_target_count = None
        if self.live_mode:
            self._log("实时相机已连接，本次启动从 0 点开始重新标定")
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(
            self.window,
            self.panel_width * 2,
            self.panel_height + self.footer_height,
        )
        cv2.setMouseCallback(self.window, self.on_mouse)
        while True:
            if frame_provider is not None:
                now = time.monotonic()
                try:
                    live_frame = frame_provider()
                except Exception as error:
                    self._log(f"实时相机读取失败：{error}")
                    raise RuntimeError(f"实时相机读取失败：{error}") from error
                self.update_image(live_frame)
                if (
                    self._last_live_timestamp is not None
                    and now > self._last_live_timestamp
                ):
                    instant_fps = 1.0 / (now - self._last_live_timestamp)
                    self.live_fps = (
                        instant_fps
                        if self.live_fps is None
                        else self.live_fps * 0.85 + instant_fps * 0.15
                    )
                self._last_live_timestamp = now
                self._live_frame_count += 1
                if self._last_periodic_log_at is None:
                    self._last_periodic_log_at = now
                elif now - self._last_periodic_log_at >= 1.0:
                    self._log(self._periodic_status_text())
                    self._last_periodic_log_at = now
            if detection_provider is not None:
                self.set_detection_preview(detection_provider())
            cv2.imshow(self.window, self.render())
            key = cv2.waitKey(20) & 0xFF
            if key == 27:
                self.accepted = False
                break
            if self.should_exit:
                break
        cv2.destroyWindow(self.window)
        return self.result()
