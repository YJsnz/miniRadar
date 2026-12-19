"""双视图对应点选取器，支持滚轮缩放、拖动平移、撤销和保存。"""

from __future__ import annotations

import cv2
import numpy as np

from localization.perspective import (
    HomographyError,
    fit_homography,
    project_points,
)
from tool.map_point_selector.image_canvas import screen_to_image, zoom_transform
from tool.map_point_selector.map_canvas import map_pixel_to_world, world_to_map_pixel
from tool.map_point_selector.point_manager import PointManager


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
        return screen_to_image(x, y, self.scale, self.offset_x, self.offset_y,
                               self.image.shape[1], self.image.shape[0])

    def zoom_at(self, x: int, y: int, factor: float) -> None:
        self.scale, self.offset_x, self.offset_y = zoom_transform(
            x, y, self.scale, self.offset_x, self.offset_y, factor
        )


class PointSelector:
    def __init__(self, image: np.ndarray, map_image: np.ndarray, width_m: float, height_m: float) -> None:
        self.image = image
        self.map_image = map_image
        self.width_m = width_m
        self.height_m = height_m
        self.window = "MiniRadar Map Point Selector"
        self.panel_width = 800
        self.panel_height = 700
        self.left = View(image, self.panel_width, self.panel_height)
        self.right = View(map_image, self.panel_width, self.panel_height)
        self.points = PointManager()
        self.drag_view: View | None = None
        self.last_xy: tuple[int, int] | None = None
        self.dragged = False

    def render(self) -> np.ndarray:
        left, right = self.left.draw(), self.right.draw()
        for index, pair in enumerate(self.points.pairs, 1):
            x, y = pair["image_px"]
            sx = round(self.left.offset_x + x * self.left.scale)
            sy = round(self.left.offset_y + y * self.left.scale)
            cv2.circle(left, (sx, sy), 7, (30, 40, 255), 2)
            cv2.putText(left, str(index), (sx + 8, sy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (30, 40, 255), 2, cv2.LINE_AA)
            world_x, world_y = pair["world_xy_m"]
            map_x, map_y = world_to_map_pixel((world_x, world_y), self.map_image.shape[1],
                                               self.map_image.shape[0], self.width_m, self.height_m)
            mx = round(self.right.offset_x + map_x * self.right.scale)
            my = round(self.right.offset_y + map_y * self.right.scale)
            cv2.circle(right, (mx, my), 7, (30, 40, 255), 2)
            cv2.putText(right, str(index), (mx + 8, my - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (30, 40, 255), 2, cv2.LINE_AA)
        if self.points.pending_image is not None:
            px, py = self.points.pending_image
            sx, sy = round(self.left.offset_x + px * self.left.scale), round(self.left.offset_y + py * self.left.scale)
            cv2.drawMarker(left, (sx, sy), (0, 230, 255), cv2.MARKER_CROSS, 18, 2)
        fit_text = "Fit preview: >= 4 points"
        if len(self.points.pairs) >= 4:
            try:
                matrix, inliers = fit_homography(self.points.pairs)
                image_points = [pair["image_px"] for pair in self.points.pairs]
                world_points = [pair["world_xy_m"] for pair in self.points.pairs]
                predicted = project_points(matrix, image_points)
                errors = [
                    float(
                        np.linalg.norm(
                            predicted[index] - np.asarray(world_points[index])
                        )
                    )
                    for index in inliers
                ]
                fit_text = (
                    f"Preview H: {len(inliers)}/{len(self.points.pairs)} inliers | "
                    f"mean inlier err {np.mean(errors):.4f} m"
                )
            except HomographyError as error:
                fit_text = f"Preview H failed: {error}"
        cv2.putText(left, "IMAGE PIXELS", (16, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (230, 240, 245), 2, cv2.LINE_AA)
        cv2.putText(right, "WORLD METERS (origin bottom-left)", (16, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (230, 240, 245), 2, cv2.LINE_AA)
        cv2.putText(left, fit_text, (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (190, 220, 240), 1, cv2.LINE_AA)
        canvas = np.hstack((left, right))
        cv2.rectangle(canvas, (0, self.panel_height - 30), (canvas.shape[1], self.panel_height), (24, 30, 36), -1)
        text = "Left-click image, then map | Wheel: zoom | Right-drag: pan | Z: undo | R: reset | S/Q: save and quit"
        cv2.putText(canvas, text, (12, self.panel_height - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (220, 232, 240), 1, cv2.LINE_AA)
        return canvas

    def on_mouse(self, event: int, x: int, y: int, flags: int, _: object) -> None:
        view = self.left if x < self.panel_width else self.right
        local_x = x if view is self.left else x - self.panel_width
        local_y = y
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
            if view is self.left:
                self.points.select_image(point)
                print(f"图像点：({point[0]:.2f}, {point[1]:.2f}) px；请在右侧地图选择对应位置。")
            elif self.points.pending_image is not None:
                world_x, world_y = map_pixel_to_world(point, self.map_image.shape[1],
                                                       self.map_image.shape[0], self.width_m, self.height_m)
                self.points.select_world((world_x, world_y))
                print(f"已配对第 {len(self.points.pairs)} 点：世界坐标 ({world_x:.3f}, {world_y:.3f}) m")

    def run(self) -> list[dict]:
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window, self.panel_width * 2, self.panel_height)
        cv2.setMouseCallback(self.window, self.on_mouse)
        while True:
            cv2.imshow(self.window, self.render())
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                break
            if key == ord("z"):
                self.points.undo()
            if key == ord("r"):
                self.points.reset()
        cv2.destroyWindow(self.window)
        return self.points.pairs
