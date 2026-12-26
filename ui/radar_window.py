"""MiniRadar RoboMaster 赛场雷达操作台（PyQt5 / PySide6 兼容）。

界面布局：
* 左上：仓库 8×8 场地地图（真实车辆坐标、速度箭头、历史轨迹）
* 左下：控制台（开始、暂停、结束、重置、截图、保存日志）
* 右上：真实相机画面（MindVision / USB / 视频输入与真实检测框）
* 右下：系统日志

地图底图直接加载 ``config/map.yaml`` 指向的 ``assets/maps/field.png``。
单应性 ``config/homography.yaml`` 未通过独立验证时，只显示真实地图底图并给出
“H 未标定”提示，不伪造车辆世界坐标。
"""

from __future__ import annotations

from datetime import datetime
import html
import importlib.util
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from core.config import ConfigError, load_map_config, project_path
from localization.coordinate import map_pixel_to_world, world_to_map_pixel
from localization.perspective import (
    Homography,
    HomographyError,
    build_field_four_point_homography,
)


def _prepare_qt_environment() -> None:
    """在导入 Qt 之前定位平台插件，避免被 opencv-python 的插件目录污染。"""
    current = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH")
    if current and "cv2" not in current.replace("\\", "/").lower():
        return
    for package_name, subdirs in (
        ("PyQt5", ("Qt5/plugins", "plugins")),
        ("PySide6", ("plugins", "Resources/qt/plugins")),
    ):
        try:
            spec = importlib.util.find_spec(package_name)
        except (ImportError, ValueError):
            spec = None
        if spec is None:
            continue
        if spec.origin:
            package_dir = Path(spec.origin).resolve().parent
        elif spec.submodule_search_locations:
            package_dir = Path(next(iter(spec.submodule_search_locations))).resolve()
        else:
            continue
        for subdir in subdirs:
            candidate = package_dir / subdir
            if (candidate / "platforms").is_dir():
                os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(candidate)
                return
    for candidate in (
        Path("/usr/lib/x86_64-linux-gnu/qt5/plugins"),
        Path("/usr/lib/qt5/plugins"),
    ):
        if (candidate / "platforms").is_dir():
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(candidate)
            return
    if current and "cv2" in current.replace("\\", "/").lower():
        os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)


_prepare_qt_environment()

try:
    from PyQt5 import QtCore, QtGui, QtWidgets

    QT_BINDING = "PyQt5"
except ImportError:  # pragma: no cover - 取决于用户环境
    try:
        from PySide6 import QtCore, QtGui, QtWidgets

        QT_BINDING = "PySide6"
    except ImportError as error:  # pragma: no cover
        raise RuntimeError(
            "雷达前端需要 PyQt5 或 PySide6。请先安装：python3 -m pip install PyQt5"
        ) from error

import numpy as np

if TYPE_CHECKING:
    from ui.live_engine import RadarFrame, RadarLiveEngine


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "data" / "results"

Signal = getattr(QtCore, "pyqtSignal", None) or getattr(QtCore, "Signal", None)
if Signal is None:
    raise RuntimeError("当前 Qt 绑定缺少信号定义")
Qt = QtCore.Qt


def _enum(owner: Any, group_name: str, name: str) -> Any:
    """兼容 PyQt5 的平铺枚举和 Qt6 的作用域枚举。"""
    value = getattr(owner, name, None)
    if value is not None:
        return value
    group = getattr(owner, group_name, None)
    if group is not None and hasattr(group, name):
        return getattr(group, name)
    raise AttributeError(f"无法解析 Qt 枚举：{owner}.{group_name}.{name}")


ALIGN_LEFT = _enum(Qt, "AlignmentFlag", "AlignLeft")
ALIGN_RIGHT = _enum(Qt, "AlignmentFlag", "AlignRight")
ALIGN_CENTER = _enum(Qt, "AlignmentFlag", "AlignCenter")
ALIGN_VCENTER = _enum(Qt, "AlignmentFlag", "AlignVCenter")
KEEP_ASPECT_RATIO = _enum(Qt, "AspectRatioMode", "KeepAspectRatio")
SMOOTH_TRANSFORMATION = _enum(Qt, "TransformationMode", "SmoothTransformation")
NO_PEN = _enum(Qt, "PenStyle", "NoPen")
SOLID_LINE = _enum(Qt, "PenStyle", "SolidLine")
DASH_LINE = _enum(Qt, "PenStyle", "DashLine")
ROUND_CAP = _enum(Qt, "PenCapStyle", "RoundCap")
ROUND_JOIN = _enum(Qt, "PenJoinStyle", "RoundJoin")
NO_BRUSH = _enum(Qt, "BrushStyle", "NoBrush")
WA_STYLED_BACKGROUND = _enum(Qt, "WidgetAttribute", "WA_StyledBackground")
POINTING_HAND_CURSOR = _enum(Qt, "CursorShape", "PointingHandCursor")
CROSS_CURSOR = _enum(Qt, "CursorShape", "CrossCursor")
CLOSED_HAND_CURSOR = _enum(Qt, "CursorShape", "ClosedHandCursor")
LEFT_BUTTON = _enum(Qt, "MouseButton", "LeftButton")
RIGHT_BUTTON = _enum(Qt, "MouseButton", "RightButton")
ANTIALIASING = _enum(QtGui.QPainter, "RenderHint", "Antialiasing")
TEXT_ANTIALIASING = _enum(QtGui.QPainter, "RenderHint", "TextAntialiasing")
SMOOTH_PIXMAP_TRANSFORM = _enum(
    QtGui.QPainter, "RenderHint", "SmoothPixmapTransform"
)
QIMAGE_RGB888 = _enum(QtGui.QImage, "Format", "Format_RGB888")
SIZE_EXPANDING = _enum(QtWidgets.QSizePolicy, "Policy", "Expanding")
TEXT_WRAP = _enum(QtWidgets.QTextEdit, "LineWrapMode", "WidgetWidth")

MONO_FONT = ("JetBrains Mono", "DejaVu Sans Mono", "Consolas", "monospace")
UI_FONT = ("Noto Sans CJK SC", "Microsoft YaHei", "WenQuanYi Micro Hei", "sans-serif")


def _font(
    family: Sequence[str] | str,
    size: float,
    *,
    bold: bool = False,
) -> QtGui.QFont:
    families = [family] if isinstance(family, str) else list(family)
    font = QtGui.QFont()
    if families:
        font.setFamily(families[0])
    font.setPointSizeF(float(size))
    font.setBold(bold)
    return font


def _text_width(metrics: QtGui.QFontMetricsF, text: str) -> float:
    method = getattr(metrics, "horizontalAdvance", None)
    if method is not None:
        return float(method(text))
    return float(metrics.width(text))


def _event_pos(event: Any) -> QtCore.QPointF:
    position = getattr(event, "position", None)
    if callable(position):
        return QtCore.QPointF(position())
    return QtCore.QPointF(event.pos())


def bgr_to_qimage(image: np.ndarray) -> QtGui.QImage:
    """将 BGR uint8 ndarray 转换为独立持有的 QImage。"""
    if image.ndim == 2:
        rgb = np.repeat(image[:, :, None], 3, axis=2)
    elif image.shape[2] == 4:
        rgb = image[:, :, [2, 1, 0]]
    else:
        rgb = image[:, :, ::-1]
    rgb = np.ascontiguousarray(rgb)
    height, width, channels = rgb.shape
    qimage = QtGui.QImage(
        rgb.data,
        width,
        height,
        channels * width,
        QIMAGE_RGB888,
    )
    return qimage.copy()


def _create_default_engine(options: Mapping[str, Any]) -> "RadarLiveEngine":
    """在 QApplication 创建之后再导入 OpenCV 和真实相机引擎。"""
    from ui.live_engine import LiveOptions, RadarLiveEngine

    return RadarLiveEngine(LiveOptions(**dict(options)))


def _load_map_display_config() -> tuple[Path, float, float, tuple[int, int]]:
    """读取仓库地图配置；失败时仍回退到 assets/maps/field.png，不生成假地图。"""
    fallback = PROJECT_ROOT / "assets" / "maps" / "field.png"
    try:
        config, _ = load_map_config("config/map.yaml", root=PROJECT_ROOT)
        image_path = project_path(config.image, PROJECT_ROOT)
        return (
            image_path if image_path.is_file() else fallback,
            float(config.width_m),
            float(config.height_m),
            (int(config.grid_cells[0]), int(config.grid_cells[1])),
        )
    except (ConfigError, OSError, ValueError):
        return fallback, 8.0, 8.0, (8, 8)


def _draw_pill(
    painter: QtGui.QPainter,
    x: float,
    y: float,
    text: str,
    font: QtGui.QFont,
    color: QtGui.QColor,
    *,
    background: QtGui.QColor | None = None,
    border: QtGui.QColor | None = None,
    padding_x: float = 9.0,
    padding_y: float = 4.0,
) -> QtCore.QRectF:
    metrics = QtGui.QFontMetricsF(font)
    width = _text_width(metrics, text) + padding_x * 2.0
    height = metrics.height() + padding_y * 2.0
    rect = QtCore.QRectF(x, y, width, height)
    painter.save()
    painter.setFont(font)
    bg = background or QtGui.QColor(7, 10, 22, 208)
    bd = border or QtGui.QColor(145, 98, 255, 120)
    painter.setBrush(QtGui.QBrush(bg))
    painter.setPen(QtGui.QPen(bd, 1.0))
    painter.drawRoundedRect(rect, 7.0, 7.0)
    painter.setPen(QtGui.QPen(color))
    painter.drawText(rect, ALIGN_CENTER | ALIGN_VCENTER, text)
    painter.restore()
    return rect


class TacticalMapWidget(QtWidgets.QWidget):
    """带坐标标签、速度箭头和历史轨迹的 RM 战术地图。"""

    def __init__(
        self,
        map_image_path: Path | None = None,
        *,
        width_m: float = 8.0,
        height_m: float = 8.0,
        grid_cells: tuple[int, int] = (8, 8),
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 340)
        self.setSizePolicy(SIZE_EXPANDING, SIZE_EXPANDING)
        self._map_image_path = (
            Path(map_image_path)
            if map_image_path is not None
            else PROJECT_ROOT / "assets" / "maps" / "field.png"
        )
        pixmap = QtGui.QPixmap(str(self._map_image_path))
        self._map_pixmap: QtGui.QPixmap | None = (
            None if pixmap.isNull() else pixmap
        )
        self._targets: list[dict[str, Any]] = []
        self._histories: dict[int, list[tuple[float, float]]] = {}
        self._stats: dict[str, Any] = {}
        self._status_text = "待机"
        self._running = False
        self._width_m = float(width_m)
        self._height_m = float(height_m)
        self._grid_cells = (int(grid_cells[0]), int(grid_cells[1]))
        self._font_label = _font(MONO_FONT, 8.6)
        self._font_small = _font(MONO_FONT, 8.0)
        self._font_axis = _font(MONO_FONT, 8.5)
        self._font_title = _font(UI_FONT, 9.2, bold=True)

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(780, 620)

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(420, 340)

    def set_data(
        self,
        targets: Sequence[Mapping[str, Any]],
        histories: Mapping[int, Sequence[Sequence[float]]],
        stats: Mapping[str, Any],
    ) -> None:
        self._targets = [dict(item) for item in targets]
        self._histories = {
            int(track_id): [
                (float(point[0]), float(point[1])) for point in points
            ]
            for track_id, points in histories.items()
        }
        self._stats = dict(stats)
        self._width_m = float(stats.get("width_m", self._width_m))
        self._height_m = float(stats.get("height_m", self._height_m))
        cells = stats.get("grid_cells", list(self._grid_cells))
        if isinstance(cells, Sequence) and len(cells) == 2:
            self._grid_cells = (int(cells[0]), int(cells[1]))
        self.update()

    def clear_data(self) -> None:
        self._targets = []
        self._histories = {}
        self._stats = {}
        self.update()

    def set_status(self, status_text: str, running: bool) -> None:
        self._status_text = str(status_text)
        self._running = bool(running)
        self.update()

    def _field_rect(self) -> QtCore.QRectF:
        width = max(float(self.width()), 1.0)
        height = max(float(self.height()), 1.0)
        left_margin, right_margin = 58.0, 28.0
        top_margin, bottom_margin = 38.0, 48.0
        size = min(
            width - left_margin - right_margin,
            height - top_margin - bottom_margin,
        )
        size = max(size, 80.0)
        x = left_margin + max(0.0, (width - left_margin - right_margin - size) / 2.0)
        y = top_margin + max(0.0, (height - top_margin - bottom_margin - size) / 2.0)
        return QtCore.QRectF(x, y, size, size)

    def _world_to_point(
        self,
        xy_m: Sequence[float],
        field: QtCore.QRectF,
    ) -> QtCore.QPointF:
        x = float(xy_m[0])
        y = float(xy_m[1])
        px = field.left() + (x / self._width_m) * field.width()
        py = field.top() + (1.0 - y / self._height_m) * field.height()
        return QtCore.QPointF(px, py)

    @staticmethod
    def _team_color(robot_id: str | None) -> QtGui.QColor:
        if robot_id:
            if robot_id.upper().startswith("R"):
                return QtGui.QColor("#FF567B")
            if robot_id.upper().startswith("B"):
                return QtGui.QColor("#4EA8FF")
        return QtGui.QColor("#C8A8FF")

    def _robot_for_track(self, track_id: int) -> str | None:
        for target in self._targets:
            if int(target.get("track_id", -1)) == int(track_id):
                return target.get("robot_id")
        return None

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(ANTIALIASING, True)
        painter.setRenderHint(TEXT_ANTIALIASING, True)
        field = self._field_rect()
        widget_rect = QtCore.QRectF(0.0, 0.0, float(self.width()), float(self.height()))

        # 顶部 HUD 信息
        hud_left = _draw_pill(
            painter,
            field.left(),
            4.0,
            "RM FIELD RADAR  ·  LIVE",
            _font(MONO_FONT, 8.5, bold=True),
            QtGui.QColor("#D7C7FF"),
            background=QtGui.QColor(12, 15, 34, 225),
            border=QtGui.QColor(141, 88, 255, 150),
        )
        fps = float(self._stats.get("fps", 0.0))
        located_count = sum(
            1 for target in self._targets if target.get("xy_m") is not None
        )
        hud_right_text = f"LOCATED {located_count:02d}  |  FPS {fps:4.1f}"
        hud_font = _font(MONO_FONT, 8.5)
        metrics = QtGui.QFontMetricsF(hud_font)
        right_width = _text_width(metrics, hud_right_text) + 18.0
        _draw_pill(
            painter,
            max(field.right() - right_width, field.left() + hud_left.width() + 8.0),
            4.0,
            hud_right_text,
            hud_font,
            QtGui.QColor("#9BE8D0") if self._running else QtGui.QColor("#B6A8D9"),
            background=QtGui.QColor(12, 15, 34, 225),
            border=QtGui.QColor(141, 88, 255, 110),
        )

        # 仓库 8×8 地图底图（assets/maps/field.png）
        painter.setBrush(QtGui.QBrush(QtGui.QColor("#060A15")))
        painter.setPen(QtGui.QPen(QtGui.QColor("#8D58FF"), 1.8))
        painter.drawRoundedRect(field, 10.0, 10.0)

        clip_path = QtGui.QPainterPath()
        clip_path.addRoundedRect(field, 10.0, 10.0)
        painter.save()
        painter.setClipPath(clip_path)
        if self._map_pixmap is not None and not self._map_pixmap.isNull():
            scaled = self._map_pixmap.scaled(
                field.size().toSize(),
                KEEP_ASPECT_RATIO,
                SMOOTH_TRANSFORMATION,
            )
            map_x = field.left() + (field.width() - scaled.width()) / 2.0
            map_y = field.top() + (field.height() - scaled.height()) / 2.0
            painter.drawPixmap(
                int(round(map_x)),
                int(round(map_y)),
                scaled,
            )
        else:
            painter.setPen(QtGui.QPen(QtGui.QColor("#FFD38A")))
            painter.setFont(_font(UI_FONT, 11.0, bold=True))
            painter.drawText(
                field,
                ALIGN_CENTER | ALIGN_VCENTER,
                "地图底图未找到：assets/maps/field.png",
            )

        cells_x, cells_y = self._grid_cells

        # 历史轨迹
        for track_id, points in sorted(self._histories.items()):
            if len(points) < 2:
                continue
            robot_id = self._robot_for_track(track_id)
            base_color = self._team_color(robot_id)
            color = QtGui.QColor(base_color)
            color.setAlpha(120)
            pen = QtGui.QPen(color, 2.0)
            pen.setCapStyle(ROUND_CAP)
            pen.setJoinStyle(ROUND_JOIN)
            painter.setPen(pen)
            painter.setBrush(NO_BRUSH)
            polygon = QtGui.QPolygonF(
                [self._world_to_point(point, field) for point in points]
            )
            painter.drawPolyline(polygon)

        # 原始测量点和估计/预测目标
        for target in self._targets:
            raw_xy = target.get("raw_xy_m")
            if raw_xy is not None:
                raw_point = self._world_to_point(raw_xy, field)
                painter.setBrush(NO_BRUSH)
                painter.setPen(QtGui.QPen(QtGui.QColor(255, 216, 102, 185), 1.2))
                painter.drawEllipse(raw_point, 4.0, 4.0)

        for target in self._targets:
            xy_m = target.get("xy_m")
            if xy_m is None:
                continue
            position = self._world_to_point(xy_m, field)
            team_color = self._team_color(target.get("robot_id"))
            predicted = bool(target.get("is_predicted", False))

            glow = QtGui.QColor(team_color)
            glow.setAlpha(48)
            painter.setPen(NO_PEN)
            painter.setBrush(QtGui.QBrush(glow))
            painter.drawEllipse(position, 15.0, 15.0)

            if predicted:
                ring_pen = QtGui.QPen(QtGui.QColor(255, 210, 102, 180), 1.2, DASH_LINE)
                painter.setPen(ring_pen)
                painter.setBrush(NO_BRUSH)
                painter.drawEllipse(position, 12.0, 12.0)
                diamond = QtGui.QPolygonF(
                    [
                        QtCore.QPointF(position.x(), position.y() - 8.0),
                        QtCore.QPointF(position.x() + 8.0, position.y()),
                        QtCore.QPointF(position.x(), position.y() + 8.0),
                        QtCore.QPointF(position.x() - 8.0, position.y()),
                    ]
                )
                painter.setBrush(QtGui.QBrush(team_color))
                painter.setPen(QtGui.QPen(QtGui.QColor("#FFFFFF"), 1.3))
                painter.drawPolygon(diamond)
            else:
                painter.setBrush(QtGui.QBrush(team_color))
                painter.setPen(QtGui.QPen(QtGui.QColor("#FFFFFF"), 1.5))
                painter.drawEllipse(position, 7.0, 7.0)
                painter.setBrush(QtGui.QBrush(QtGui.QColor(255, 255, 255, 150)))
                painter.setPen(NO_PEN)
                painter.drawEllipse(
                    QtCore.QPointF(position.x() - 2.0, position.y() - 2.0),
                    2.0,
                    2.0,
                )

            velocity = target.get("velocity_mps")
            if velocity is not None:
                vx = float(velocity[0])
                vy = float(velocity[1])
                speed = math.hypot(vx, vy)
                if speed > 0.04:
                    end_world = (
                        float(xy_m[0]) + vx * 0.35,
                        float(xy_m[1]) + vy * 0.35,
                    )
                    end_point = self._world_to_point(end_world, field)
                    arrow_pen = QtGui.QPen(QtGui.QColor("#8EE8FF"), 2.1)
                    arrow_pen.setCapStyle(ROUND_CAP)
                    painter.setPen(arrow_pen)
                    painter.setBrush(NO_BRUSH)
                    painter.drawLine(position, end_point)
                    dx = end_point.x() - position.x()
                    dy = end_point.y() - position.y()
                    length = math.hypot(dx, dy)
                    if length > 1e-6:
                        ux, uy = dx / length, dy / length
                        head = 7.0
                        left = QtCore.QPointF(
                            end_point.x() - ux * head - uy * head * 0.55,
                            end_point.y() - uy * head + ux * head * 0.55,
                        )
                        right = QtCore.QPointF(
                            end_point.x() - ux * head + uy * head * 0.55,
                            end_point.y() - uy * head - ux * head * 0.55,
                        )
                        painter.setPen(NO_PEN)
                        painter.setBrush(QtGui.QBrush(QtGui.QColor("#8EE8FF")))
                        painter.drawPolygon(QtGui.QPolygonF([end_point, left, right]))

        painter.restore()

        # 坐标轴刻度与标签
        painter.setFont(self._font_axis)
        painter.setPen(QtGui.QPen(QtGui.QColor("#A69AC7")))
        for index in range(cells_x + 1):
            x = field.left() + index / max(cells_x, 1) * field.width()
            label = f"{index / max(cells_x, 1) * self._width_m:.0f}"
            painter.drawText(
                QtCore.QRectF(x - 16.0, field.bottom() + 8.0, 32.0, 18.0),
                ALIGN_CENTER | ALIGN_VCENTER,
                label,
            )
        for index in range(cells_y + 1):
            y = field.top() + (1.0 - index / max(cells_y, 1)) * field.height()
            label = f"{index / max(cells_y, 1) * self._height_m:.0f}"
            painter.drawText(
                QtCore.QRectF(field.left() - 30.0, y - 9.0, 22.0, 18.0),
                ALIGN_RIGHT | ALIGN_VCENTER,
                label,
            )
        painter.setFont(self._font_small)
        painter.setPen(QtGui.QPen(QtGui.QColor("#8073A8")))
        painter.drawText(
            QtCore.QRectF(field.right() - 46.0, field.bottom() + 26.0, 46.0, 18.0),
            ALIGN_RIGHT | ALIGN_VCENTER,
            "X / m",
        )
        painter.drawText(
            QtCore.QRectF(field.left() - 4.0, field.top() - 23.0, 50.0, 18.0),
            ALIGN_LEFT | ALIGN_VCENTER,
            "Y / m",
        )

        # 目标坐标标签
        label_font = self._font_label
        metrics = QtGui.QFontMetricsF(label_font)
        line_height = metrics.height()
        for target in self._targets:
            xy_m = target.get("xy_m")
            if xy_m is None:
                continue
            position = self._world_to_point(xy_m, field)
            team_color = self._team_color(target.get("robot_id"))
            predicted = bool(target.get("is_predicted", False))
            identity = target.get("robot_id") or "未知"
            track_id = int(target.get("track_id", -1))
            lines: list[tuple[str, QtGui.QColor]] = [
                (
                    f"{identity}  ·  T{track_id}"
                    + ("  ·  预测" if predicted else ""),
                    team_color if not predicted else QtGui.QColor("#FFD166"),
                ),
                (
                    f"({float(xy_m[0]):.2f}, {float(xy_m[1]):.2f}) m",
                    QtGui.QColor("#F0ECFF"),
                ),
            ]
            velocity = target.get("velocity_mps")
            if velocity is not None:
                speed = math.hypot(float(velocity[0]), float(velocity[1]))
                lines.append((f"v {speed:.2f} m/s", QtGui.QColor("#9E92C5")))
            label_width = max(_text_width(metrics, text) for text, _ in lines) + 16.0
            label_height = line_height * len(lines) + 10.0

            if track_id % 2 == 0:
                lx = position.x() + 14.0
                ly = position.y() - label_height - 8.0
            else:
                lx = position.x() - label_width - 14.0
                ly = position.y() + 10.0
            lx = min(max(lx, field.left() + 4.0), field.right() - label_width - 4.0)
            ly = min(max(ly, field.top() + 4.0), field.bottom() - label_height - 4.0)
            label_rect = QtCore.QRectF(lx, ly, label_width, label_height)
            painter.setBrush(QtGui.QBrush(QtGui.QColor(7, 10, 22, 224)))
            border_color = QtGui.QColor(team_color)
            border_color.setAlpha(170)
            painter.setPen(QtGui.QPen(border_color, 1.2))
            painter.drawRoundedRect(label_rect, 7.0, 7.0)
            painter.setFont(label_font)
            for line_index, (text, color) in enumerate(lines):
                painter.setPen(QtGui.QPen(color))
                painter.drawText(
                    QtCore.QRectF(
                        lx + 8.0,
                        ly + 5.0 + line_index * line_height,
                        label_width - 12.0,
                        line_height,
                    ),
                    ALIGN_LEFT | ALIGN_VCENTER,
                    text,
                )

        # 真实相机 / 标定状态提示
        homography_valid = bool(self._stats.get("homography_valid", False))
        detector_ready = bool(self._stats.get("detector_ready", False))
        primary_text: str | None = None
        secondary_text = ""
        accent = QtGui.QColor("#D6C8FF")
        if not self._running:
            primary_text = "相机未启动"
            secondary_text = "点击左下角“开始运行”连接真实相机"
        elif not homography_valid:
            if self._stats.get("intrinsics_valid") is False:
                primary_text = "相机内参未就绪"
                secondary_text = "请先完成 config/camera_intrinsics.yaml 标定"
                accent = QtGui.QColor("#FFD38A")
            elif self._stats.get("frame_size_ok") is False:
                primary_text = "相机分辨率与内参不一致"
                secondary_text = "请将相机输出调整到标定尺寸，或重新完成内参标定"
                accent = QtGui.QColor("#FFD38A")
            else:
                primary_text = "场地单应性 H 未标定"
                secondary_text = (
                    f"已跟踪 {len(self._targets)} 个目标；完成 config/homography.yaml 后显示世界坐标"
                    if self._targets
                    else "地图底图已加载；完成选点与独立验证后叠加车辆坐标"
                )
                accent = QtGui.QColor("#FFD38A")
        elif located_count == 0:
            if not detector_ready:
                primary_text = "检测器未就绪"
                secondary_text = "当前仅显示真实相机画面，地图坐标等待检测器"
                accent = QtGui.QColor("#FFD38A")
            else:
                primary_text = "等待目标"
                secondary_text = "真实相机运行中，等待车辆进入视野"

        if primary_text is not None:
            primary_font = _font(UI_FONT, 14.0, bold=True)
            secondary_font = _font(UI_FONT, 9.5)
            metrics_primary = QtGui.QFontMetricsF(primary_font)
            metrics_secondary = QtGui.QFontMetricsF(secondary_font)
            box_width = min(
                field.width() - 36.0,
                max(
                    _text_width(metrics_primary, primary_text),
                    _text_width(metrics_secondary, secondary_text),
                )
                + 38.0,
            )
            box_height = metrics_primary.height() + metrics_secondary.height() + 30.0
            box_rect = QtCore.QRectF(
                field.center().x() - box_width / 2.0,
                field.center().y() - box_height / 2.0,
                box_width,
                box_height,
            )
            painter.setBrush(QtGui.QBrush(QtGui.QColor(7, 10, 22, 218)))
            border_color = QtGui.QColor(accent)
            border_color.setAlpha(170)
            painter.setPen(QtGui.QPen(border_color, 1.3))
            painter.drawRoundedRect(box_rect, 10.0, 10.0)
            painter.setFont(primary_font)
            painter.setPen(QtGui.QPen(accent))
            painter.drawText(
                QtCore.QRectF(
                    box_rect.left() + 12.0,
                    box_rect.top() + 8.0,
                    box_rect.width() - 24.0,
                    metrics_primary.height(),
                ),
                ALIGN_CENTER | ALIGN_VCENTER,
                primary_text,
            )
            painter.setFont(secondary_font)
            painter.setPen(QtGui.QPen(QtGui.QColor("#A99ED0")))
            painter.drawText(
                QtCore.QRectF(
                    box_rect.left() + 12.0,
                    box_rect.top() + metrics_primary.height() + 12.0,
                    box_rect.width() - 24.0,
                    metrics_secondary.height(),
                ),
                ALIGN_CENTER | ALIGN_VCENTER,
                secondary_text,
            )

        # 底部图例
        legend_y = min(float(self.height()) - 20.0, field.bottom() + 30.0)
        painter.setFont(self._font_small)
        painter.setPen(QtGui.QPen(QtGui.QColor("#9185B8")))
        painter.drawText(
            QtCore.QRectF(field.left(), legend_y - 9.0, field.width() - 70.0, 18.0),
            ALIGN_LEFT | ALIGN_VCENTER,
            "● 实测/估计   ◇ 预测   — 历史轨迹   ○ 原始测量",
        )
        painter.setFont(self._font_title)
        painter.setPen(QtGui.QPen(QtGui.QColor("#9F8ECA")))
        painter.drawText(
            QtCore.QRectF(widget_rect.right() - 140.0, 2.0, 130.0, 24.0),
            ALIGN_RIGHT | ALIGN_VCENTER,
            self._status_text,
        )
        painter.end()


class CameraWidget(QtWidgets.QWidget):
    """右上角相机实时画面显示区。"""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(360, 240)
        self.setSizePolicy(SIZE_EXPANDING, SIZE_EXPANDING)
        self._pixmap: QtGui.QPixmap | None = None
        self._stats: dict[str, Any] = {}
        self._status_text = "待机"
        self._running = False

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(660, 390)

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(360, 240)

    def set_frame(self, image_bgr: np.ndarray, stats: Mapping[str, Any]) -> None:
        self._pixmap = QtGui.QPixmap.fromImage(bgr_to_qimage(image_bgr))
        self._stats = dict(stats)
        self.update()

    def clear_frame(self) -> None:
        self._pixmap = None
        self._stats = {}
        self.update()

    def set_status(self, status_text: str, running: bool) -> None:
        self._status_text = str(status_text)
        self._running = bool(running)
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(ANTIALIASING, True)
        painter.setRenderHint(TEXT_ANTIALIASING, True)
        content = QtCore.QRectF(2.0, 2.0, float(self.width()) - 4.0, float(self.height()) - 4.0)
        gradient = QtGui.QLinearGradient(content.topLeft(), content.bottomRight())
        gradient.setColorAt(0.0, QtGui.QColor("#050913"))
        gradient.setColorAt(1.0, QtGui.QColor("#120E25"))
        painter.setBrush(QtGui.QBrush(gradient))
        painter.setPen(QtGui.QPen(QtGui.QColor("#4D3688"), 1.2))
        painter.drawRoundedRect(content, 10.0, 10.0)

        clip_path = QtGui.QPainterPath()
        clip_path.addRoundedRect(content.adjusted(1.0, 1.0, -1.0, -1.0), 9.0, 9.0)
        painter.save()
        painter.setClipPath(clip_path)

        if self._pixmap is not None and not self._pixmap.isNull():
            scaled = self._pixmap.scaled(
                content.size().toSize(),
                KEEP_ASPECT_RATIO,
                SMOOTH_TRANSFORMATION,
            )
            x = content.left() + (content.width() - scaled.width()) / 2.0
            y = content.top() + (content.height() - scaled.height()) / 2.0
            painter.drawPixmap(int(round(x)), int(round(y)), scaled)
        else:
            painter.setPen(
                QtGui.QPen(QtGui.QColor(142, 101, 226, 120), 1.4, DASH_LINE)
            )
            painter.setBrush(NO_BRUSH)
            painter.drawRoundedRect(content.adjusted(28.0, 28.0, -28.0, -28.0), 12.0, 12.0)
            painter.setPen(QtGui.QPen(QtGui.QColor("#CDBFFF")))
            painter.setFont(_font(UI_FONT, 14.0, bold=True))
            painter.drawText(
                content,
                ALIGN_CENTER | ALIGN_VCENTER,
                "相机画面未启动",
            )
            painter.setPen(QtGui.QPen(QtGui.QColor("#8C7FB3")))
            painter.setFont(_font(UI_FONT, 9.5))
            painter.drawText(
                QtCore.QRectF(
                    content.left(),
                    content.center().y() + 24.0,
                    content.width(),
                    24.0,
                ),
                ALIGN_CENTER | ALIGN_VCENTER,
                "点击“开始运行”连接真实相机画面",
            )
        painter.restore()

        # 画面 HUD
        hud_font = _font(MONO_FONT, 8.5, bold=True)
        _draw_pill(
            painter,
            content.left() + 12.0,
            content.top() + 12.0,
            "CAM-01",
            hud_font,
            QtGui.QColor("#D7C7FF"),
            background=QtGui.QColor(6, 9, 20, 205),
            border=QtGui.QColor(143, 91, 255, 125),
        )
        status_color = QtGui.QColor("#8CF3C9") if self._running else QtGui.QColor("#C4B7E8")
        status_text = f"● {self._status_text}"
        status_metrics = QtGui.QFontMetricsF(hud_font)
        status_width = _text_width(status_metrics, status_text) + 18.0
        _draw_pill(
            painter,
            content.right() - status_width - 12.0,
            content.top() + 12.0,
            status_text,
            hud_font,
            status_color,
            background=QtGui.QColor(6, 9, 20, 205),
            border=QtGui.QColor(143, 91, 255, 125),
        )
        image_size = self._stats.get("image_size", [1280, 1024])
        width = image_size[0] if isinstance(image_size, Sequence) and len(image_size) >= 2 else 1280
        height = image_size[1] if isinstance(image_size, Sequence) and len(image_size) >= 2 else 1024
        source_label = str(
            self._stats.get("source") or f"LIVE CAMERA · {width}×{height}"
        )
        _draw_pill(
            painter,
            content.left() + 12.0,
            content.bottom() - 36.0,
            source_label,
            _font(MONO_FONT, 8.0),
            QtGui.QColor("#B9ADD9"),
            background=QtGui.QColor(6, 9, 20, 200),
            border=QtGui.QColor(143, 91, 255, 90),
            padding_x=8.0,
            padding_y=3.5,
        )
        frame_id = int(self._stats.get("frame_id", 0))
        fps = float(self._stats.get("fps", 0.0))
        frame_text = f"FRAME {frame_id:04d}  ·  {fps:4.1f} FPS"
        frame_font = _font(MONO_FONT, 8.0)
        frame_width = _text_width(QtGui.QFontMetricsF(frame_font), frame_text) + 16.0
        _draw_pill(
            painter,
            content.right() - frame_width - 12.0,
            content.bottom() - 36.0,
            frame_text,
            frame_font,
            QtGui.QColor("#CFC5EB"),
            background=QtGui.QColor(6, 9, 20, 200),
            border=QtGui.QColor(143, 91, 255, 90),
            padding_x=8.0,
            padding_y=3.5,
        )
        painter.end()


class _CalibrationCanvas(QtWidgets.QWidget):
    """支持缩放/平移的标定图像画布，点击位置转换为原始图像像素。"""

    point_selected = Signal(float, float)

    def __init__(
        self,
        image: np.ndarray | QtGui.QPixmap,
        *,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if isinstance(image, QtGui.QPixmap):
            pixmap = image
        else:
            array = np.asarray(image)
            if array.ndim not in (2, 3):
                raise ValueError("标定画面必须是图像数组")
            pixmap = QtGui.QPixmap.fromImage(bgr_to_qimage(array))
        if pixmap.isNull() or pixmap.width() <= 0 or pixmap.height() <= 0:
            raise ValueError("无法加载标定画面")
        self._pixmap = pixmap
        self._image_size = (pixmap.width(), pixmap.height())
        self._zoom = 1.0
        self._pan = QtCore.QPointF(0.0, 0.0)
        self._markers: list[dict[str, Any]] = []
        self._drag_origin: QtCore.QPointF | None = None
        self._drag_start_pan = QtCore.QPointF(0.0, 0.0)
        self.setMinimumSize(360, 300)
        self.setSizePolicy(SIZE_EXPANDING, SIZE_EXPANDING)
        self.setCursor(CROSS_CURSOR)
        self.setMouseTracking(True)
        self.setContextMenuPolicy(_enum(Qt, "ContextMenuPolicy", "NoContextMenu"))

    def set_markers(self, markers: Sequence[Mapping[str, Any]]) -> None:
        self._markers = [
            {
                "point": (
                    float(marker["point"][0]),
                    float(marker["point"][1]),
                ),
                "label": str(marker.get("label", "")),
                "color": QtGui.QColor(marker.get("color", "#8CF3C9")),
            }
            for marker in markers
        ]
        self.update()

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._pan = QtCore.QPointF(0.0, 0.0)
        self.update()

    def _transform(self) -> tuple[float, QtCore.QPointF]:
        width = max(float(self.width()), 1.0)
        height = max(float(self.height()), 1.0)
        image_width, image_height = self._image_size
        base_scale = min(width / image_width, height / image_height)
        scale = base_scale * self._zoom
        origin = QtCore.QPointF(
            (width - image_width * scale) / 2.0 + self._pan.x(),
            (height - image_height * scale) / 2.0 + self._pan.y(),
        )
        return scale, origin

    def _clamp_pan(self) -> None:
        width = max(float(self.width()), 1.0)
        height = max(float(self.height()), 1.0)
        image_width, image_height = self._image_size
        scale = min(width / image_width, height / image_height) * self._zoom
        max_x = max(0.0, (image_width * scale - width) / 2.0)
        max_y = max(0.0, (image_height * scale - height) / 2.0)
        self._pan = QtCore.QPointF(
            min(max(self._pan.x(), -max_x), max_x),
            min(max(self._pan.y(), -max_y), max_y),
        )

    def widget_to_image(
        self,
        position: QtCore.QPointF,
    ) -> tuple[float, float] | None:
        scale, origin = self._transform()
        if scale <= 0.0:
            return None
        image_x = (position.x() - origin.x()) / scale
        image_y = (position.y() - origin.y()) / scale
        image_width, image_height = self._image_size
        if not (0.0 <= image_x < image_width and 0.0 <= image_y < image_height):
            return None
        return float(image_x), float(image_y)

    def image_to_widget(self, point: Sequence[float]) -> QtCore.QPointF:
        scale, origin = self._transform()
        return QtCore.QPointF(
            origin.x() + float(point[0]) * scale,
            origin.y() + float(point[1]) * scale,
        )

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(ANTIALIASING, True)
        painter.setRenderHint(TEXT_ANTIALIASING, True)
        painter.setRenderHint(SMOOTH_PIXMAP_TRANSFORM, True)
        rect = QtCore.QRectF(
            1.0,
            1.0,
            max(float(self.width()) - 2.0, 1.0),
            max(float(self.height()) - 2.0, 1.0),
        )
        painter.setBrush(QtGui.QBrush(QtGui.QColor("#060A15")))
        painter.setPen(QtGui.QPen(QtGui.QColor("#5D43A0"), 1.4))
        painter.drawRoundedRect(rect, 10.0, 10.0)
        clip = QtGui.QPainterPath()
        clip.addRoundedRect(rect.adjusted(1.0, 1.0, -1.0, -1.0), 9.0, 9.0)
        painter.save()
        painter.setClipPath(clip)

        scale, origin = self._transform()
        image_width, image_height = self._image_size
        target = QtCore.QRectF(
            origin.x(),
            origin.y(),
            image_width * scale,
            image_height * scale,
        )
        painter.drawPixmap(target, self._pixmap, QtCore.QRectF(self._pixmap.rect()))

        font = _font(MONO_FONT, 9.0, bold=True)
        for marker in self._markers:
            point = self.image_to_widget(marker["point"])
            color = QtGui.QColor(marker["color"])
            glow = QtGui.QColor(color)
            glow.setAlpha(58)
            painter.setPen(NO_PEN)
            painter.setBrush(QtGui.QBrush(glow))
            painter.drawEllipse(point, 15.0, 15.0)
            cross = QtGui.QColor(color)
            cross.setAlpha(165)
            painter.setPen(QtGui.QPen(cross, 1.2))
            painter.drawLine(
                QtCore.QPointF(point.x() - 17.0, point.y()),
                QtCore.QPointF(point.x() + 17.0, point.y()),
            )
            painter.drawLine(
                QtCore.QPointF(point.x(), point.y() - 17.0),
                QtCore.QPointF(point.x(), point.y() + 17.0),
            )
            painter.setPen(QtGui.QPen(color, 2.2))
            painter.setBrush(QtGui.QBrush(QtGui.QColor(7, 10, 22, 232)))
            painter.drawEllipse(point, 10.5, 10.5)
            painter.setFont(font)
            painter.setPen(QtGui.QPen(QtGui.QColor("#FFFFFF")))
            painter.drawText(
                QtCore.QRectF(point.x() - 10.0, point.y() - 10.0, 20.0, 20.0),
                ALIGN_CENTER | ALIGN_VCENTER,
                marker["label"],
            )

        painter.restore()
        painter.end()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        position = _event_pos(event)
        if event.button() == LEFT_BUTTON:
            point = self.widget_to_image(position)
            if point is not None:
                self.point_selected.emit(point[0], point[1])
            event.accept()
            return
        if event.button() == RIGHT_BUTTON:
            self._drag_origin = position
            self._drag_start_pan = QtCore.QPointF(self._pan)
            self.setCursor(CLOSED_HAND_CURSOR)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        if self._drag_origin is not None and not bool(
            event.buttons() & RIGHT_BUTTON
        ):
            self._drag_origin = None
            self.setCursor(CROSS_CURSOR)
        if (
            self._drag_origin is not None
            and bool(event.buttons() & RIGHT_BUTTON)
        ):
            position = _event_pos(event)
            delta = position - self._drag_origin
            self._pan = self._drag_start_pan + delta
            self._clamp_pan()
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        if event.button() == RIGHT_BUTTON and self._drag_origin is not None:
            self._drag_origin = None
            self.setCursor(CROSS_CURSOR)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:  # noqa: N802
        angle = event.angleDelta().y()
        if angle == 0:
            event.ignore()
            return
        position = _event_pos(event)
        old_scale, old_origin = self._transform()
        source_x = (position.x() - old_origin.x()) / old_scale
        source_y = (position.y() - old_origin.y()) / old_scale
        factor = 1.18 if angle > 0 else 1.0 / 1.18
        new_zoom = min(max(self._zoom * factor, 1.0), 10.0)
        width = max(float(self.width()), 1.0)
        height = max(float(self.height()), 1.0)
        image_width, image_height = self._image_size
        new_scale = min(width / image_width, height / image_height) * new_zoom
        desired_origin = QtCore.QPointF(
            position.x() - source_x * new_scale,
            position.y() - source_y * new_scale,
        )
        self._zoom = new_zoom
        self._pan = QtCore.QPointF(
            desired_origin.x() - (width - image_width * new_scale) / 2.0,
            desired_origin.y() - (height - image_height * new_scale) / 2.0,
        )
        self._clamp_pan()
        self.update()
        event.accept()


class ExtrinsicCalibrationDialog(QtWidgets.QDialog):
    """控制台四点外参标定：四组相机像素 ↔ 场地米制坐标。"""

    REQUIRED_POINTS = 4
    calibration_requested = Signal(object)

    def __init__(
        self,
        camera_image: np.ndarray,
        map_image: np.ndarray | QtGui.QPixmap,
        *,
        width_m: float,
        height_m: float,
        geometry_id: str,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._width_m = float(width_m)
        self._height_m = float(height_m)
        self._geometry_id = str(geometry_id)
        array = np.asarray(camera_image)
        if array.ndim not in (2, 3):
            raise ValueError("相机标定画面无效")
        self._image_size = (int(array.shape[1]), int(array.shape[0]))
        self._pairs: list[dict[str, list[float]]] = []
        self._pending_image: tuple[float, float] | None = None
        self._preview_homography: Homography | None = None
        self._preview_mapping: dict[str, Any] | None = None
        self._error_text = ""
        self._row_labels: list[tuple[QtWidgets.QLabel, QtWidgets.QLabel, QtWidgets.QLabel]] = []

        self.setObjectName("CalibrationDialog")
        self.setWindowTitle("MiniRadar · 四点外参标定")
        self.setModal(True)
        self.resize(1280, 820)
        self.setMinimumSize(980, 650)
        self._build_ui(camera_image, map_image)
        self._update_view()

    def _build_ui(
        self,
        camera_image: np.ndarray,
        map_image: np.ndarray | QtGui.QPixmap,
    ) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        header = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("四点外参标定 · EXTRINSIC CALIBRATION")
        title.setObjectName("PanelTitle")
        subtitle = QtWidgets.QLabel("相机像素 → 场地世界坐标（米，原点左下）")
        subtitle.setObjectName("PanelMeta")
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(subtitle)
        layout.addLayout(header)

        self._banner = QtWidgets.QLabel()
        self._banner.setObjectName("CalibrationBanner")
        self._banner.setWordWrap(True)
        layout.addWidget(self._banner)

        views = QtWidgets.QHBoxLayout()
        views.setSpacing(12)

        camera_box = QtWidgets.QVBoxLayout()
        camera_box.setSpacing(5)
        camera_title = QtWidgets.QLabel("相机画面 · 冻结帧（去畸变后）")
        camera_title.setObjectName("CalibrationViewTitle")
        camera_box.addWidget(camera_title)
        self.camera_canvas = _CalibrationCanvas(camera_image)
        camera_box.addWidget(self.camera_canvas, 1)
        camera_hint = QtWidgets.QLabel(
            "先点击清晰的地面参照点 · 滚轮缩放 · 右键拖动平移"
        )
        camera_hint.setObjectName("CalibrationViewHint")
        camera_box.addWidget(camera_hint)
        views.addLayout(camera_box, 1)

        map_box = QtWidgets.QVBoxLayout()
        map_box.setSpacing(5)
        map_title = QtWidgets.QLabel(
            f"场地地图 · {self._width_m:g} m × {self._height_m:g} m"
        )
        map_title.setObjectName("CalibrationViewTitle")
        map_box.addWidget(map_title)
        self.map_canvas = _CalibrationCanvas(map_image)
        map_box.addWidget(self.map_canvas, 1)
        map_hint = QtWidgets.QLabel(
            "再点击地图同一位置，共需 4 组 · 滚轮缩放 · 右键拖动平移"
        )
        map_hint.setObjectName("CalibrationViewHint")
        map_box.addWidget(map_hint)
        views.addLayout(map_box, 1)
        layout.addLayout(views, 1)

        table = QtWidgets.QFrame()
        table.setObjectName("CalibrationTable")
        table_layout = QtWidgets.QVBoxLayout(table)
        table_layout.setContentsMargins(12, 10, 12, 10)
        table_layout.setSpacing(5)
        for index in range(self.REQUIRED_POINTS):
            row = QtWidgets.QFrame()
            row.setObjectName("CalibrationRow")
            row_layout = QtWidgets.QHBoxLayout(row)
            row_layout.setContentsMargins(9, 5, 9, 5)
            row_layout.setSpacing(12)
            index_label = QtWidgets.QLabel(f"0{index + 1}")
            index_label.setObjectName("CalibrationIndex")
            index_label.setFixedWidth(30)
            image_label = QtWidgets.QLabel("待选择")
            world_label = QtWidgets.QLabel("待匹配")
            status_label = QtWidgets.QLabel("未选择")
            image_label.setObjectName("CalibrationValue")
            world_label.setObjectName("CalibrationValue")
            status_label.setObjectName("CalibrationState")
            row_layout.addWidget(index_label)
            row_layout.addWidget(image_label, 1)
            row_layout.addWidget(world_label, 1)
            row_layout.addWidget(status_label, 0)
            table_layout.addWidget(row)
            self._row_labels.append((image_label, world_label, status_label))
        layout.addWidget(table)

        self._fit_label = QtWidgets.QLabel()
        self._fit_label.setObjectName("CalibrationStatus")
        self._fit_label.setWordWrap(True)
        layout.addWidget(self._fit_label)

        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(10)
        self.btn_undo = QtWidgets.QPushButton("撤销上一点")
        self.btn_clear = QtWidgets.QPushButton("清空四点")
        self.btn_undo.setObjectName("SecondaryButton")
        self.btn_clear.setObjectName("SecondaryButton")
        self.btn_cancel = QtWidgets.QPushButton("取消")
        self.btn_cancel.setObjectName("SecondaryButton")
        self.btn_save = QtWidgets.QPushButton("保存并启用")
        self.btn_save.setObjectName("PrimaryButton")
        for button in (
            self.btn_undo,
            self.btn_clear,
            self.btn_cancel,
            self.btn_save,
        ):
            button.setCursor(POINTING_HAND_CURSOR)
            button.setMinimumHeight(38)
            button.setMinimumWidth(108)
        buttons.addWidget(self.btn_undo)
        buttons.addWidget(self.btn_clear)
        buttons.addStretch(1)
        buttons.addWidget(self.btn_cancel)
        buttons.addWidget(self.btn_save)
        layout.addLayout(buttons)

        self.camera_canvas.point_selected.connect(self._on_camera_point)
        self.map_canvas.point_selected.connect(self._on_map_point)
        self.btn_undo.clicked.connect(self.undo)
        self.btn_clear.clicked.connect(self.clear_points)
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_save.clicked.connect(self._request_save)

    def correspondences(self) -> list[dict[str, list[float]]]:
        return [
            {
                "image_px": list(pair["image_px"]),
                "world_xy_m": list(pair["world_xy_m"]),
            }
            for pair in self._pairs
        ]

    def show_error(self, message: str) -> None:
        self._error_text = str(message)
        self._update_view()

    def _on_camera_point(self, image_x: float, image_y: float) -> None:
        if len(self._pairs) >= self.REQUIRED_POINTS:
            return
        self._error_text = ""
        self._pending_image = (float(image_x), float(image_y))
        self._update_view()

    def _on_map_point(self, map_x: float, map_y: float) -> None:
        if len(self._pairs) >= self.REQUIRED_POINTS:
            return
        if self._pending_image is None:
            self.show_error("请先在左侧相机画面点击一个地面参照点")
            return
        map_width, map_height = self.map_canvas._image_size
        try:
            world_x, world_y = map_pixel_to_world(
                (map_x, map_y),
                map_width,
                map_height,
                self._width_m,
                self._height_m,
            )
        except Exception as error:
            self.show_error(f"地图坐标换算失败：{error}")
            return
        world_x = min(max(float(world_x), 0.0), self._width_m)
        world_y = min(max(float(world_y), 0.0), self._height_m)
        self._pairs.append(
            {
                "image_px": [
                    float(self._pending_image[0]),
                    float(self._pending_image[1]),
                ],
                "world_xy_m": [world_x, world_y],
            }
        )
        self._pending_image = None
        self._error_text = ""
        self._update_view()

    def undo(self) -> None:
        self._error_text = ""
        if self._pending_image is not None:
            self._pending_image = None
        elif self._pairs:
            self._pairs.pop()
        self._update_view()

    def clear_points(self) -> None:
        self._pairs.clear()
        self._pending_image = None
        self._error_text = ""
        self._update_view()

    def _request_save(self) -> None:
        if self._preview_homography is None or len(self._pairs) != self.REQUIRED_POINTS:
            self.show_error("请先完成 4 组非退化的对应点选择")
            return
        self._error_text = ""
        self.calibration_requested.emit(self.correspondences())

    def _update_view(self) -> None:
        camera_markers: list[dict[str, Any]] = []
        map_markers: list[dict[str, Any]] = []
        map_width, map_height = self.map_canvas._image_size
        for index, pair in enumerate(self._pairs, start=1):
            camera_markers.append(
                {
                    "point": pair["image_px"],
                    "label": str(index),
                    "color": "#8CF3C9",
                }
            )
            map_point = world_to_map_pixel(
                pair["world_xy_m"],
                map_width,
                map_height,
                self._width_m,
                self._height_m,
            )
            map_markers.append(
                {
                    "point": map_point,
                    "label": str(index),
                    "color": "#8CF3C9",
                }
            )
        if self._pending_image is not None:
            camera_markers.append(
                {
                    "point": self._pending_image,
                    "label": "?",
                    "color": "#FFD38A",
                }
            )
        self.camera_canvas.set_markers(camera_markers)
        self.map_canvas.set_markers(map_markers)

        for index, (image_label, world_label, status_label) in enumerate(
            self._row_labels
        ):
            if index < len(self._pairs):
                pair = self._pairs[index]
                image_label.setText(
                    f"({pair['image_px'][0]:.1f}, {pair['image_px'][1]:.1f}) px"
                )
                world_label.setText(
                    f"({pair['world_xy_m'][0]:.3f}, "
                    f"{pair['world_xy_m'][1]:.3f}) m"
                )
                status_label.setText("已配对")
                status_label.setStyleSheet("color: #8CF3C9;")
            elif index == len(self._pairs) and self._pending_image is not None:
                image_label.setText(
                    f"({self._pending_image[0]:.1f}, "
                    f"{self._pending_image[1]:.1f}) px"
                )
                world_label.setText("等待地图点击")
                status_label.setText("待配对")
                status_label.setStyleSheet("color: #FFD38A;")
            else:
                image_label.setText("待选择")
                world_label.setText("待匹配")
                status_label.setText("未选择")
                status_label.setStyleSheet("color: #8A7DB4;")

        self._preview_homography = None
        self._preview_mapping = None
        if len(self._pairs) == self.REQUIRED_POINTS and self._pending_image is None:
            try:
                homography, mapping = build_field_four_point_homography(
                    self._pairs,
                    geometry_id=self._geometry_id,
                    image_size=self._image_size,
                    map_size=(self._width_m, self._height_m),
                )
                self._preview_homography = homography
                self._preview_mapping = mapping
            except HomographyError as error:
                self._error_text = f"四点拟合失败：{error}"

        next_index = min(len(self._pairs) + 1, self.REQUIRED_POINTS)
        if self._pending_image is not None:
            self._banner.setText(
                f"已选相机点 ({self._pending_image[0]:.1f}, "
                f"{self._pending_image[1]:.1f}) px。请在右侧地图点击对应位置，"
                f"完成第 {next_index}/{self.REQUIRED_POINTS} 组配对。"
            )
        elif len(self._pairs) < self.REQUIRED_POINTS:
            self._banner.setText(
                f"请在左侧相机画面选择第 {next_index}/{self.REQUIRED_POINTS} 个"
                "地面参照点，再在右侧地图点击同一位置。建议四点尽量分散并覆盖场地区域。"
            )
        else:
            self._banner.setText(
                "4 组对应点已选齐。保存后会写入 homography.yaml 并立即热加载为当前外参。"
            )

        if self._error_text:
            self._fit_label.setText(self._error_text)
            self._fit_label.setStyleSheet("color: #FF8FA8;")
        elif self._preview_mapping is not None:
            residual = float(
                self._preview_mapping.get("fit_residual_max_m", 0.0)
            )
            self._fit_label.setText(
                f"四点拟合通过 · 拟合残差 {residual:.6f} m（仅拟合误差，"
                "不是独立验证精度；现场建议用未参与选点的地面点复核）。"
            )
            self._fit_label.setStyleSheet("color: #8CF3C9;")
        elif len(self._pairs) == self.REQUIRED_POINTS:
            self._fit_label.setText("四点几何关系无效，请调整点位。")
            self._fit_label.setStyleSheet("color: #FFD38A;")
        else:
            self._fit_label.setText(
                "需要恰好 4 组对应点：每组先在相机画面点击，再在场地地图点击对应位置。"
            )
            self._fit_label.setStyleSheet("color: #A99ED0;")

        has_selection = bool(self._pairs) or self._pending_image is not None
        self.btn_undo.setEnabled(has_selection)
        self.btn_clear.setEnabled(has_selection)
        self.btn_save.setEnabled(self._preview_homography is not None)


class Panel(QtWidgets.QFrame):
    """统一紫色边框的面板容器。"""

    def __init__(
        self,
        title: str,
        right_text: str = "",
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("Panel")
        self.setAttribute(WA_STYLED_BACKGROUND, True)
        self._root_layout = QtWidgets.QVBoxLayout(self)
        self._root_layout.setContentsMargins(16, 13, 16, 14)
        self._root_layout.setSpacing(10)

        header = QtWidgets.QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)
        title_label = QtWidgets.QLabel(title)
        title_label.setObjectName("PanelTitle")
        self.meta_label = QtWidgets.QLabel(right_text)
        self.meta_label.setObjectName("PanelMeta")
        self.meta_label.setAlignment(ALIGN_RIGHT | ALIGN_VCENTER)
        header.addWidget(title_label)
        header.addStretch(1)
        header.addWidget(self.meta_label)
        self._root_layout.addLayout(header)

        self.body_layout = QtWidgets.QVBoxLayout()
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(8)
        self._root_layout.addLayout(self.body_layout, 1)

    def set_meta(self, text: str) -> None:
        self.meta_label.setText(text)


class RadarWorkerThread(QtCore.QThread):
    """在后台线程中打开真实相机并持续读取帧。"""

    frame_ready = Signal(object)
    event_ready = Signal(object)
    error_occurred = Signal(str)

    def __init__(
        self,
        engine_factory: Callable[[], Any],
        *,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._engine_factory = engine_factory
        self._engine: Any = None
        self._resume_event = threading.Event()
        self._resume_event.set()
        self._stop_event = threading.Event()

    def pause(self) -> None:
        self._resume_event.clear()

    def resume(self) -> None:
        self._resume_event.set()

    def stop(self) -> None:
        self._stop_event.set()
        self._resume_event.set()

    def calibrate_homography(
        self,
        correspondences: list[dict[str, list[float]]],
    ) -> tuple[Homography, Path]:
        engine = self._engine
        if engine is None:
            raise RuntimeError("相机引擎尚未初始化完成")
        calibrate = getattr(engine, "calibrate_homography", None)
        if not callable(calibrate):
            raise RuntimeError("当前相机引擎不支持外参标定")
        return calibrate(correspondences)

    def run(self) -> None:  # noqa: D401
        engine = None
        try:
            try:
                engine = self._engine_factory()
                self._engine = engine
                engine.open()
            except Exception as error:
                self.error_occurred.emit(f"真实相机启动失败：{error}")
                return
            for event in getattr(engine, "startup_events", ()):
                self.event_ready.emit(event)

            pace_fps = getattr(engine, "pace_fps", None)
            interval = 1.0 / float(pace_fps) if pace_fps else None
            last_frame_perf: float | None = None
            fps_ema = 0.0
            while not self._stop_event.is_set():
                if not self._resume_event.wait(0.05):
                    continue
                if self._stop_event.is_set():
                    break
                started = time.perf_counter()
                try:
                    frame = engine.step()
                except Exception as error:
                    self.error_occurred.emit(f"实时采集失败：{error}")
                    break
                now = time.perf_counter()
                if last_frame_perf is not None:
                    delta = now - last_frame_perf
                    if 0.001 < delta < 2.0:
                        instant = 1.0 / delta
                        fps_ema = (
                            instant
                            if fps_ema <= 0.0
                            else 0.88 * fps_ema + 0.12 * instant
                        )
                last_frame_perf = now
                if fps_ema > 0.0:
                    frame.stats["fps"] = float(fps_ema)
                self.frame_ready.emit(frame)
                if interval is not None:
                    elapsed = time.perf_counter() - started
                    delay = interval - elapsed
                    if delay > 0.0:
                        self._stop_event.wait(delay)
        finally:
            if engine is not None:
                try:
                    engine.close()
                except Exception:
                    pass


STYLE_SHEET = f"""
QMainWindow {{
    background-color: #070912;
}}
QWidget#Root {{
    background-color: #070912;
    color: #E9E4FA;
    font-family: "{UI_FONT[0]}", "{UI_FONT[1]}", "{UI_FONT[2]}", sans-serif;
}}
QFrame#Panel {{
    background-color: #0B0F1E;
    border: 2px solid #8D58FF;
    border-radius: 16px;
}}
QLabel#PanelTitle {{
    color: #D8C9FF;
    font-size: 16px;
    font-weight: 700;
    background: transparent;
    border: none;
}}
QLabel#PanelMeta {{
    color: #A798CC;
    font-size: 12px;
    font-family: "{MONO_FONT[0]}", "{MONO_FONT[1]}", monospace;
    background: transparent;
    border: none;
    padding: 2px 7px;
}}
QPushButton#ControlButton {{
    background-color: #FFFFFF;
    color: #7137E8;
    border: 2px solid #BDA6FF;
    border-radius: 12px;
    padding: 8px 12px;
    font-size: 14px;
    font-weight: 700;
    min-height: 24px;
}}
QPushButton#ControlButton:hover {{
    background-color: #F4EEFF;
    border-color: #8D58FF;
}}
QPushButton#ControlButton:pressed {{
    background-color: #E8DBFF;
}}
QPushButton#ControlButton:disabled {{
    background-color: #F2EFFA;
    color: #AA9CD0;
    border-color: #D8CDF0;
}}
QLabel#StatusLine {{
    color: #A99BD0;
    font-family: "{MONO_FONT[0]}", "{MONO_FONT[1]}", monospace;
    font-size: 12px;
    background: transparent;
    border: none;
    padding-top: 1px;
}}
QTextEdit#LogView {{
    background-color: #070A13;
    color: #DDD7F7;
    border: 1px solid #4B347F;
    border-radius: 10px;
    padding: 8px;
    font-family: "{MONO_FONT[0]}", "{MONO_FONT[1]}", monospace;
    font-size: 12px;
    selection-background-color: #5A3DA6;
    selection-color: #FFFFFF;
}}
QScrollBar:vertical {{
    background: #0B0F1E;
    width: 10px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: #5B3A9A;
    min-height: 24px;
    border-radius: 5px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
QDialog#CalibrationDialog {{
    background-color: #070912;
    color: #E9E4FA;
    font-family: "{UI_FONT[0]}", "{UI_FONT[1]}", "{UI_FONT[2]}", sans-serif;
}}
QLabel#CalibrationBanner {{
    color: #E9E2FF;
    background-color: #17122E;
    border: 1px solid #6C4AB5;
    border-radius: 10px;
    padding: 9px 12px;
    font-size: 13px;
}}
QLabel#CalibrationViewTitle {{
    color: #D8C9FF;
    font-size: 13px;
    font-weight: 700;
}}
QLabel#CalibrationViewHint {{
    color: #9E91C5;
    font-size: 12px;
}}
QFrame#CalibrationTable {{
    background-color: #0B0F1E;
    border: 1px solid #4B347F;
    border-radius: 10px;
}}
QFrame#CalibrationRow {{
    background-color: #10162A;
    border: 1px solid #2D2550;
    border-radius: 7px;
}}
QLabel#CalibrationIndex {{
    color: #C4A8FF;
    font-family: "{MONO_FONT[0]}", "{MONO_FONT[1]}", monospace;
    font-size: 13px;
    font-weight: 700;
}}
QLabel#CalibrationValue {{
    color: #E7E2FA;
    font-family: "{MONO_FONT[0]}", "{MONO_FONT[1]}", monospace;
    font-size: 12px;
}}
QLabel#CalibrationState {{
    font-size: 12px;
    font-weight: 700;
}}
QLabel#CalibrationStatus {{
    font-size: 12px;
    padding: 2px 2px;
}}
QPushButton#PrimaryButton {{
    background-color: #8D58FF;
    color: #FFFFFF;
    border: 2px solid #BDA6FF;
    border-radius: 10px;
    padding: 7px 14px;
    font-size: 13px;
    font-weight: 700;
}}
QPushButton#PrimaryButton:hover {{
    background-color: #9E6DFF;
    border-color: #D9CCFF;
}}
QPushButton#PrimaryButton:pressed {{
    background-color: #7137E8;
}}
QPushButton#PrimaryButton:disabled {{
    background-color: #2C2545;
    color: #7E729E;
    border-color: #4C3F70;
}}
QPushButton#SecondaryButton {{
    background-color: #151A30;
    color: #D7CCF7;
    border: 1px solid #6B55A6;
    border-radius: 10px;
    padding: 7px 14px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#SecondaryButton:hover {{
    background-color: #222847;
    border-color: #9B7CE0;
}}
QPushButton#SecondaryButton:disabled {{
    color: #716690;
    background-color: #101426;
    border-color: #332B50;
}}
"""


class RadarMainWindow(QtWidgets.QMainWindow):
    """MiniRadar RoboMaster 雷达操作界面。"""

    def __init__(
        self,
        *,
        engine_factory: Callable[[], Any] | None = None,
        engine_options: Mapping[str, Any] | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._engine_options = dict(engine_options or {})
        self._engine_factory = engine_factory or (
            lambda: _create_default_engine(self._engine_options)
        )
        self._worker: RadarWorkerThread | None = None
        self._calibration_dialog: ExtrinsicCalibrationDialog | None = None
        self._resume_after_calibration = False
        self._latest_calibration_image: np.ndarray | None = None
        self._latest_calibration_stats: dict[str, Any] = {}
        self._state = "idle"
        (
            self._map_image_path,
            self._map_width_m,
            self._map_height_m,
            self._map_grid_cells,
        ) = _load_map_display_config()

        self.setWindowTitle("MiniRadar · RoboMaster 赛场雷达操作界面")
        self.resize(1600, 980)
        self.setMinimumSize(1180, 760)
        self._build_ui()
        self.setStyleSheet(STYLE_SHEET)
        self._set_state("idle")
        self.append_log("INFO", "雷达操作台已初始化，等待开始")

    def _make_control_button(self, text: str) -> QtWidgets.QPushButton:
        button = QtWidgets.QPushButton(text)
        button.setObjectName("ControlButton")
        button.setCursor(POINTING_HAND_CURSOR)
        button.setMinimumHeight(44)
        button.setSizePolicy(SIZE_EXPANDING, SIZE_EXPANDING)
        return button

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        central.setObjectName("Root")
        self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(14)

        # 左侧：大地图 + 小控制台
        left_column = QtWidgets.QVBoxLayout()
        left_column.setSpacing(14)

        self.map_panel = Panel("战场地图 · FIELD MAP", "8.0m × 8.0m")
        self.map_panel.setMinimumHeight(360)
        self.map_panel.set_meta(
            f"{self._map_width_m:.1f}m × {self._map_height_m:.1f}m"
        )
        self.map_widget = TacticalMapWidget(
            self._map_image_path,
            width_m=self._map_width_m,
            height_m=self._map_height_m,
            grid_cells=self._map_grid_cells,
        )
        self.map_panel.body_layout.addWidget(self.map_widget, 1)
        left_column.addWidget(self.map_panel, 13)

        self.control_panel = Panel("控制台 · CONTROL", "待机")
        self.control_panel.setMinimumHeight(178)
        button_grid = QtWidgets.QGridLayout()
        button_grid.setContentsMargins(0, 0, 0, 0)
        button_grid.setHorizontalSpacing(10)
        button_grid.setVerticalSpacing(10)
        self.btn_start = self._make_control_button("开始运行")
        self.btn_pause = self._make_control_button("暂停")
        self.btn_stop = self._make_control_button("结束")
        self.btn_reset = self._make_control_button("重置")
        self.btn_calibrate = self._make_control_button("四点外参标定")
        self.btn_screenshot = self._make_control_button("截图")
        self.btn_save_log = self._make_control_button("保存日志")
        button_grid.addWidget(self.btn_start, 0, 0)
        button_grid.addWidget(self.btn_pause, 0, 1)
        button_grid.addWidget(self.btn_stop, 0, 2)
        button_grid.addWidget(self.btn_reset, 0, 3)
        button_grid.addWidget(self.btn_calibrate, 1, 0, 1, 2)
        button_grid.addWidget(self.btn_screenshot, 1, 2)
        button_grid.addWidget(self.btn_save_log, 1, 3)
        for column in range(4):
            button_grid.setColumnStretch(column, 1)
        for row in range(2):
            button_grid.setRowStretch(row, 1)
        self.control_panel.body_layout.addLayout(button_grid, 1)
        self.control_status = QtWidgets.QLabel(
            "帧 0000  |  目标 0  |  FPS 0.0  |  耗时 0.0 ms  |  LIVE"
        )
        self.control_status.setObjectName("StatusLine")
        self.control_status.setAlignment(ALIGN_LEFT | ALIGN_VCENTER)
        self.control_panel.body_layout.addWidget(self.control_status, 0)
        left_column.addWidget(self.control_panel, 4)

        # 右侧：相机画面 + 日志
        right_column = QtWidgets.QVBoxLayout()
        right_column.setSpacing(14)

        self.camera_panel = Panel("相机画面 · CAMERA", "LIVE · 待机")
        self.camera_panel.setMinimumHeight(280)
        self.camera_widget = CameraWidget()
        self.camera_panel.body_layout.addWidget(self.camera_widget, 1)
        right_column.addWidget(self.camera_panel, 7)

        self.log_panel = Panel("系统日志 · LOG", "实时记录")
        self.log_panel.setMinimumHeight(175)
        self.log_view = QtWidgets.QTextEdit()
        self.log_view.setObjectName("LogView")
        self.log_view.setReadOnly(True)
        self.log_view.setAcceptRichText(True)
        self.log_view.setLineWrapMode(TEXT_WRAP)
        self.log_view.document().setMaximumBlockCount(600)
        self.log_panel.body_layout.addWidget(self.log_view, 1)
        right_column.addWidget(self.log_panel, 4)

        root.addLayout(left_column, 7)
        root.addLayout(right_column, 5)

        self.btn_start.clicked.connect(self.start_camera)
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_stop.clicked.connect(self.stop_camera)
        self.btn_reset.clicked.connect(self.reset_camera)
        self.btn_calibrate.clicked.connect(self.start_extrinsic_calibration)
        self.btn_screenshot.clicked.connect(self.save_screenshot)
        self.btn_save_log.clicked.connect(self.save_log)

    def append_log(self, level: str, message: str) -> None:
        level = str(level).upper()
        colors = {
            "INFO": "#C7B8FF",
            "OK": "#8CF3C9",
            "WARN": "#FFD38A",
            "ERROR": "#FF8FA8",
        }
        labels = {"OK": "OK", "WARN": "WARN", "ERROR": "ERR"}
        color = colors.get(level, colors["INFO"])
        tag = labels.get(level, level)
        timestamp = datetime.now().strftime("%H:%M:%S")
        safe_message = html.escape(str(message))
        line = (
            f'<span style="color:#6F6992;">[{timestamp}]</span> '
            f'<span style="color:{color}; font-weight:700;">[{tag}]</span> '
            f'<span style="color:#E7E2FA;">{safe_message}</span>'
        )
        self.log_view.append(line)
        scrollbar = self.log_view.verticalScrollBar()
        if scrollbar is not None:
            scrollbar.setValue(scrollbar.maximum())

    def _set_state(self, state: str) -> None:
        state_map = {
            "idle": ("待机", "#B7A9DA", "#17142B", "#6B5AA0"),
            "running": ("运行中", "#8CF3C9", "#10261F", "#5FD9AE"),
            "paused": ("已暂停", "#FFD38A", "#2A2114", "#E7B85A"),
            "stopped": ("已停止", "#FF95AC", "#2A151D", "#D66A85"),
        }
        label, color, background, border = state_map.get(state, state_map["idle"])
        self._state = state
        self.control_panel.meta_label.setText(label)
        self.control_panel.meta_label.setStyleSheet(
            f"color: {color}; background-color: {background}; "
            f"border: 1px solid {border}; border-radius: 10px; "
            "padding: 3px 10px; font-weight: 700; font-size: 12px;"
        )
        is_running = state == "running"
        self.map_widget.set_status(label, is_running)
        self.camera_widget.set_status(label, is_running)
        self.camera_panel.set_meta(
            "LIVE · 实时" if is_running else f"LIVE · {label}"
        )
        self.btn_start.setEnabled(state in {"idle", "stopped"})
        self.btn_pause.setEnabled(state in {"running", "paused"})
        self.btn_pause.setText("继续" if state == "paused" else "暂停")
        self.btn_stop.setEnabled(state in {"running", "paused"})
        self.btn_reset.setEnabled(True)
        self.btn_screenshot.setEnabled(True)
        self.btn_save_log.setEnabled(True)
        self._update_calibration_button()

    def _update_calibration_button(self) -> None:
        worker_ready = (
            self._worker is not None
            and self._worker.isRunning()
            and self._state in {"running", "paused"}
        )
        image_ready = self._latest_calibration_image is not None
        stats = self._latest_calibration_stats
        intrinsics_ready = bool(stats.get("intrinsics_valid", False))
        frame_size_ok = bool(stats.get("frame_size_ok", False))
        can_calibrate = (
            worker_ready
            and image_ready
            and intrinsics_ready
            and frame_size_ok
            and self._calibration_dialog is None
        )
        self.btn_calibrate.setEnabled(can_calibrate)
        if can_calibrate:
            tooltip = "在冻结的相机画面与场地地图上选取 4 组对应点"
        elif not worker_ready:
            tooltip = "请先开始运行真实相机"
        elif not image_ready:
            tooltip = "等待相机首帧画面"
        elif not intrinsics_ready:
            tooltip = "相机内参未就绪，无法进行外参标定"
        elif not frame_size_ok:
            tooltip = "当前相机帧尺寸与内参不一致，无法进行外参标定"
        else:
            tooltip = "外参标定窗口已打开"
        self.btn_calibrate.setToolTip(tooltip)

    def _dismiss_calibration_dialog(self, *, resume: bool = True) -> None:
        dialog = self._calibration_dialog
        if dialog is None:
            return
        if not resume:
            self._resume_after_calibration = False
        try:
            dialog.reject()
        except RuntimeError:
            self._calibration_dialog = None
            self._resume_after_calibration = False

    def start_extrinsic_calibration(self) -> None:
        dialog = self._calibration_dialog
        if dialog is not None:
            dialog.show()
            dialog.raise_()
            dialog.activateWindow()
            return
        worker = self._worker
        if (
            worker is None
            or not worker.isRunning()
            or self._state not in {"running", "paused"}
        ):
            self.append_log("WARN", "请先开始运行真实相机，再进行四点外参标定")
            return
        image = self._latest_calibration_image
        stats = dict(self._latest_calibration_stats)
        if image is None:
            self.append_log("WARN", "尚未收到相机画面，请等待首帧后再标定外参")
            return
        if not stats.get("intrinsics_valid", False):
            self.append_log(
                "ERROR",
                "相机内参未就绪，无法进行四点外参标定；请先完成内参标定",
            )
            return
        if not stats.get("frame_size_ok", False):
            self.append_log(
                "ERROR",
                "当前相机帧尺寸与内参不一致，拒绝外参标定",
            )
            return
        geometry_id = str(stats.get("geometry_id") or "").strip()
        if not geometry_id:
            self.append_log("ERROR", "当前内参缺少 geometry_id，无法绑定外参标定")
            return
        map_pixmap = self.map_widget._map_pixmap
        if map_pixmap is None or map_pixmap.isNull():
            self.append_log(
                "ERROR",
                f"地图底图不可用：{self._map_image_path}",
            )
            return
        width_m = float(stats.get("width_m", self._map_width_m))
        height_m = float(stats.get("height_m", self._map_height_m))
        try:
            dialog = ExtrinsicCalibrationDialog(
                image.copy(),
                map_pixmap.copy(),
                width_m=width_m,
                height_m=height_m,
                geometry_id=geometry_id,
                parent=self,
            )
        except Exception as error:
            self.append_log("ERROR", f"无法打开四点外参标定窗口：{error}")
            return
        dialog.calibration_requested.connect(
            lambda pairs, current=dialog: self._save_extrinsic_calibration(
                pairs, current
            )
        )
        dialog.finished.connect(self._on_calibration_dialog_finished)
        self._calibration_dialog = dialog
        self._resume_after_calibration = (
            self._state == "running" and worker.isRunning()
        )
        if self._resume_after_calibration:
            worker.pause()
        self._update_calibration_button()
        self.append_log(
            "INFO",
            "进入四点外参标定：已冻结当前画面，请选取 4 组相机点与场地点",
        )
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _save_extrinsic_calibration(
        self,
        correspondences: list[dict[str, list[float]]],
        dialog: ExtrinsicCalibrationDialog,
    ) -> None:
        worker = self._worker
        if worker is None or not worker.isRunning():
            message = "相机采集已停止，无法保存外参标定"
            dialog.show_error(message)
            self.append_log("ERROR", message)
            return
        try:
            homography, path = worker.calibrate_homography(correspondences)
        except Exception as error:
            dialog.show_error(str(error))
            self.append_log("ERROR", f"四点外参标定保存失败：{error}")
            return
        self.append_log(
            "OK",
            f"四点外参标定已保存并热加载：{path}"
            f"（geometry_id={homography.geometry_id}）",
        )
        dialog.accept()

    def _on_calibration_dialog_finished(self, result: int) -> None:
        worker = self._worker
        if (
            self._resume_after_calibration
            and self._state == "running"
            and worker is not None
            and worker.isRunning()
        ):
            worker.resume()
        self._resume_after_calibration = False
        self._calibration_dialog = None
        if not result:
            self.append_log("INFO", "已取消四点外参标定")
        self._update_calibration_button()

    def start_camera(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._latest_calibration_image = None
        self._latest_calibration_stats = {}
        self.map_widget.clear_data()
        self.camera_widget.clear_frame()
        worker = RadarWorkerThread(self._engine_factory, parent=self)
        worker.frame_ready.connect(self._on_frame)
        worker.event_ready.connect(self._on_worker_event)
        worker.error_occurred.connect(self._on_worker_error)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        self._set_state("running")
        self.append_log("INFO", "正在连接真实相机并加载标定/检测器…")
        worker.start()

    def toggle_pause(self) -> None:
        if self._worker is None or not self._worker.isRunning():
            return
        if self._state == "running":
            self._worker.pause()
            self._set_state("paused")
            self.append_log("INFO", "真实相机画面已暂停")
        elif self._state == "paused":
            self._worker.resume()
            self._set_state("running")
            self.append_log("INFO", "真实相机画面继续运行")

    def _stop_worker(self, *, log: bool = True) -> None:
        worker = self._worker
        if worker is None:
            return
        if worker.isRunning():
            worker.stop()
            if not worker.wait(3000):
                if log:
                    self.append_log("WARN", "相机采集线程仍在收尾")
                return
            if log:
                self.append_log("INFO", "真实相机采集已结束")
        self._worker = None

    def stop_camera(self) -> None:
        if self._worker is None and self._state not in {"running", "paused"}:
            return
        self._dismiss_calibration_dialog(resume=False)
        self._stop_worker(log=True)
        self._set_state("stopped")

    def reset_camera(self) -> None:
        self._dismiss_calibration_dialog(resume=False)
        self._stop_worker(log=False)
        self._latest_calibration_image = None
        self._latest_calibration_stats = {}
        self.map_widget.clear_data()
        self.camera_widget.clear_frame()
        self.map_panel.set_meta(
            f"{self._map_width_m:.1f}m × {self._map_height_m:.1f}m"
        )
        self.control_status.setText(
            "帧 0000  |  目标 0  |  FPS 0.0  |  耗时 0.0 ms  |  LIVE"
        )
        self.log_view.clear()
        self._set_state("idle")
        self.append_log("INFO", "相机状态与日志已重置")

    def _on_frame(self, frame: RadarFrame) -> None:
        stats = dict(frame.stats)
        stats["fps"] = float(stats.get("fps", stats.get("source_fps", 0.0)))
        calibration_image = (
            frame.calibration_image
            if frame.calibration_image is not None
            else frame.camera_image
        )
        if isinstance(calibration_image, np.ndarray) and calibration_image.ndim in (2, 3):
            self._latest_calibration_image = calibration_image
            self._latest_calibration_stats = dict(stats)
        self.map_widget.set_data(frame.targets, frame.histories, stats)
        self.camera_widget.set_frame(frame.camera_image, stats)
        located_count = sum(
            1 for target in frame.targets if target.get("xy_m") is not None
        )
        if stats.get("homography_valid"):
            location_text = f"坐标 {located_count}"
        else:
            location_text = "H 未标定"
        self.map_panel.set_meta(
            f"{float(stats.get('width_m', 8.0)):.1f}m × "
            f"{float(stats.get('height_m', 8.0)):.1f}m · "
            f"{location_text}"
        )
        self.control_status.setText(
            f"帧 {frame.frame_id:04d}  |  跟踪 {len(frame.targets)}  |  "
            f"FPS {float(stats['fps']):.1f}  |  "
            f"耗时 {float(stats.get('step_ms', 0.0)):.1f} ms  |  LIVE"
        )
        for level, message in frame.events:
            self.append_log(level, message)
        self._update_calibration_button()

    def _on_worker_event(self, event: Any) -> None:
        if isinstance(event, (tuple, list)) and len(event) >= 2:
            self.append_log(str(event[0]), str(event[1]))
        else:
            self.append_log("INFO", str(event))

    def _on_worker_error(self, message: str) -> None:
        self._dismiss_calibration_dialog(resume=False)
        self._latest_calibration_image = None
        self._latest_calibration_stats = {}
        self.append_log("ERROR", message)
        self._set_state("stopped")

    def _on_worker_finished(self) -> None:
        worker = self.sender()
        if worker is not self._worker:
            return
        self._dismiss_calibration_dialog(resume=False)
        self._worker = None
        self._latest_calibration_image = None
        self._latest_calibration_stats = {}
        if self._state in {"running", "paused"}:
            self._set_state("stopped")
            self.append_log("WARN", "真实相机采集线程已结束")

    def save_screenshot(self) -> None:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = RESULTS_DIR / f"radar_ui_{timestamp}.png"
        pixmap = self.grab()
        if pixmap.isNull() or not pixmap.save(str(path), "PNG"):
            self.append_log("ERROR", f"截图保存失败：{path}")
            return
        self.append_log("OK", f"截图已保存：{path}")

    def save_log(self) -> None:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = RESULTS_DIR / f"radar_log_{timestamp}.txt"
        try:
            path.write_text(self.log_view.toPlainText() + "\n", encoding="utf-8")
        except OSError as error:
            self.append_log("ERROR", f"日志保存失败：{error}")
            return
        self.append_log("OK", f"日志已保存：{path}")

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        self._dismiss_calibration_dialog(resume=False)
        self._stop_worker(log=False)
        event.accept()


def run_radar_app(
    *,
    engine_options: Mapping[str, Any] | None = None,
    engine_factory: Callable[[], Any] | None = None,
    fullscreen: bool = False,
) -> int:
    """创建 QApplication 并运行雷达操作台。"""
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("MiniRadar RM Radar")
    app.setStyle("Fusion")
    window = RadarMainWindow(
        engine_factory=engine_factory,
        engine_options=engine_options,
    )
    if fullscreen:
        window.showFullScreen()
    else:
        window.show()
    exec_method = getattr(app, "exec", None) or app.exec_
    return int(exec_method())


__all__ = [
    "CameraWidget",
    "ExtrinsicCalibrationDialog",
    "Panel",
    "QT_BINDING",
    "RadarMainWindow",
    "RadarWorkerThread",
    "TacticalMapWidget",
    "run_radar_app",
]
