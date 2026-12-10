"""图像缩放画布的坐标变换工具。"""

from __future__ import annotations


def screen_to_image(x: float, y: float, scale: float, offset_x: float,
                    offset_y: float, image_width: int, image_height: int):
    if scale <= 0:
        return None
    point = ((x - offset_x) / scale, (y - offset_y) / scale)
    if not (0 <= point[0] < image_width and 0 <= point[1] < image_height):
        return None
    return point


def zoom_transform(x: int, y: int, scale: float, offset_x: float, offset_y: float,
                   factor: float, minimum: float = 0.05, maximum: float = 20.0):
    new_scale = min(maximum, max(minimum, scale * factor))
    source_x = (x - offset_x) / scale
    source_y = (y - offset_y) / scale
    return new_scale, x - source_x * new_scale, y - source_y * new_scale
