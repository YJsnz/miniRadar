"""地图像素与左下角原点世界坐标之间的转换。"""


def map_pixel_to_world(point, image_width: int, image_height: int,
                       width_m: float, height_m: float) -> tuple[float, float]:
    x, y = point
    world_x = x / max(image_width - 1, 1) * width_m
    world_y = (1 - y / max(image_height - 1, 1)) * height_m
    return world_x, world_y


def world_to_map_pixel(point, image_width: int, image_height: int,
                       width_m: float, height_m: float) -> tuple[float, float]:
    x, y = point
    return (
        x / width_m * (image_width - 1),
        (1 - y / height_m) * (image_height - 1),
    )
