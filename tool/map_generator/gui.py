"""交互式场地尺寸预览。滑块调节，S 确认，Q 取消。"""

from __future__ import annotations

import cv2

def choose_dimensions(width_m: float, height_m: float, ppm: int, grid_m: float, generate_map_fn):
    window = "MiniRadar Map Generator"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    values = {"width": round(width_m * 10), "height": round(height_m * 10),
              "ppm": ppm, "grid": round(grid_m * 10)}
    cv2.createTrackbar("Width x0.1m", window, max(1, values["width"]), 300, lambda value: None)
    cv2.createTrackbar("Height x0.1m", window, max(1, values["height"]), 300, lambda value: None)
    cv2.createTrackbar("Pixels per m", window, max(10, values["ppm"]), 500, lambda value: None)
    cv2.createTrackbar("Grid x0.1m", window, max(1, values["grid"]), 100, lambda value: None)
    selected = None
    while True:
        width = max(1, cv2.getTrackbarPos("Width x0.1m", window)) / 10
        height = max(1, cv2.getTrackbarPos("Height x0.1m", window)) / 10
        ppm_value = max(10, cv2.getTrackbarPos("Pixels per m", window))
        grid = max(1, cv2.getTrackbarPos("Grid x0.1m", window)) / 10
        image = generate_map_fn(width, height, ppm_value, grid)
        scale = min(1100 / image.shape[1], 750 / image.shape[0], 1)
        preview = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imshow(window, preview)
        key = cv2.waitKey(60) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            selected = (width, height, ppm_value, grid)
            break
    cv2.destroyWindow(window)
    return selected
