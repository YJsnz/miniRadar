"""点击图像检查单应性投影。"""

import cv2
import numpy as np

from localization.calibration import ProjectionError
from localization.perspective import pixel_to_world


def inspect_homography(image: np.ndarray, matrix: np.ndarray) -> None:
    window = "Homography Test - click ground points, Q to exit"
    display = image.copy()

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        try:
            world = pixel_to_world(matrix, (x, y))
        except ProjectionError as error:
            print(f"pixel=({x}, {y}) -> 无法投影：{error}")
            return
        print(f"pixel=({x}, {y}) -> world=({world[0]:.4f}, {world[1]:.4f}) m")
        cv2.circle(display, (x, y), 5, (0, 0, 255), -1)
        cv2.putText(display, f"{world[0]:.2f}, {world[1]:.2f} m", (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imshow(window, display)

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    cv2.imshow(window, display)
    while cv2.waitKey(30) & 0xFF not in (ord("q"), 27):
        pass
    cv2.destroyWindow(window)
