"""去畸变对照图绘制辅助。"""

import cv2
import numpy as np


def draw_grid(image: np.ndarray, spacing: int = 80) -> np.ndarray:
    output = image.copy()
    for x in range(spacing, output.shape[1], spacing):
        cv2.line(output, (x, 0), (x, output.shape[0] - 1), (0, 220, 255), 1)
    for y in range(spacing, output.shape[0], spacing):
        cv2.line(output, (0, y), (output.shape[1] - 1, y), (0, 220, 255), 1)
    return output


def comparison_image(original: np.ndarray, corrected: np.ndarray, grid: bool = False) -> np.ndarray:
    left = draw_grid(original) if grid else original
    right = draw_grid(corrected) if grid else corrected
    return np.hstack((left, right))
