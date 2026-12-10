"""棋盘格采集窗口的 OpenCV 预览辅助。"""

import cv2
import numpy as np


def draw_board_preview(image: np.ndarray, corners: np.ndarray | None, columns: int, rows: int) -> np.ndarray:
    preview = image.copy()
    if corners is not None:
        cv2.drawChessboardCorners(preview, (columns, rows), corners, True)
    cv2.putText(preview, "SPACE: capture   Q: quit", (18, 32), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 240, 255), 2, cv2.LINE_AA)
    return preview
