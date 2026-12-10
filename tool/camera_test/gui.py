"""相机测试预览窗口。"""

import cv2
import numpy as np


def show_frame(frame: np.ndarray, frame_id: int, fps: float, source: str) -> bool:
    preview = frame.copy()
    cv2.putText(preview, f"{source} | frame {frame_id} | {fps:.1f} FPS | Q: quit",
                (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 230, 245), 2, cv2.LINE_AA)
    cv2.imshow("MiniRadar Camera Test", preview)
    return cv2.waitKey(1) & 0xFF in (ord("q"), 27)
