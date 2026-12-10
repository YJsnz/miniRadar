"""检测输入预览绘制辅助。"""

import cv2
import numpy as np


def annotate_input(frame: np.ndarray, frame_id: int, latency_ms: float, source: str,
                   view_only: bool = True) -> np.ndarray:
    output = frame.copy()
    cv2.putText(output, f"{source} | frame {frame_id} | input {latency_ms:.2f} ms",
                (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 230, 245), 2, cv2.LINE_AA)
    if view_only:
        cv2.putText(output, "VIEW ONLY — detector core/model adapter not loaded",
                    (18, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 190, 245), 2, cv2.LINE_AA)
    return output
