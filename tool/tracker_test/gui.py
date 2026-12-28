"""跟踪结果回放预览绘制。"""

import cv2
import numpy as np


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "none")
    return bool(value)


def draw_tracks(frame: np.ndarray, tracks: list[dict], frame_id: int) -> np.ndarray:
    output = frame.copy()
    for item in tracks:
        bbox = item.get("bbox_xyxy")
        if bbox is None:
            continue
        x1, y1, x2, y2 = map(int, bbox)
        matched = _as_bool(item.get("matched_this_frame", True))
        color = (40, 210, 90) if matched else (40, 160, 245)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        label = f"track={item.get('track_id', '?')} robot={item.get('robot_id', '?')}"
        if item.get("missed_time_s") not in (None, ""):
            label += f" lost={float(item['missed_time_s']):.2f}s"
        if item.get("lifecycle"):
            label += f" {item['lifecycle']}"
        if _as_bool(item.get("occluded", False)):
            label += " OCC"
        if item.get("association_cost") not in (None, ""):
            label += f" cost={float(item['association_cost']):.3f}"
        cv2.putText(output, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, color, 2, cv2.LINE_AA)
    cv2.putText(output, f"frame {frame_id} | tracks {len(tracks)}", (14, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 235, 240), 2, cv2.LINE_AA)
    return output
