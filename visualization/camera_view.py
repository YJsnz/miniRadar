"""相机画面叠加：车辆框、装甲板、track_id 与 robot_id。"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import cv2
import numpy as np

from core.types import TargetState, TrackState


COLOR_CONFIRMED = (50, 210, 90)
COLOR_PREDICTED = (40, 160, 245)
COLOR_TENTATIVE = (220, 200, 40)
COLOR_ARMOR = (220, 90, 220)


def _as_bgr(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
        raise ValueError("相机画面必须是二维或三维 numpy 数组")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.shape[2] != 3:
        raise ValueError(f"不支持的图像通道数：{image.shape[2]}")
    return image.copy()


class CameraViewRenderer:
    """纯渲染器，不打开窗口、不参与推理。"""

    def __init__(self, show_armor: bool = True) -> None:
        self.show_armor = bool(show_armor)

    def render(
        self,
        frame: np.ndarray,
        tracks: Sequence[TrackState],
        targets: Sequence[TargetState] | None = None,
    ) -> np.ndarray:
        output = _as_bgr(frame)
        height, width = output.shape[:2]
        min_side = min(width, height)
        thickness = max(1, min(3, min_side // 320))
        font_scale = max(0.42, min(0.75, min_side / 950.0))
        targets_by_id: Mapping[int, TargetState] = {
            target.track_id: target for target in (targets or [])
        }

        for track in tracks:
            x1, y1, x2, y2 = (int(round(value)) for value in track.bbox_xyxy)
            target = targets_by_id.get(track.track_id)
            if target is not None and target.is_predicted:
                color = COLOR_PREDICTED
            elif track.matched_this_frame:
                color = (
                    COLOR_CONFIRMED
                    if track.lifecycle == "confirmed"
                    else COLOR_TENTATIVE
                )
            else:
                color = COLOR_PREDICTED
            cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
            identity = track.robot_id or "unknown"
            state_tag = ""
            if target is not None and target.is_predicted:
                state_tag = " [PRED]"
            elif not track.matched_this_frame:
                state_tag = " [LOST]"
            label = f"T{track.track_id} {identity} {track.lifecycle}{state_tag}"
            text_y = y1 - 7 if y1 >= 18 else min(height - 6, y2 + int(18 * font_scale + 4))
            cv2.putText(
                output,
                label,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )

            if self.show_armor:
                for armor in track.armor_candidates:
                    ax1, ay1, ax2, ay2 = (
                        int(round(value)) for value in armor.bbox_xyxy
                    )
                    cv2.rectangle(
                        output,
                        (ax1, ay1),
                        (ax2, ay2),
                        COLOR_ARMOR,
                        max(1, thickness - 1),
                        cv2.LINE_AA,
                    )
                    armor_label = f"{armor.robot_id or '?'} {armor.confidence:.2f}"
                    cv2.putText(
                        output,
                        armor_label,
                        (ax1, min(height - 4, max(12, ay1 - 4))),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.35, font_scale * 0.78),
                        COLOR_ARMOR,
                        max(1, thickness - 1),
                        cv2.LINE_AA,
                    )
        return output


__all__ = ["CameraViewRenderer"]
