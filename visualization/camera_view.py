"""相机画面叠加：车辆框、装甲板身份、track_id 和预测状态。"""

from __future__ import annotations

from typing import Mapping, Sequence

import cv2
import numpy as np

from core.types import TargetState, TrackState, VehicleDetection


COLOR_MEASURED = (70, 220, 70)
COLOR_PREDICTED = (30, 160, 245)
COLOR_TENTATIVE = (190, 190, 190)
COLOR_ARMOR = (40, 80, 240)
COLOR_TEXT = (235, 240, 245)


def target_color(
    target: TargetState | None,
    track: TrackState | None = None,
) -> tuple[int, int, int]:
    if target is not None:
        if target.is_predicted:
            return COLOR_PREDICTED
        return COLOR_MEASURED if target.lifecycle == "confirmed" else COLOR_TENTATIVE
    if track is not None:
        if track.lifecycle == "lost" or track.occluded:
            return COLOR_PREDICTED
        if track.lifecycle == "tentative":
            return COLOR_TENTATIVE
    return COLOR_MEASURED


def draw_camera_view(
    frame_bgr: np.ndarray,
    vehicles: Sequence[VehicleDetection] = (),
    tracks: Sequence[TrackState] = (),
    targets: Sequence[TargetState] = (),
    *,
    track_for_vehicle: Mapping[int, int] | Sequence[int | None] | None = None,
) -> np.ndarray:
    """返回带检测、关联与身份标注的相机画面副本。"""

    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3:
        raise ValueError("frame_bgr 必须是 BGR 图像")
    output = frame_bgr.copy()
    track_map = {item.track_id: item for item in tracks}
    target_map = {item.track_id: item for item in targets}
    assignments: dict[int, int] = {}
    if isinstance(track_for_vehicle, Mapping):
        assignments = {
            int(vehicle_index): int(track_id)
            for vehicle_index, track_id in track_for_vehicle.items()
        }
    elif track_for_vehicle is not None:
        assignments = {
            index: int(track_id)
            for index, track_id in enumerate(track_for_vehicle)
            if track_id is not None
        }

    thickness = max(1, round(min(output.shape[:2]) / 500.0))
    drawn_track_ids: set[int] = set()
    for index, vehicle in enumerate(vehicles):
        track_id = assignments.get(index)
        track = track_map.get(track_id) if track_id is not None else None
        target = target_map.get(track_id) if track_id is not None else None
        color = target_color(target, track)
        if track_id is not None:
            drawn_track_ids.add(track_id)
        x1, y1, x2, y2 = (int(round(value)) for value in vehicle.bbox_xyxy)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness + 1)
        robot_id = (
            target.robot_id
            if target is not None and target.robot_id is not None
            else (track.robot_id if track is not None else None)
        )
        parts = []
        if track_id is not None:
            parts.append(f"T{track_id}")
        if robot_id is not None:
            parts.append(str(robot_id))
        parts.append(f"{vehicle.confidence:.2f}")
        cv2.putText(
            output,
            " ".join(parts),
            (x1, max(16, y1 - 6 - (index % 3) * 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )
        for armor in vehicle.armor_candidates:
            ax1, ay1, ax2, ay2 = (
                int(round(value)) for value in armor.bbox_xyxy
            )
            cv2.rectangle(
                output, (ax1, ay1), (ax2, ay2), COLOR_ARMOR, thickness
            )
            cv2.putText(
                output,
                f"{armor.robot_id or '?'} {armor.confidence:.2f}",
                (ax1, max(16, ay1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                COLOR_ARMOR,
                1,
                cv2.LINE_AA,
            )

    # 没有当前车辆检测的已跟踪/预测目标仍显示框，不把它们伪装成新检测。
    for track_id in sorted(set(target_map) | set(track_map)):
        if track_id in drawn_track_ids:
            continue
        track = track_map.get(track_id)
        target = target_map.get(track_id)
        bbox = (
            target.bbox_xyxy
            if target is not None
            else (track.bbox_xyxy if track is not None else None)
        )
        if bbox is None:
            continue
        color = target_color(target, track)
        x1, y1, x2, y2 = (int(round(value)) for value in bbox)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)
        robot_id = (
            target.robot_id
            if target is not None and target.robot_id is not None
            else (track.robot_id if track is not None else None)
        )
        state = (
            "predicted"
            if target is not None and target.is_predicted
            else (track.lifecycle if track is not None else "unknown")
        )
        cv2.putText(
            output,
            f"T{track_id} {robot_id or '?'} {state}",
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )
    return output
