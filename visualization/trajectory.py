"""有限长度的目标历史轨迹缓存。"""

from __future__ import annotations

from collections import deque
from typing import Iterable, Mapping, Sequence

from core.types import TargetState


class TrajectoryHistory:
    """按 track_id 保存最近的世界坐标点用于地图绘制。"""

    def __init__(self, max_points: int = 300) -> None:
        if isinstance(max_points, bool) or not isinstance(max_points, int) or max_points < 1:
            raise ValueError("max_points 必须是正整数")
        self.max_points = max_points
        self._points: dict[int, deque[tuple[float, float]]] = {}

    def update(self, targets: Iterable[TargetState]) -> None:
        for target in targets:
            if target.xy_m is None:
                continue
            trail = self._points.get(target.track_id)
            if trail is None:
                trail = deque(maxlen=self.max_points)
                self._points[target.track_id] = trail
            point = (float(target.xy_m[0]), float(target.xy_m[1]))
            if trail and abs(trail[-1][0] - point[0]) <= 1e-9 and abs(trail[-1][1] - point[1]) <= 1e-9:
                continue
            trail.append(point)

    def get(self, track_id: int) -> list[tuple[float, float]]:
        return list(self._points.get(int(track_id), ()))

    def items(self) -> list[tuple[int, list[tuple[float, float]]]]:
        return [
            (track_id, list(points))
            for track_id, points in sorted(self._points.items())
        ]

    def as_dict(self) -> dict[int, list[tuple[float, float]]]:
        return {track_id: list(points) for track_id, points in self._points.items()}

    def prune(self, active_track_ids: Iterable[int]) -> None:
        active = {int(track_id) for track_id in active_track_ids}
        for track_id in list(self._points):
            if track_id not in active:
                self._points.pop(track_id, None)

    def clear(self) -> None:
        self._points.clear()


__all__ = ["TrajectoryHistory"]
