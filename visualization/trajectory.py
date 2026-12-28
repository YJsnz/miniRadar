"""按 track_id 管理有界历史轨迹。"""

from __future__ import annotations

from collections import deque
from typing import Sequence

from core.types import TargetState


class TrajectoryBuffer:
    """每条轨迹最多保留固定点数，避免长时运行内存增长。"""

    def __init__(self, max_points: int = 300, max_tracks: int = 128) -> None:
        if isinstance(max_points, bool) or not isinstance(max_points, int) or max_points < 1:
            raise ValueError("max_points 必须是正整数")
        if isinstance(max_tracks, bool) or not isinstance(max_tracks, int) or max_tracks < 1:
            raise ValueError("max_tracks 必须是正整数")
        self.max_points = max_points
        self.max_tracks = max_tracks
        self._histories: dict[int, deque[tuple[float, float]]] = {}

    def update(
        self,
        targets: Sequence[TargetState],
        *,
        prune_missing: bool = True,
        include_predicted: bool = False,
    ) -> None:
        active_ids: set[int] = set()
        for target in targets:
            if not isinstance(target, TargetState):
                raise TypeError("targets 只能包含 TargetState")
            active_ids.add(target.track_id)
            if (
                target.xy_m is None
                or (target.is_predicted and not include_predicted)
            ):
                continue
            if target.track_id not in self._histories:
                if len(self._histories) >= self.max_tracks:
                    oldest = min(
                        self._histories,
                        key=lambda track_id: (
                            self._histories[track_id][-1]
                            if self._histories[track_id]
                            else (float("inf"), float("inf"))
                        ),
                    )
                    self._histories.pop(oldest, None)
                self._histories[target.track_id] = deque(maxlen=self.max_points)
            history = self._histories[target.track_id]
            point = target.xy_m
            if not history or history[-1] != point:
                history.append(point)
        if prune_missing:
            for track_id in list(self._histories):
                if track_id not in active_ids:
                    self._histories.pop(track_id, None)

    def get(self, track_id: int) -> list[tuple[float, float]]:
        return list(self._histories.get(track_id, ()))

    def snapshot(self) -> dict[int, list[tuple[float, float]]]:
        return {
            track_id: list(history)
            for track_id, history in self._histories.items()
        }

    def clear(self) -> None:
        self._histories.clear()

    def __len__(self) -> int:
        return len(self._histories)
