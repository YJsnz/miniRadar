"""跨帧装甲板身份积累、确认与冲突切换。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class IdentityConfig:
    confirmation_hits: int = 3
    switching_margin: float = 0.15
    history_size: int = 30

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None = None) -> "IdentityConfig":
        if values is None:
            return cls()
        if not isinstance(values, Mapping):
            raise ValueError("tracker 配置必须是映射")
        section = values.get("identity", {})
        if not isinstance(section, Mapping):
            raise ValueError("tracker.identity 必须是映射")
        allowed = {"confirmation_hits", "switching_margin", "history_size"}
        unknown = set(section) - allowed
        if unknown:
            raise ValueError(
                "tracker.identity 包含未知字段：" + ", ".join(sorted(unknown))
            )
        hits = section.get("confirmation_hits", 3)
        if isinstance(hits, bool) or not isinstance(hits, int) or hits < 1:
            raise ValueError("identity.confirmation_hits 必须是正整数")
        margin = float(section.get("switching_margin", 0.15))
        if not math.isfinite(margin) or not 0.0 <= margin <= 1.0:
            raise ValueError("identity.switching_margin 必须在 [0, 1] 内")
        history_size = section.get("history_size", 30)
        if (
            isinstance(history_size, bool)
            or not isinstance(history_size, int)
            or history_size < 1
        ):
            raise ValueError("identity.history_size 必须是正整数")
        return cls(
            confirmation_hits=hits,
            switching_margin=margin,
            history_size=history_size,
        )


def _candidate_map(candidates: Any) -> dict[str, float]:
    """把当帧候选归一化为 ``{robot_id: max_confidence}``。"""
    if candidates is None:
        return {}
    if isinstance(candidates, Mapping):
        iterable: Iterable[Any] = candidates.items()
    else:
        iterable = candidates
    result: dict[str, float] = {}
    for item in iterable:
        if isinstance(item, tuple) and len(item) == 2:
            robot_id, confidence = item
        else:
            robot_id = getattr(item, "robot_id", None)
            confidence = getattr(item, "confidence", 0.0)
        if robot_id is None:
            continue
        name = str(robot_id).strip()
        if not name:
            continue
        try:
            score = float(confidence)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(score):
            continue
        score = min(max(score, 0.0), 1.0)
        if name not in result or score > result[name]:
            result[name] = score
    return result


class IdentityManager:
    """使用滑动窗口内累计置信度确认和切换身份。"""

    def __init__(self, config: IdentityConfig | None = None) -> None:
        self.config = config or IdentityConfig()
        self._history: dict[int, deque[dict[str, float]]] = {}
        self._confirmed: dict[int, str | None] = {}

    def _scores(self, track_id: int) -> tuple[dict[str, float], dict[str, int]]:
        history = self._history.get(track_id)
        if not history:
            return {}, {}
        count = len(history)
        sums: dict[str, float] = {}
        hits: dict[str, int] = {}
        for observation in history:
            for robot_id, confidence in observation.items():
                sums[robot_id] = sums.get(robot_id, 0.0) + confidence
                hits[robot_id] = hits.get(robot_id, 0) + 1
        # 使用“每帧平均置信度”作为累计证据，缺失该身份的帧计 0。
        scores = {robot_id: total / count for robot_id, total in sums.items()}
        return scores, hits

    def update(self, track_id: int, candidates: Any) -> str | None:
        """记录一帧装甲板身份证据，返回当前确认的 ``robot_id``。"""
        track_id = int(track_id)
        evidence = _candidate_map(candidates)
        if not evidence:
            return self._confirmed.get(track_id)
        history = self._history.get(track_id)
        if history is None:
            history = deque(maxlen=self.config.history_size)
            self._history[track_id] = history
        history.append(evidence)

        scores, hits = self._scores(track_id)
        eligible = [
            robot_id
            for robot_id, count in hits.items()
            if count >= self.config.confirmation_hits
        ]
        eligible.sort(
            key=lambda robot_id: (scores.get(robot_id, 0.0), hits.get(robot_id, 0)),
            reverse=True,
        )
        current = self._confirmed.get(track_id)
        if current is None:
            if eligible:
                current = eligible[0]
                self._confirmed[track_id] = current
            return current

        current_score = scores.get(current, 0.0)
        competitors = [robot_id for robot_id in eligible if robot_id != current]
        if competitors:
            best = competitors[0]
            best_score = scores.get(best, 0.0)
            if best_score >= current_score + self.config.switching_margin - 1e-12:
                current = best
                self._confirmed[track_id] = current
        return current

    def observe(self, track_id: int, robot_id: str, confidence: float) -> str | None:
        """单候选便捷接口。"""
        return self.update(track_id, [(robot_id, confidence)])

    def identity_for(self, track_id: int) -> str | None:
        return self._confirmed.get(int(track_id))

    def remove(self, track_id: int) -> None:
        track_id = int(track_id)
        self._history.pop(track_id, None)
        self._confirmed.pop(track_id, None)

    def prune(self, active_track_ids: Iterable[int]) -> None:
        active = {int(track_id) for track_id in active_track_ids}
        for track_id in list(self._history):
            if track_id not in active:
                self.remove(track_id)
        for track_id in list(self._confirmed):
            if track_id not in active:
                self.remove(track_id)

    def clear(self) -> None:
        self._history.clear()
        self._confirmed.clear()

    def summary(self, track_id: int) -> dict[str, Any]:
        track_id = int(track_id)
        scores, hits = self._scores(track_id)
        return {
            "track_id": track_id,
            "confirmed": self._confirmed.get(track_id),
            "scores": scores,
            "hits": hits,
        }


__all__ = ["IdentityConfig", "IdentityManager"]
