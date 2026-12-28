"""跨帧身份置信度积累、切换滞回与重复身份抑制。

``track_id`` 由运动关联产生；``robot_id`` 只来自装甲板类别证据。系统不会用
track_id 推导 robot_id，也不会因为单帧高置信度识别就立即改写已确认身份。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

from core.types import ArmorDetection


@dataclass(frozen=True, slots=True)
class IdentityConfig:
    """身份证据累积参数。"""

    decay: float = 0.85
    min_confidence: float = 0.2
    confirm_evidence: float = 0.8
    switch_margin: float = 0.35
    min_hits: int = 2
    conflict_margin: float = 0.15
    evidence_cap: float = 4.0

    def __post_init__(self) -> None:
        for name in (
            "decay",
            "min_confidence",
            "confirm_evidence",
            "switch_margin",
            "conflict_margin",
            "evidence_cap",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"{name} 必须是有限数值")
        if not 0.0 < self.decay <= 1.0:
            raise ValueError("decay 必须在 (0, 1] 内")
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence 必须在 [0, 1] 内")
        if self.confirm_evidence <= 0 or self.switch_margin < 0:
            raise ValueError("身份证据阈值必须为正，切换裕量不能为负")
        if isinstance(self.min_hits, bool) or not isinstance(self.min_hits, int) or self.min_hits < 1:
            raise ValueError("min_hits 必须是正整数")
        if self.conflict_margin < 0 or self.evidence_cap <= 0:
            raise ValueError("conflict_margin 不能为负，evidence_cap 必须为正")


def _coerce_observations(
    observations: Mapping[str, float]
    | Sequence[ArmorDetection]
    | Sequence[tuple[str | None, float]]
    | None,
) -> dict[str, float]:
    if observations is None:
        return {}
    result: dict[str, float] = {}
    if isinstance(observations, Mapping):
        items: Sequence[tuple[Any, Any]] = list(observations.items())
    else:
        items = []
        for item in observations:
            if isinstance(item, ArmorDetection):
                items.append((item.robot_id, item.confidence))
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                items.append((item[0], item[1]))
            else:
                raise ValueError("身份观测必须是 ArmorDetection、映射或 (robot_id, confidence)")
    for robot_id, confidence in items:
        if robot_id is None:
            continue
        if not isinstance(robot_id, str) or not robot_id.strip():
            raise ValueError("robot_id 必须是非空字符串或 None")
        if isinstance(confidence, bool):
            raise ValueError("身份置信度必须是有限数值")
        try:
            value = float(confidence)
        except (TypeError, ValueError) as error:
            raise ValueError("身份置信度必须是有限数值") from error
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("身份置信度必须在 [0, 1] 内")
        key = robot_id.strip()
        result[key] = max(result.get(key, 0.0), value)
    return result


class IdentityAccumulator:
    """单条轨迹的身份证据池。"""

    def __init__(self, config: IdentityConfig | None = None) -> None:
        self.config = config or IdentityConfig()
        self.scores: dict[str, float] = {}
        self.hits: dict[str, int] = {}
        self.current_id: str | None = None
        self.conflict_frames = 0

    def _decay(self) -> None:
        decay = self.config.decay
        self.scores = {
            identity: score * decay
            for identity, score in self.scores.items()
            if score * decay >= 1e-6
        }

    def _top_two(self) -> list[tuple[str, float, int]]:
        ranked = sorted(
            (
                (
                    identity,
                    score,
                    self.hits.get(identity, 0),
                )
                for identity, score in self.scores.items()
            ),
            key=lambda item: (item[1], item[2], item[0]),
            reverse=True,
        )
        return ranked[:2]

    def step(
        self,
        observations: Mapping[str, float]
        | Sequence[ArmorDetection]
        | Sequence[tuple[str | None, float]]
        | None = None,
    ) -> str | None:
        """加入一帧观测并返回经过滞回处理后的稳定 robot_id。"""

        current_observations = _coerce_observations(observations)
        current_observations = {
            identity: confidence
            for identity, confidence in current_observations.items()
            if confidence >= self.config.min_confidence
        }
        self._decay()

        if len(current_observations) >= 2:
            ranked_observations = sorted(
                current_observations.values(), reverse=True
            )
            if (
                ranked_observations[0] - ranked_observations[1]
                < self.config.conflict_margin
            ):
                # 同帧多个身份置信度接近时不积累任何一方证据。
                self.conflict_frames += 1
                return self.current_id

        for identity, confidence in current_observations.items():
            self.scores[identity] = min(
                self.config.evidence_cap,
                self.scores.get(identity, 0.0) + confidence,
            )
            self.hits[identity] = self.hits.get(identity, 0) + 1

        ranked = self._top_two()
        if not ranked:
            return self.current_id
        top_id, top_score, top_hits = ranked[0]
        if self.current_id is None:
            if (
                top_score >= self.config.confirm_evidence
                and top_hits >= self.config.min_hits
            ):
                self.current_id = top_id
        elif top_id != self.current_id:
            current_score = self.scores.get(self.current_id, 0.0)
            if (
                top_score >= self.config.confirm_evidence
                and top_score - current_score >= self.config.switch_margin
                and top_hits >= self.config.min_hits
            ):
                previous = self.current_id
                self.current_id = top_id
                # 切换后清除旧身份主证据，避免两个身份逐帧来回跳动。
                self.scores.pop(previous, None)
        return self.current_id

    observe = step

    def score(self, robot_id: str) -> float:
        return float(self.scores.get(robot_id, 0.0))


@dataclass(slots=True)
class IdentityManager:
    """按活跃轨迹管理身份池，并保证同一 robot_id 至多输出给一条轨迹。"""

    config: IdentityConfig = field(default_factory=IdentityConfig)
    accumulators: dict[int, IdentityAccumulator] = field(default_factory=dict)

    def ensure(self, track_id: int) -> IdentityAccumulator:
        if track_id not in self.accumulators:
            self.accumulators[track_id] = IdentityAccumulator(self.config)
        return self.accumulators[track_id]

    def remove(self, track_id: int) -> None:
        self.accumulators.pop(track_id, None)

    def update_frame(
        self,
        observations: Mapping[
            int,
            Mapping[str, float]
            | Sequence[ArmorDetection]
            | Sequence[tuple[str | None, float]],
        ],
        active_track_ids: Sequence[int],
    ) -> dict[int, str | None]:
        active = sorted(set(int(track_id) for track_id in active_track_ids))
        active_set = set(active)
        for track_id in list(self.accumulators):
            if track_id not in active_set:
                self.accumulators.pop(track_id, None)

        provisional: dict[int, str | None] = {}
        for track_id in active:
            accumulator = self.ensure(track_id)
            provisional[track_id] = accumulator.step(observations.get(track_id))

        grouped: dict[str, list[int]] = {}
        for track_id, identity in provisional.items():
            if identity is not None:
                grouped.setdefault(identity, []).append(track_id)
        suppressed: set[int] = set()
        for identity, track_ids in grouped.items():
            if len(track_ids) <= 1:
                continue
            winner = max(
                track_ids,
                key=lambda track_id: (
                    self.accumulators[track_id].score(identity),
                    self.accumulators[track_id].hits.get(identity, 0),
                    -track_id,
                ),
            )
            suppressed.update(
                track_id for track_id in track_ids if track_id != winner
            )
        return {
            track_id: None if track_id in suppressed else provisional[track_id]
            for track_id in active
        }
