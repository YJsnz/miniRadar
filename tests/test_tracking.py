from __future__ import annotations

import numpy as np
import pytest

from core.config import BoxKalmanConfig, TrackerConfig
from core.types import ArmorDetection, VehicleDetection
from management.lifecycle import LifecyclePolicy, LifecycleState, TrackLifecycle
from management.occlusion import OcclusionManager, occlusion_fraction
from tracking.association import associate, iou_matrix
from tracking.box_kalman import BoxKalmanFilter, xyxy_to_cxcywh
from tracking.hungarian import linear_assignment
from tracking.identity import IdentityAccumulator, IdentityConfig, IdentityManager
from tracking.tracker import MultiObjectTracker, TrackingError


def _detection(cx: float, robot_id: str, *, cy: float = 130.0) -> VehicleDetection:
    bbox = (cx - 40.0, cy - 30.0, cx + 40.0, cy + 30.0)
    armor = ArmorDetection(
        (cx - 14.0, cy - 12.0, cx + 14.0, cy + 12.0),
        robot_id,
        0.9,
    )
    return VehicleDetection(bbox, 0.95, [armor])


def test_box_kalman_state_prediction_update_and_covariance() -> None:
    config = BoxKalmanConfig(
        sigma_accel_px_s2=(5.0, 5.0),
        sigma_size_accel_px_s2=(2.0, 2.0),
        sigma_measurement_px=(1.0, 1.0),
        sigma_size_measurement_px=(1.0, 1.0),
    )
    kalman = BoxKalmanFilter((10.0, 20.0, 50.0, 60.0), config)
    assert kalman.state.shape == (8,)
    assert kalman.state == pytest.approx([30, 40, 40, 40, 0, 0, 0, 0])
    assert kalman.covariance.shape == (8, 8)
    assert np.allclose(kalman.covariance, kalman.covariance.T)

    kalman.update((12.0, 20.0, 52.0, 60.0))
    kalman.predict(0.1)
    kalman.update((22.0, 20.0, 52.0, 60.0))
    state = kalman.state
    assert state[0] > 30.0
    assert state[4] > 0.0  # 水平速度已从连续观测中学到
    assert state[2] > 0.0 and state[3] > 0.0
    assert kalman.last_gain.shape == (8, 4)
    assert np.isfinite(kalman.last_innovation).all()
    eigenvalues = np.linalg.eigvalsh(kalman.covariance)
    assert eigenvalues.min() >= -1e-8

    with pytest.raises(ValueError, match="dt"):
        kalman.predict(0.0)
    with pytest.raises(ValueError, match="dt"):
        kalman.predict(float("nan"))
    with pytest.raises(ValueError, match="x2 > x1"):
        xyxy_to_cxcywh((20.0, 0.0, 10.0, 10.0))


def test_hungarian_handles_empty_rectangular_and_forbidden_edges() -> None:
    empty_columns = linear_assignment(np.empty((3, 0)))
    assert empty_columns.matches == []
    assert empty_columns.unmatched_rows == [0, 1, 2]
    assert empty_columns.unmatched_cols == []

    rectangular = linear_assignment([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    assert rectangular.matches == [(0, 0), (1, 2)]
    assert rectangular.unmatched_rows == []
    assert rectangular.unmatched_cols == [1]
    assert rectangular.total_cost == pytest.approx(2.0)

    gated = linear_assignment(
        [[np.inf, np.inf], [np.inf, 1.0]],
    )
    assert gated.matches == [(1, 1)]
    assert gated.unmatched_rows == [0]
    assert gated.unmatched_cols == [0]
    assert gated.total_cost == pytest.approx(1.0)

    filtered = linear_assignment([[1.0, 5.0], [1.0, 2.0]], max_cost=1.5)
    assert filtered.matches == [(0, 0)]
    assert filtered.unmatched_rows == [1]
    assert filtered.unmatched_cols == [1]

    matches, unmatched_rows, unmatched_cols = linear_assignment(
        [[1.0, 2.0], [2.0, 1.0]]
    )
    assert matches == [(0, 0), (1, 1)]
    assert unmatched_rows == [] and unmatched_cols == []


def test_iou_cost_gating_and_empty_association() -> None:
    tracks = [(0.0, 0.0, 10.0, 10.0), (20.0, 0.0, 30.0, 10.0)]
    detections = [(5.0, 0.0, 15.0, 10.0)]
    ious = iou_matrix(tracks, detections)
    assert ious.shape == (2, 1)
    assert ious[:, 0] == pytest.approx([1.0 / 3.0, 0.0])

    matched = associate(tracks, detections, min_iou=0.2)
    assert matched.matches == [(0, 0)]
    assert matched.cost(0, 0) == pytest.approx(1.0 - 1.0 / 3.0)
    assert matched.unmatched_tracks == [1]

    rejected = associate(tracks, detections, min_iou=0.5)
    assert rejected.matches == []
    assert rejected.unmatched_tracks == [0, 1]
    assert rejected.unmatched_detections == [0]
    assert np.isinf(rejected.cost_matrix).all()

    empty = associate([], [(0, 0, 10, 10)], min_iou=0.2)
    assert empty.matches == []
    assert empty.unmatched_tracks == []
    assert empty.unmatched_detections == [0]


def test_lifecycle_tentative_confirmed_lost_recovery_and_deletion() -> None:
    state = LifecycleState(LifecyclePolicy(min_hits=3, max_lost_s=0.25))
    assert state.on_matched() is TrackLifecycle.TENTATIVE
    assert state.on_matched() is TrackLifecycle.TENTATIVE
    assert state.on_matched() is TrackLifecycle.CONFIRMED
    assert state.state is TrackLifecycle.CONFIRMED
    assert state.on_missed(0.1) is TrackLifecycle.LOST
    assert state.missed_time_s == pytest.approx(0.1)
    assert state.on_matched() is TrackLifecycle.CONFIRMED
    assert state.missed_time_s == 0.0
    assert state.on_missed(0.3) is TrackLifecycle.DELETED

    tentative = LifecycleState(LifecyclePolicy(min_hits=3, max_lost_s=1.0))
    tentative.on_matched()
    assert tentative.on_missed(0.1) is TrackLifecycle.DELETED
    with pytest.raises(RuntimeError, match="已删除"):
        tentative.on_matched()
    with pytest.raises(ValueError, match="dt"):
        tentative.on_missed(0.0)


def test_identity_accumulation_hysteresis_and_conflict_handling() -> None:
    config = IdentityConfig(
        decay=0.85,
        min_confidence=0.2,
        confirm_evidence=0.9,
        switch_margin=0.4,
        min_hits=2,
        conflict_margin=0.1,
        evidence_cap=5.0,
    )
    accumulator = IdentityAccumulator(config)
    assert accumulator.step({"R1": 1.0}) is None  # 单帧高置信度不确认
    assert accumulator.step({"R1": 1.0}) == "R1"
    assert accumulator.step({"R2": 0.99}) == "R1"  # 单帧冲突候选不能切换
    assert accumulator.step({"R2": 0.99}) == "R2"
    assert accumulator.score("R1") == 0.0

    conflict = IdentityAccumulator(config)
    assert conflict.step({"R3": 0.70, "R4": 0.66}) is None
    assert conflict.conflict_frames == 1
    assert conflict.scores == {}


def test_identity_manager_suppresses_duplicate_robot_id_across_tracks() -> None:
    manager = IdentityManager(IdentityConfig(min_hits=2, confirm_evidence=0.8))
    first = manager.update_frame(
        {1: {"R1": 0.95}, 2: {"R1": 0.75}},
        active_track_ids=[1, 2],
    )
    assert first == {1: None, 2: None}
    second = manager.update_frame(
        {1: {"R1": 0.95}, 2: {"R1": 0.75}},
        active_track_ids=[1, 2],
    )
    assert second[1] == "R1"
    assert second[2] is None
    assert list(second.values()).count("R1") == 1


def test_tracker_empty_frames_lifecycle_deletion_and_fresh_track_id() -> None:
    tracker = MultiObjectTracker(
        TrackerConfig(min_hits=3, max_lost_s=0.25, min_iou=0.2),
        identity_config=IdentityConfig(min_hits=2),
    )
    assert tracker.update([], timestamp_s=0.0, frame_id=0) == []
    assert tracker.update([], timestamp_s=0.05, frame_id=1) == []

    states = []
    for index, timestamp in enumerate((0.10, 0.20, 0.30), start=2):
        states = tracker.update(
            [_detection(150.0, "R3")],
            timestamp_s=timestamp,
            frame_id=index,
        )
        assert states[0].track_id == 1
        assert states[0].robot_id != states[0].track_id
    assert states[0].lifecycle == "confirmed"
    assert states[0].hits == 3
    assert states[0].robot_id == "R3"

    lost = tracker.update([], timestamp_s=0.40)[0]
    assert lost.lifecycle == "lost" and lost.missed_time_s == pytest.approx(0.1)
    still_lost = tracker.update([], timestamp_s=0.50)[0]
    assert still_lost.lifecycle == "lost"
    assert tracker.update([], timestamp_s=0.60) == []
    assert len(tracker.targets) == 0

    fresh = tracker.update([_detection(300.0, "R4")], timestamp_s=0.70)[0]
    assert fresh.track_id == 2
    assert fresh.lifecycle == "tentative"

    with pytest.raises(TrackingError, match="严格递增"):
        tracker.update([], timestamp_s=0.70)


def test_tracker_occlusion_predicts_only_and_recovers_same_track() -> None:
    tracker = MultiObjectTracker(
        TrackerConfig(min_hits=2, max_lost_s=0.5, min_iou=0.1),
        identity_config=IdentityConfig(min_hits=2),
    )
    detections = [_detection(140.0, "R3"), _detection(170.0, "R4")]
    first = tracker.update(detections, timestamp_s=0.0)
    second = tracker.update(detections, timestamp_s=0.1)
    assert [item.track_id for item in second] == [1, 2]
    assert [item.lifecycle for item in second] == ["confirmed", "confirmed"]
    assert [item.robot_id for item in second] == ["R3", "R4"]

    # 车辆 2 漏检但仍被车辆 1 遮挡：只预测，不产生新的匹配更新。
    occluded = tracker.update([detections[0]], timestamp_s=0.2)
    by_id = {item.track_id: item for item in occluded}
    assert by_id[2].matched_this_frame is False
    assert by_id[2].lifecycle == "lost"
    assert by_id[2].occluded is True
    assert by_id[2].missed_time_s == pytest.approx(0.1)
    assert by_id[2].hits == 2  # 遮挡期间没有重复 update

    recovered = tracker.update(detections, timestamp_s=0.3)
    by_id = {item.track_id: item for item in recovered}
    assert by_id[2].lifecycle == "confirmed"
    assert by_id[2].matched_this_frame is True
    assert by_id[2].occluded is False
    assert by_id[2].hits == 3
    assert by_id[2].robot_id == "R4"


def test_tracker_crossing_targets_keep_ids_and_identities() -> None:
    tracker = MultiObjectTracker(
        TrackerConfig(min_hits=2, max_lost_s=0.5, min_iou=0.1),
        box_config=BoxKalmanConfig(),
        identity_config=IdentityConfig(min_hits=2),
    )
    for frame, offset in enumerate(range(0, 161, 20)):
        right_cx = 100.0 + offset
        left_cx = 360.0 - offset
        detections = sorted(
            [
                _detection(right_cx, "R3"),
                _detection(left_cx, "R4"),
            ],
            key=lambda item: (item.bbox_xyxy[0] + item.bbox_xyxy[2]) / 2.0,
        )
        states = tracker.update(detections, timestamp_s=frame * 0.1)
        if frame >= 2:
            by_id = {item.track_id: item.robot_id for item in states}
            assert by_id == {1: "R3", 2: "R4"}


def test_tracker_duplicate_identity_is_never_output_for_two_tracks() -> None:
    tracker = MultiObjectTracker(
        TrackerConfig(min_hits=2, max_lost_s=0.5, min_iou=0.1),
        identity_config=IdentityConfig(min_hits=2),
    )
    detections = [_detection(140.0, "R1"), _detection(300.0, "R1")]
    tracker.update(detections, timestamp_s=0.0)
    states = tracker.update(detections, timestamp_s=0.1)
    robot_ids = [item.robot_id for item in states if item.robot_id is not None]
    assert robot_ids.count("R1") == 1
    assert len({item.track_id for item in states}) == 2


def test_occlusion_fraction_and_manager_mark_only_unmatched_overlaps() -> None:
    target = (20.0, 0.0, 100.0, 60.0)
    other = (0.0, 0.0, 80.0, 60.0)
    assert occlusion_fraction(target, other) == pytest.approx(0.75)
    manager = OcclusionManager()
    occluded = manager.update(
        {1: target, 2: other, 3: (300, 0, 380, 60)},
        matched_track_ids=[2],
    )
    assert occluded == {1}
