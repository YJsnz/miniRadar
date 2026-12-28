from __future__ import annotations

import numpy as np
import pytest

from core.config import WorldKalmanConfig
from core.types import TrackState, WorldMeasurement
from estimation import WorldEstimator, WorldKalmanFilter, WorldTrackEstimator
from tool.kalman_debug.simulator import apply_world_filter, simulate


def _measurement(
    xy: tuple[float, float] | None,
    timestamp_s: float,
    *,
    track_id: int = 1,
    valid: bool = True,
    reason: str | None = None,
) -> WorldMeasurement:
    return WorldMeasurement(
        track_id=track_id,
        timestamp_s=timestamp_s,
        ground_uv=(100.0, 200.0),
        xy_m=xy,
        valid=valid,
        reject_reason=reason,
    )


def _track(track_id: int = 1, robot_id: str = "R3") -> TrackState:
    return TrackState(
        track_id=track_id,
        bbox_xyxy=(100.0, 100.0, 180.0, 160.0),
        robot_id=robot_id,
        matched_this_frame=True,
        age=5,
        missed_time_s=0.0,
        hits=3,
        lifecycle="confirmed",
    )


def test_world_kalman_initialization_prediction_and_covariance() -> None:
    config = WorldKalmanConfig(
        sigma_accel_mps2=(2.0, 1.0),
        sigma_measurement_m=(0.1, 0.2),
        initial_position_std_m=0.3,
        initial_velocity_std_mps=2.5,
    )
    kalman = WorldKalmanFilter((1.0, 2.0), config)
    assert kalman.state.shape == (4,)
    assert kalman.state == pytest.approx([1.0, 2.0, 0.0, 0.0])
    assert np.diag(kalman.covariance) == pytest.approx(
        [0.09, 0.09, 6.25, 6.25]
    )

    transition = kalman.transition_matrix(0.2)
    assert np.allclose(
        transition,
        [[1, 0, 0.2, 0], [0, 1, 0, 0.2], [0, 0, 1, 0], [0, 0, 0, 1]],
    )
    predicted = kalman.predict(0.2)
    expected_covariance = (
        transition @ np.diag([0.09, 0.09, 6.25, 6.25]) @ transition.T
        + kalman.process_noise(0.2)
    )
    assert predicted == pytest.approx([1.0, 2.0, 0.0, 0.0])
    assert kalman.covariance == pytest.approx(expected_covariance)
    assert np.allclose(kalman.covariance, kalman.covariance.T)
    assert np.linalg.eigvalsh(kalman.covariance).min() >= -1e-10

    with pytest.raises(ValueError, match="dt"):
        kalman.predict(0.0)
    with pytest.raises(ValueError, match="dt"):
        kalman.predict(float("nan"))


def test_world_kalman_update_uses_joseph_and_symmetric_covariance() -> None:
    config = WorldKalmanConfig(
        sigma_accel_mps2=(0.5, 0.5),
        sigma_measurement_m=(0.05, 0.05),
    )
    kalman = WorldKalmanFilter((1.0, 1.0), config)
    previous_trace = float(np.trace(kalman.covariance))
    kalman.predict(0.1)
    result = kalman.update_xy((1.04, 0.98))

    assert result.accepted is True
    assert result.reason is None
    assert result.estimated_xy_m == pytest.approx(kalman.xy_m)
    assert result.gain.shape == (4, 2)
    assert result.innovation_m == pytest.approx((0.04, -0.02))
    assert result.mahalanobis_sq >= 0.0
    assert np.allclose(kalman.covariance, kalman.covariance.T)
    assert np.linalg.eigvalsh(kalman.covariance).min() >= -1e-10
    assert np.trace(kalman.covariance) < previous_trace
    assert np.isfinite(kalman.state).all()


def test_mahalanobis_gate_rejects_outlier_without_mutating_prediction() -> None:
    config = WorldKalmanConfig(
        sigma_accel_mps2=(0.1, 0.1),
        sigma_measurement_m=(0.05, 0.05),
        gate_mahalanobis_sq=9.21,
    )
    kalman = WorldKalmanFilter((1.0, 1.0), config)
    for index in range(1, 15):
        kalman.predict(0.05)
        kalman.update_xy((1.0 + 0.01 * index, 1.0))
    kalman.predict(0.05)
    predicted_state = kalman.state
    predicted_covariance = kalman.covariance
    predicted_xy = kalman.xy_m

    rejected = kalman.update_xy((4.0, -3.0))
    assert rejected.accepted is False
    assert rejected.reason is not None and "超过门限" in rejected.reason
    assert rejected.mahalanobis_sq > 9.21
    assert rejected.estimated_xy_m == pytest.approx(predicted_xy)
    assert kalman.state == pytest.approx(predicted_state)
    assert kalman.covariance == pytest.approx(predicted_covariance)
    assert rejected.gain.shape == (4, 2)


def test_occlusion_prediction_timeout_and_recovery_reinitialization() -> None:
    config = WorldKalmanConfig(
        sigma_accel_mps2=(0.5, 0.5),
        sigma_measurement_m=(0.05, 0.05),
        max_predict_s=0.25,
    )
    estimator = WorldTrackEstimator(track_id=1, config=config)
    initial = estimator.step(_measurement((1.0, 1.0), 0.0), 0.0)
    updated = estimator.step(_measurement((1.1, 1.0), 0.1), 0.1)
    assert initial.measurement_accepted is True
    assert updated.measurement_accepted is True
    accepted_covariance = updated.covariance
    assert accepted_covariance is not None

    predicted_1 = estimator.step(None, 0.2)
    predicted_2 = estimator.step(None, 0.3)
    assert predicted_1.raw_xy_m is None
    assert predicted_1.xy_m is not None and predicted_1.is_predicted is True
    assert predicted_1.lifecycle == "lost"
    assert predicted_2.missed_time_s == pytest.approx(0.2)
    assert predicted_2.prediction_timed_out is False

    timed_out = estimator.step(None, 0.4)
    assert timed_out.missed_time_s == pytest.approx(0.3)
    assert timed_out.prediction_timed_out is True
    assert timed_out.xy_m is None and timed_out.velocity_mps is None
    assert timed_out.covariance is not None  # 诊断协方差保留，不输出有效位置

    invalid = estimator.step(
        _measurement(None, 0.5, valid=False, reason="画面外"),
        0.5,
    )
    assert invalid.xy_m is None and invalid.raw_xy_m is None
    assert invalid.reject_reason == "画面外"

    recovered = estimator.step(_measurement((2.0, 2.0), 0.6), 0.6)
    assert recovered.reinitialized is True
    assert recovered.measurement_accepted is True
    assert recovered.is_predicted is False
    assert recovered.lifecycle == "confirmed"
    assert recovered.raw_xy_m == pytest.approx((2.0, 2.0))
    assert recovered.xy_m == pytest.approx((2.0, 2.0))
    assert recovered.velocity_mps == pytest.approx((0.0, 0.0))
    assert recovered.covariance == pytest.approx(
        np.diag([config.initial_position_std_m**2] * 2
                + [config.initial_velocity_std_mps**2] * 2)
    )


def test_gate_rejected_raw_is_kept_but_not_used_to_update_state() -> None:
    config = WorldKalmanConfig(
        sigma_accel_mps2=(0.1, 0.1),
        sigma_measurement_m=(0.05, 0.05),
        max_predict_s=0.5,
    )
    estimator = WorldTrackEstimator(7, config)
    for index in range(12):
        timestamp = index * 0.05
        estimator.step(_measurement((1.0, 1.0), timestamp, track_id=7), timestamp)
    before = estimator.filter
    assert before is not None
    before_state = before.state
    rejected = estimator.step(
        _measurement((5.0, -4.0), 0.6, track_id=7),
        0.6,
    )
    assert rejected.gate_rejected is True
    assert rejected.measurement_accepted is False
    assert rejected.raw_xy_m == pytest.approx((5.0, -4.0))
    assert rejected.xy_m is not None
    assert rejected.xy_m[0] < 1.5 and rejected.xy_m[1] > 0.5
    assert rejected.is_predicted is True


def test_variable_dt_constant_velocity_tracking() -> None:
    config = WorldKalmanConfig(
        sigma_accel_mps2=(0.05, 0.05),
        sigma_measurement_m=(0.02, 0.02),
        initial_position_std_m=0.2,
        initial_velocity_std_mps=1.0,
        gate_mahalanobis_sq=20.0,
    )
    estimator = WorldTrackEstimator(1, config)
    timestamps = [0.0, 0.04, 0.11, 0.23, 0.31, 0.48, 0.62, 0.81, 1.0]
    final = None
    for timestamp in timestamps:
        truth = (1.0 + 0.5 * timestamp, 2.0 - 0.25 * timestamp)
        final = estimator.step(_measurement(truth, timestamp), timestamp)
    assert final is not None and final.xy_m is not None
    assert final.xy_m == pytest.approx((1.5, 1.75), abs=0.05)
    assert final.velocity_mps == pytest.approx((0.5, -0.25), abs=0.1)
    assert final.is_predicted is False


def test_world_estimator_uses_only_world_measurement_not_predicted_bbox() -> None:
    estimator = WorldEstimator(
        WorldKalmanConfig(
            sigma_measurement_m=(0.05, 0.05),
            max_predict_s=0.5,
        )
    )
    track = _track()
    states = estimator.update(
        [_measurement((1.0, 1.0), 0.0)],
        [track],
        0.0,
    )
    assert states[0].raw_xy_m == pytest.approx((1.0, 1.0))
    assert states[0].xy_m == pytest.approx((1.0, 1.0))
    assert states[0].is_predicted is False

    # 跟踪框可以变化或来自预测，但没有有效世界测量时只能输出预测且 raw 必须为空。
    predicted_track = TrackState(
        track_id=1,
        bbox_xyxy=(900.0, 700.0, 1000.0, 800.0),
        robot_id="R3",
        matched_this_frame=False,
        age=2,
        missed_time_s=0.1,
        hits=1,
        lifecycle="lost",
    )
    predicted = estimator.update(
        [_measurement(None, 0.1, valid=False, reason="遮挡")],
        [predicted_track],
        0.1,
    )[0]
    assert predicted.raw_xy_m is None
    assert predicted.xy_m == pytest.approx((1.0, 1.0), abs=0.1)
    assert predicted.xy_m != pytest.approx((9.5, 7.5))
    assert predicted.is_predicted is True
    assert predicted.lifecycle == "lost"

    estimator.remove_track(1)
    assert 1 not in estimator.tracks
    with pytest.raises(ValueError, match="时间戳"):
        estimator.update([_measurement((1.0, 1.0), 0.5)], [track], 0.2)


def test_kalman_debug_apply_filter_produces_diagnostics_and_gate_results() -> None:
    config = WorldKalmanConfig(
        sigma_accel_mps2=(1.0, 1.0),
        sigma_measurement_m=(0.1, 0.1),
        gate_mahalanobis_sq=9.21,
        max_predict_s=0.5,
    )
    records = simulate(
        count=120,
        dt=0.05,
        noise_m=0.05,
        outlier_every=20,
        occlusion_every=35,
        seed=2027,
    )
    filtered = apply_world_filter(records, config)
    assert len(filtered) == len(records)
    assert all("estimated_x_m" in row for row in filtered)
    assert all("innovation_mahalanobis_sq" in row for row in filtered)
    assert any(row["gate_rejected"] is True for row in filtered)
    assert any(row["is_predicted"] is True for row in filtered)
    assert all(
        row["raw_x_m"] in ("", None)
        for row in filtered
        if row["is_occluded"]
    )
