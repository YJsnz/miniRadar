from __future__ import annotations

import unittest

from core.types import TrackState, WorldMeasurement
from estimation.world_kalman import WorldKalmanConfig
from management.lifecycle import (
    LifecycleConfig,
    LifecyclePolicy,
    LifecycleState,
)
from management.occlusion import OcclusionConfig, OcclusionManager
from management.target import TargetManager


def _track(
    track_id: int = 1,
    *,
    matched: bool = True,
    missed_s: float = 0.0,
    robot_id: str | None = "R3",
    lifecycle: str = "confirmed",
) -> TrackState:
    return TrackState(
        track_id=track_id,
        bbox_xyxy=(100, 100, 200, 200),
        robot_id=robot_id,
        matched_this_frame=matched,
        age=10,
        missed_time_s=missed_s,
        lifecycle=lifecycle,
    )


def _measurement(
    xy: tuple[float, float],
    timestamp_s: float,
    *,
    track_id: int = 1,
    valid: bool = True,
    reason: str | None = None,
) -> WorldMeasurement:
    return WorldMeasurement(
        track_id=track_id,
        timestamp_s=timestamp_s,
        ground_uv=(150.0, 200.0),
        xy_m=xy,
        valid=valid,
        reject_reason=reason,
    )


class LifecycleAndOcclusionTests(unittest.TestCase):
    def test_lifecycle_transitions(self) -> None:
        policy = LifecyclePolicy(
            LifecycleConfig(
                min_hits=3,
                max_lost_s=0.2,
                tentative_max_age_s=0.15,
                confirmed_max_age_s=0.2,
            )
        )
        self.assertEqual(
            policy.next_state(
                LifecycleState.TENTATIVE,
                hits=1,
                age_s=0.1,
                matched_this_frame=False,
                missed_time_s=0.1,
            ),
            LifecycleState.TENTATIVE,
        )
        self.assertEqual(
            policy.next_state(
                LifecycleState.TENTATIVE,
                hits=1,
                age_s=0.2,
                matched_this_frame=False,
                missed_time_s=0.2,
            ),
            LifecycleState.DELETED,
        )
        self.assertEqual(
            policy.next_state(
                LifecycleState.TENTATIVE,
                hits=3,
                age_s=0.1,
                matched_this_frame=True,
                missed_time_s=0.0,
            ),
            LifecycleState.CONFIRMED,
        )
        self.assertEqual(
            policy.next_state(
                LifecycleState.CONFIRMED,
                hits=5,
                age_s=0.5,
                matched_this_frame=False,
                missed_time_s=0.1,
            ),
            LifecycleState.LOST,
        )
        self.assertEqual(
            policy.next_state(
                LifecycleState.LOST,
                hits=5,
                age_s=0.5,
                matched_this_frame=True,
                missed_time_s=0.0,
            ),
            LifecycleState.CONFIRMED,
        )
        self.assertEqual(
            policy.next_state(
                LifecycleState.CONFIRMED,
                hits=5,
                age_s=0.5,
                matched_this_frame=False,
                missed_time_s=0.3,
            ),
            LifecycleState.DELETED,
        )
        self.assertEqual(
            policy.next_state(
                LifecycleState.DELETED,
                hits=0,
                age_s=1.0,
                matched_this_frame=True,
                missed_time_s=0.0,
            ),
            LifecycleState.DELETED,
        )

    def test_occlusion_manager(self) -> None:
        manager = OcclusionManager(OcclusionConfig(max_predict_s=0.3))
        state = manager.observe_match(1, 0.0)
        self.assertFalse(state.occluded)
        state = manager.observe_miss(1, 0.2)
        self.assertTrue(state.occluded)
        self.assertFalse(state.expired)
        self.assertAlmostEqual(state.predicted_duration_s, 0.2)
        state = manager.observe_miss(1, 0.4)
        self.assertFalse(state.occluded)
        self.assertTrue(state.expired)
        state = manager.observe_match(1, 0.5)
        self.assertFalse(state.expired)
        manager.prune([2])
        self.assertIsNone(manager.state(1, 0.5))


class TargetManagerTests(unittest.TestCase):
    def _config(self, **overrides: object) -> WorldKalmanConfig:
        world = {
            "sigma_accel_mps2": [0.5, 0.5],
            "sigma_measurement_m": [0.05, 0.05],
            "initial_position_std_m": 0.2,
            "initial_velocity_std_mps": 2.0,
            "gate_mahalanobis_sq": 9.21,
            "max_predict_s": 0.3,
            "min_dt_s": 1e-6,
            "max_dt_s": 0.5,
            "reset_after_gap_s": 0.5,
        }
        world.update(overrides)
        return WorldKalmanConfig.from_mapping({"world": world})

    def test_measured_predicted_timeout_and_cleanup(self) -> None:
        manager = TargetManager(self._config(), map_width_m=8.0, map_height_m=8.0)
        targets = manager.step(
            [_track()],
            [_measurement((1.0, 1.0), 0.0)],
            0.0,
        )
        self.assertEqual(len(targets), 1)
        target = targets[0]
        self.assertEqual(target.xy_m, (1.0, 1.0))
        self.assertEqual(target.raw_xy_m, (1.0, 1.0))
        self.assertTrue(target.measurement_accepted)
        self.assertFalse(target.is_predicted)
        self.assertEqual(target.velocity_mps, (0.0, 0.0))
        self.assertEqual(target.covariance.shape, (4, 4))

        targets = manager.step(
            [_track()],
            [_measurement((1.05, 1.0), 0.05)],
            0.05,
        )
        self.assertTrue(targets[0].measurement_accepted)
        self.assertFalse(targets[0].is_predicted)

        targets = manager.step([_track(matched=False, missed_s=0.05)], [], 0.10)
        self.assertTrue(targets[0].is_predicted)
        self.assertIsNone(targets[0].raw_xy_m)
        self.assertFalse(targets[0].measurement_present)
        self.assertIsNotNone(targets[0].xy_m)
        self.assertIsNone(targets[0].reject_reason)

        targets = manager.step([_track(matched=False, missed_s=0.35)], [], 0.40)
        self.assertIsNone(targets[0].xy_m)
        self.assertIsNone(targets[0].velocity_mps)
        self.assertEqual(targets[0].reject_reason, "prediction_timeout")
        self.assertGreater(targets[0].prediction_age_s, 0.3)

        manager.step([], [], 0.45)
        self.assertFalse(manager.estimator.has_filter(1))
        self.assertEqual(manager.history(1), [])

    def test_outlier_gate_keeps_prediction_and_records_raw(self) -> None:
        config = self._config(gate_mahalanobis_sq=5.0, max_predict_s=0.5)
        manager = TargetManager(config)
        for index in range(6):
            t = index * 0.05
            manager.step(
                [_track()],
                [_measurement((1.0 + 0.1 * t, 1.0), t)],
                t,
            )
        targets = manager.step(
            [_track()],
            [_measurement((7.5, 7.5), 0.30)],
            0.30,
        )
        target = targets[0]
        self.assertTrue(target.measurement_present)
        self.assertFalse(target.measurement_accepted)
        self.assertEqual(target.reject_reason, "mahalanobis_gate")
        self.assertEqual(target.raw_xy_m, (7.5, 7.5))
        self.assertIsNotNone(target.xy_m)
        self.assertLess(target.xy_m[0], 2.0)
        self.assertLess(target.xy_m[1], 2.0)
        self.assertTrue(target.is_predicted)
        self.assertGreater(target.mahalanobis_sq or 0.0, 5.0)

    def test_invalid_measurement_and_no_duplicate_filter_update(self) -> None:
        manager = TargetManager(self._config())
        manager.step([_track()], [_measurement((1.0, 1.0), 0.0)], 0.0)
        filter_obj = manager.estimator.get_filter(1)
        assert filter_obj is not None
        updates = filter_obj.update_count
        for index in range(1, 4):
            t = index * 0.05
            targets = manager.step(
                [_track(matched=False, missed_s=t)],
                [],
                t,
            )
            self.assertTrue(targets[0].is_predicted)
        self.assertEqual(filter_obj.update_count, updates)

        targets = manager.step(
            [_track()],
            [
                _measurement(
                    (7.9, 7.5),
                    0.20,
                    valid=False,
                    reason="outside_field",
                )
            ],
            0.20,
        )
        self.assertFalse(targets[0].measurement_accepted)
        self.assertEqual(targets[0].reject_reason, "outside_field")
        self.assertIsNone(targets[0].raw_xy_m)
        self.assertEqual(filter_obj.update_count, updates)


if __name__ == "__main__":
    unittest.main()
