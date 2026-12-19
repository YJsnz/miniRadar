from __future__ import annotations

import unittest

import numpy as np

from estimation.estimator import EstimatorError, WorldEstimator
from estimation.world_kalman import (
    WorldKalmanConfig,
    WorldKalmanError,
    WorldKalmanFilter,
)
from tracking.box_kalman import BoxKalmanConfig, BoxKalmanError, BoxKalmanFilter


class BoxKalmanTests(unittest.TestCase):
    def test_box_kalman_constant_velocity_and_covariance(self) -> None:
        config = BoxKalmanConfig(
            sigma_accel_px_s2=20.0,
            measurement_std_px=1.0,
            initial_velocity_std_px_s=50.0,
        )
        kf = BoxKalmanFilter(config)
        kf.initialize_bbox((100.0, 200.0, 200.0, 300.0))
        dt = 0.05
        for step in range(1, 30):
            predicted = kf.predict(dt)
            self.assertTrue(np.isfinite(predicted).all())
            x_shift = 20.0 * dt * step
            y_shift = -5.0 * dt * step
            observation = (
                100.0 + x_shift,
                200.0 + y_shift,
                200.0 + x_shift,
                300.0 + y_shift,
            )
            kf.update_bbox(observation)
            covariance = kf.covariance
            np.testing.assert_allclose(covariance, covariance.T, atol=1e-10)
            self.assertGreaterEqual(np.linalg.eigvalsh(covariance).min(), -1e-8)
        state = kf.state
        self.assertAlmostEqual(state[4], 20.0, delta=3.0)
        self.assertAlmostEqual(state[5], -5.0, delta=3.0)
        self.assertAlmostEqual(state[2], 100.0, delta=2.0)
        self.assertAlmostEqual(state[3], 100.0, delta=2.0)

    def test_box_kalman_invalid_dt_and_size_constraints(self) -> None:
        kf = BoxKalmanFilter()
        kf.initialize_bbox((10, 10, 20, 20))
        with self.assertRaises((BoxKalmanError, ValueError)):
            kf.predict(0.0)
        with self.assertRaises((BoxKalmanError, ValueError)):
            kf.predict(-0.1)
        kf.initialize([10.0, 10.0, 0.1, 0.1])
        kf.predict(0.1)
        self.assertGreaterEqual(kf.state[2], kf.config.min_width_px)
        self.assertGreaterEqual(kf.state[3], kf.config.min_height_px)
        self.assertTrue(np.isfinite(kf.state).all())


class WorldKalmanTests(unittest.TestCase):
    def _config(self, **overrides: object) -> WorldKalmanConfig:
        base = {
            "sigma_accel_mps2": [0.5, 0.5],
            "sigma_measurement_m": [0.03, 0.03],
            "initial_position_std_m": 0.2,
            "initial_velocity_std_mps": 2.0,
            "gate_mahalanobis_sq": 9.21,
            "max_predict_s": 0.5,
            "min_dt_s": 1e-6,
            "max_dt_s": 0.5,
            "reset_after_gap_s": 0.5,
        }
        base.update(overrides)
        return WorldKalmanConfig.from_mapping({"world": base})

    def test_world_kalman_constant_velocity_and_psd(self) -> None:
        kf = WorldKalmanFilter(self._config())
        dt = 0.05
        for index in range(80):
            t = index * dt
            truth = np.array([1.0 + 2.0 * t, 2.0 - 1.0 * t])
            noise = 0.005 * np.array(
                [np.sin(index * 0.7), np.cos(index * 1.1)]
            )
            update = kf.step(t, truth + noise)
            self.assertTrue(update.accepted)
            cov = kf.covariance
            np.testing.assert_allclose(cov, cov.T, atol=1e-10)
            self.assertGreaterEqual(np.linalg.eigvalsh(cov).min(), -1e-8)
        t = 79 * dt
        truth = np.array([1.0 + 2.0 * t, 2.0 - 1.0 * t])
        np.testing.assert_allclose(kf.position, truth, atol=0.05)
        np.testing.assert_allclose(kf.velocity, [2.0, -1.0], atol=0.15)

    def test_world_kalman_variable_dt(self) -> None:
        kf = WorldKalmanFilter(self._config())
        t = 0.0
        truth = np.array([0.5 + 1.5 * t, 1.0 + 0.5 * t])
        kf.initialize(t, truth)
        for dt in (0.02, 0.04, 0.03, 0.05, 0.01, 0.04, 0.03):
            t += dt
            truth = np.array([0.5 + 1.5 * t, 1.0 + 0.5 * t])
            update = kf.step(t, truth)
            self.assertTrue(update.accepted)
        np.testing.assert_allclose(kf.position, truth, atol=0.03)
        np.testing.assert_allclose(kf.velocity, [1.5, 0.5], atol=0.1)

    def test_world_kalman_outlier_gate_does_not_update_state(self) -> None:
        kf = WorldKalmanFilter(self._config(gate_mahalanobis_sq=5.0))
        kf.initialize(0.0, (0.0, 0.0))
        kf.predict(0.1)
        state_before = kf.state
        cov_before = kf.covariance
        update = kf.update((5.0, 5.0), gate=True)
        self.assertFalse(update.accepted)
        self.assertEqual(update.reason, "mahalanobis_gate")
        self.assertGreater(update.mahalanobis_sq or 0.0, 5.0)
        np.testing.assert_allclose(kf.state, state_before)
        np.testing.assert_allclose(kf.covariance, cov_before)

    def test_world_kalman_occlusion_predict_only(self) -> None:
        kf = WorldKalmanFilter(self._config())
        kf.initialize(0.0, (0.0, 0.0))
        kf.predict(0.05)
        kf.update((0.1, 0.0))
        update_count = kf.update_count
        state_before = kf.state
        for index in range(1, 7):
            t = 0.05 + index * 0.05
            result = kf.step(t, None)
            self.assertTrue(result.predicted_only)
            self.assertFalse(result.accepted)
        self.assertEqual(kf.update_count, update_count)
        self.assertGreater(kf.state[0], state_before[0])
        self.assertAlmostEqual(kf.prediction_age_s(0.35), 0.30, places=9)
        self.assertTrue(kf.within_prediction_limit(0.35))
        kf.step(0.65, None)
        self.assertFalse(kf.within_prediction_limit(0.65))

    def test_world_kalman_invalid_dt_and_duplicate_predict(self) -> None:
        kf = WorldKalmanFilter(self._config(max_dt_s=0.2))
        kf.initialize(1.0, (0.0, 0.0))
        with self.assertRaises(WorldKalmanError):
            kf.predict(1.0)
        with self.assertRaises(WorldKalmanError):
            kf.predict(0.9)
        with self.assertRaises(WorldKalmanError):
            kf.predict(1.5)
        kf.predict(1.1)
        with self.assertRaises(WorldKalmanError):
            kf.predict(1.1)
        with self.assertRaises(WorldKalmanError):
            kf.step(1.1, (0.0, 0.0))

    def test_world_estimator_gap_reset_and_prune(self) -> None:
        config = self._config(max_predict_s=0.2, max_dt_s=0.2, reset_after_gap_s=0.2)
        estimator = WorldEstimator(config)
        outcome = estimator.update_measurement(1, 0.0, (1.0, 1.0))
        self.assertTrue(outcome.initialized)
        self.assertTrue(estimator.has_filter(1))
        estimator.predict(1, 0.1)
        outcome = estimator.update_measurement(1, 0.1, (1.1, 1.0))
        self.assertTrue(outcome.accepted)
        # 长间隔会清理旧滤波器，下一次有效测量重新初始化。
        self.assertIsNone(estimator.predict(1, 1.0))
        self.assertFalse(estimator.has_filter(1))
        outcome = estimator.update_measurement(1, 1.0, (3.0, 1.5))
        self.assertTrue(outcome.initialized)
        self.assertAlmostEqual(estimator.get_filter(1).velocity[0], 0.0)

        estimator.update_measurement(2, 1.0, (2.0, 2.0))
        removed = estimator.prune([2])
        self.assertEqual(removed, [1])
        self.assertEqual(estimator.active_ids, (2,))

    def test_world_estimator_prediction_timeout_and_no_duplicate_update(self) -> None:
        config = self._config(max_predict_s=0.2, max_dt_s=0.2, reset_after_gap_s=0.2)
        estimator = WorldEstimator(config)
        estimator.update_measurement(1, 0.0, (1.0, 1.0))
        estimator.update_measurement(1, 0.05, (1.0, 1.0))
        with self.assertRaises(EstimatorError):
            estimator.update_measurement(1, 0.05, (1.0, 1.0))
        estimator.predict(1, 0.1)
        snapshot = estimator.estimate(1, 0.1)
        self.assertTrue(snapshot.valid)
        self.assertTrue(snapshot.is_predicted)
        estimator.predict(1, 0.15)
        estimator.predict(1, 0.2)
        estimator.predict(1, 0.25)
        estimator.predict(1, 0.3)
        snapshot = estimator.estimate(1, 0.3)
        self.assertFalse(snapshot.valid)
        self.assertIsNone(snapshot.xy_m)
        self.assertEqual(snapshot.reason, "prediction_timeout")


if __name__ == "__main__":
    unittest.main()
