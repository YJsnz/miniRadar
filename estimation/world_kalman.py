"""世界坐标 4 维卡尔曼滤波。

状态为 ``x=[X, Y, Vx, Vy]^T``（位置米、速度米/秒），观测为
``z=[Xm, Ym]^T``（米）。过程采用每步独立随机加速度模型，协方差使用 Joseph
形式更新并对称化；卡尔曼增益通过线性方程求解，不显式计算矩阵逆。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from core.config import WorldKalmanConfig


STATE_DIM = 4
MEASUREMENT_DIM = 2


def _finite_xy(value: Any, label: str = "xy_m") -> NDArray[np.float64]:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{label} 必须是 (X, Y) 米制坐标")
    result: list[float] = []
    for index, item in enumerate(value):
        if isinstance(item, bool):
            raise ValueError(f"{label}[{index}] 必须是有限数值")
        try:
            number = float(item)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{label}[{index}] 必须是有限数值") from error
        if not math.isfinite(number):
            raise ValueError(f"{label}[{index}] 必须是有限数值")
        result.append(number)
    return np.asarray(result, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class KalmanUpdateResult:
    """一次世界测量门控/更新的完整诊断。"""

    accepted: bool
    reason: str | None
    predicted_xy_m: tuple[float, float]
    estimated_xy_m: tuple[float, float]
    innovation_m: tuple[float, float]
    mahalanobis_sq: float
    gate_mahalanobis_sq: float
    gain: NDArray[np.float64]


class WorldKalmanFilter:
    """单条轨迹的 ``[X, Y, Vx, Vy]`` 世界坐标卡尔曼滤波器。"""

    def __init__(
        self,
        initial_xy_m: Any,
        config: WorldKalmanConfig | None = None,
    ) -> None:
        self.config = config or WorldKalmanConfig()
        initial = _finite_xy(initial_xy_m, "initial_xy_m")
        self._state = np.zeros(STATE_DIM, dtype=np.float64)
        self._state[:2] = initial
        self._covariance = self._initial_covariance()
        self._measurement_matrix = np.zeros(
            (MEASUREMENT_DIM, STATE_DIM), dtype=np.float64
        )
        self._measurement_matrix[:, :2] = np.eye(MEASUREMENT_DIM)
        self._measurement_noise = np.diag(
            [
                self.config.sigma_measurement_m[0] ** 2,
                self.config.sigma_measurement_m[1] ** 2,
            ]
        ).astype(np.float64)
        self._last_gain = np.zeros(
            (STATE_DIM, MEASUREMENT_DIM), dtype=np.float64
        )
        self._last_innovation = np.zeros(MEASUREMENT_DIM, dtype=np.float64)
        self._last_mahalanobis_sq = 0.0
        self._last_update_result: KalmanUpdateResult | None = None

    def _initial_covariance(self) -> NDArray[np.float64]:
        cfg = self.config
        return np.diag(
            [
                cfg.initial_position_std_m**2,
                cfg.initial_position_std_m**2,
                cfg.initial_velocity_std_mps**2,
                cfg.initial_velocity_std_mps**2,
            ]
        ).astype(np.float64)

    @property
    def state(self) -> NDArray[np.float64]:
        return self._state.copy()

    @property
    def covariance(self) -> NDArray[np.float64]:
        return self._covariance.copy()

    @property
    def xy_m(self) -> tuple[float, float]:
        return (float(self._state[0]), float(self._state[1]))

    @property
    def velocity_mps(self) -> tuple[float, float]:
        return (float(self._state[2]), float(self._state[3]))

    @property
    def last_gain(self) -> NDArray[np.float64]:
        return self._last_gain.copy()

    @property
    def last_innovation(self) -> NDArray[np.float64]:
        return self._last_innovation.copy()

    @property
    def last_mahalanobis_sq(self) -> float:
        return float(self._last_mahalanobis_sq)

    @property
    def last_update_result(self) -> KalmanUpdateResult | None:
        return self._last_update_result

    def transition_matrix(self, dt: float) -> NDArray[np.float64]:
        matrix = np.eye(STATE_DIM, dtype=np.float64)
        matrix[0, 2] = dt
        matrix[1, 3] = dt
        return matrix

    def process_noise(self, dt: float) -> NDArray[np.float64]:
        """返回 ``Q=G diag(sigma_ax², sigma_ay²) G^T``。"""

        acceleration = np.asarray(
            [
                [dt * dt / 2.0, 0.0],
                [0.0, dt * dt / 2.0],
                [dt, 0.0],
                [0.0, dt],
            ],
            dtype=np.float64,
        )
        noise = np.diag(
            [
                self.config.sigma_accel_mps2[0] ** 2,
                self.config.sigma_accel_mps2[1] ** 2,
            ]
        )
        return acceleration @ noise @ acceleration.T

    def predict(self, dt: float) -> NDArray[np.float64]:
        """按可变间隔 ``dt`` 秒预测一次。"""

        if (
            isinstance(dt, bool)
            or not isinstance(dt, (int, float))
            or not math.isfinite(float(dt))
            or dt <= 0.0
        ):
            raise ValueError("dt 必须是有限正数")
        dt = float(dt)
        transition = self.transition_matrix(dt)
        self._state = transition @ self._state
        self._covariance = (
            transition @ self._covariance @ transition.T + self.process_noise(dt)
        )
        self._covariance = (self._covariance + self._covariance.T) / 2.0
        if not np.isfinite(self._state).all() or not np.isfinite(self._covariance).all():
            raise FloatingPointError("WorldKalman 预测产生非有限数值")
        return self.state

    def reinitialize(self, xy_m: Any) -> NDArray[np.float64]:
        """丢失恢复后以新测量重新初始化：位置给定、速度归零、协方差回 P0。"""

        initial = _finite_xy(xy_m, "reinitialize_xy_m")
        self._state = np.zeros(STATE_DIM, dtype=np.float64)
        self._state[:2] = initial
        self._covariance = self._initial_covariance()
        self._last_gain = np.zeros(
            (STATE_DIM, MEASUREMENT_DIM), dtype=np.float64
        )
        self._last_innovation = np.zeros(MEASUREMENT_DIM, dtype=np.float64)
        self._last_mahalanobis_sq = 0.0
        self._last_update_result = None
        return self.state

    def update_xy(
        self,
        measured_xy_m: Any,
        *,
        gate_mahalanobis_sq: float | None = None,
    ) -> KalmanUpdateResult:
        """用当前帧真实世界测量更新；马氏门控失败时保持预测状态不变。"""

        measurement = _finite_xy(measured_xy_m, "measured_xy_m")
        threshold = (
            self.config.gate_mahalanobis_sq
            if gate_mahalanobis_sq is None
            else gate_mahalanobis_sq
        )
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(float(threshold))
            or threshold < 0.0
        ):
            raise ValueError("gate_mahalanobis_sq 必须是非负有限数值")
        threshold = float(threshold)

        H = self._measurement_matrix
        predicted_xy = self.xy_m
        innovation = measurement - H @ self._state
        S = H @ self._covariance @ H.T + self._measurement_noise
        PHt = self._covariance @ H.T
        try:
            gain = np.linalg.solve(S, PHt.T).T
            whitened_innovation = np.linalg.solve(S, innovation)
        except np.linalg.LinAlgError as error:
            raise FloatingPointError("WorldKalman 新息协方差奇异") from error
        mahalanobis_sq = float(innovation @ whitened_innovation)
        if not math.isfinite(mahalanobis_sq):
            raise FloatingPointError("WorldKalman 马氏距离不是有限数值")
        self._last_gain = gain
        self._last_innovation = innovation
        self._last_mahalanobis_sq = mahalanobis_sq

        if mahalanobis_sq > threshold:
            result = KalmanUpdateResult(
                accepted=False,
                reason=(
                    f"马氏距离 {mahalanobis_sq:.3f} 超过门限 {threshold:.3f}"
                ),
                predicted_xy_m=predicted_xy,
                estimated_xy_m=predicted_xy,
                innovation_m=(float(innovation[0]), float(innovation[1])),
                mahalanobis_sq=mahalanobis_sq,
                gate_mahalanobis_sq=threshold,
                gain=gain.copy(),
            )
            self._last_update_result = result
            return result

        self._state = self._state + gain @ innovation
        identity = np.eye(STATE_DIM, dtype=np.float64)
        I_KH = identity - gain @ H
        self._covariance = (
            I_KH @ self._covariance @ I_KH.T
            + gain @ self._measurement_noise @ gain.T
        )
        self._covariance = (self._covariance + self._covariance.T) / 2.0
        if not np.isfinite(self._state).all() or not np.isfinite(self._covariance).all():
            raise FloatingPointError("WorldKalman 更新产生非有限数值")
        result = KalmanUpdateResult(
            accepted=True,
            reason=None,
            predicted_xy_m=predicted_xy,
            estimated_xy_m=self.xy_m,
            innovation_m=(float(innovation[0]), float(innovation[1])),
            mahalanobis_sq=mahalanobis_sq,
            gate_mahalanobis_sq=threshold,
            gain=gain.copy(),
        )
        self._last_update_result = result
        return result
