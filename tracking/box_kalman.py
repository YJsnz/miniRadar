"""8 维边界框卡尔曼滤波。

状态向量按恒定速度模型排列：
``x = [cx, cy, w, h, v_cx, v_cy, v_w, v_h]^T``，其中位置/尺寸单位为像素，
对应速度单位为像素/秒。观测仅包含前四维 ``z=[cx, cy, w, h]^T``。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from core.config import BoxKalmanConfig


STATE_DIM = 8
MEASUREMENT_DIM = 4
MIN_BOX_SIZE_PX = 1e-6


def xyxy_to_cxcywh(bbox_xyxy: Any) -> NDArray[np.float64]:
    """把 ``(x1, y1, x2, y2)`` 转为 ``(cx, cy, w, h)``。"""

    if isinstance(bbox_xyxy, np.ndarray):
        bbox_xyxy = bbox_xyxy.tolist()
    if not isinstance(bbox_xyxy, (list, tuple)) or len(bbox_xyxy) != 4:
        raise ValueError("bbox_xyxy 必须是 (x1, y1, x2, y2)")
    values: list[float] = []
    for index, item in enumerate(bbox_xyxy):
        if isinstance(item, bool):
            raise ValueError(f"bbox_xyxy[{index}] 必须是有限数值")
        try:
            number = float(item)
        except (TypeError, ValueError) as error:
            raise ValueError(f"bbox_xyxy[{index}] 必须是有限数值") from error
        if not math.isfinite(number):
            raise ValueError(f"bbox_xyxy[{index}] 必须是有限数值")
        values.append(number)
    x1, y1, x2, y2 = values
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox_xyxy 必须满足 x2 > x1 且 y2 > y1")
    return np.asarray(
        [(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1],
        dtype=np.float64,
    )


def cxcywh_to_xyxy(box_cxcywh: Any) -> tuple[float, float, float, float]:
    """把 ``(cx, cy, w, h)`` 转为合法的正尺寸 ``(x1, y1, x2, y2)``。"""

    values = np.asarray(box_cxcywh, dtype=np.float64).reshape(-1)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("box_cxcywh 必须是四个有限数值")
    cx, cy, width, height = (float(value) for value in values)
    if width <= 0 or height <= 0:
        raise ValueError("box_cxcywh 的宽高必须大于 0")
    return (
        cx - width / 2.0,
        cy - height / 2.0,
        cx + width / 2.0,
        cy + height / 2.0,
    )


class BoxKalmanFilter:
    """单条轨迹的 8 维恒定速度卡尔曼滤波器。"""

    def __init__(
        self,
        initial_bbox_xyxy: Any,
        config: BoxKalmanConfig | None = None,
    ) -> None:
        self.config = config or BoxKalmanConfig()
        self._state = np.zeros(STATE_DIM, dtype=np.float64)
        self._state[:4] = xyxy_to_cxcywh(initial_bbox_xyxy)
        self._state[4:] = 0.0

        cfg = self.config
        self._covariance = np.diag(
            [
                cfg.initial_position_std_px**2,
                cfg.initial_position_std_px**2,
                cfg.initial_size_std_px**2,
                cfg.initial_size_std_px**2,
                cfg.initial_velocity_std_px_s**2,
                cfg.initial_velocity_std_px_s**2,
                cfg.initial_size_velocity_std_px_s**2,
                cfg.initial_size_velocity_std_px_s**2,
            ]
        ).astype(np.float64)
        self._measurement_matrix = np.zeros(
            (MEASUREMENT_DIM, STATE_DIM), dtype=np.float64
        )
        self._measurement_matrix[:, :4] = np.eye(MEASUREMENT_DIM)
        self._measurement_noise = np.diag(
            [
                cfg.sigma_measurement_px[0] ** 2,
                cfg.sigma_measurement_px[1] ** 2,
                cfg.sigma_size_measurement_px[0] ** 2,
                cfg.sigma_size_measurement_px[1] ** 2,
            ]
        ).astype(np.float64)
        self._last_gain = np.zeros((STATE_DIM, MEASUREMENT_DIM), dtype=np.float64)
        self._last_innovation = np.zeros(MEASUREMENT_DIM, dtype=np.float64)
        self._predicted = False

    @property
    def state(self) -> NDArray[np.float64]:
        return self._state.copy()

    @property
    def covariance(self) -> NDArray[np.float64]:
        return self._covariance.copy()

    @property
    def last_gain(self) -> NDArray[np.float64]:
        return self._last_gain.copy()

    @property
    def last_innovation(self) -> NDArray[np.float64]:
        return self._last_innovation.copy()

    @property
    def bbox_xyxy(self) -> tuple[float, float, float, float]:
        return cxcywh_to_xyxy(self._state[:4])

    def transition_matrix(self, dt: float) -> NDArray[np.float64]:
        matrix = np.eye(STATE_DIM, dtype=np.float64)
        matrix[0, 4] = dt
        matrix[1, 5] = dt
        matrix[2, 6] = dt
        matrix[3, 7] = dt
        return matrix

    def process_noise(self, dt: float) -> NDArray[np.float64]:
        """由独立随机加速度构造 ``Q=G diag(sigma_a^2) G^T``。"""

        acceleration = np.zeros((STATE_DIM, 4), dtype=np.float64)
        acceleration[0:4, 0:4] = np.eye(4) * (dt * dt / 2.0)
        acceleration[4:8, 0:4] = np.eye(4) * dt
        sigmas = np.asarray(
            [
                self.config.sigma_accel_px_s2[0] ** 2,
                self.config.sigma_accel_px_s2[1] ** 2,
                self.config.sigma_size_accel_px_s2[0] ** 2,
                self.config.sigma_size_accel_px_s2[1] ** 2,
            ],
            dtype=np.float64,
        )
        return acceleration @ np.diag(sigmas) @ acceleration.T

    def predict(self, dt: float) -> NDArray[np.float64]:
        """按 ``dt`` 秒推进状态和协方差，返回预测后的 8 维状态。"""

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
        self._state[2] = max(self._state[2], MIN_BOX_SIZE_PX)
        self._state[3] = max(self._state[3], MIN_BOX_SIZE_PX)
        self._covariance = (
            transition @ self._covariance @ transition.T + self.process_noise(dt)
        )
        self._covariance = (self._covariance + self._covariance.T) / 2.0
        if not np.isfinite(self._state).all() or not np.isfinite(self._covariance).all():
            raise FloatingPointError("Box Kalman 预测产生非有限数值")
        self._predicted = True
        return self.state

    def predicted_bbox_xyxy(self, dt: float) -> tuple[float, float, float, float]:
        """不修改滤波器，返回经过 ``dt`` 的预测框。"""

        if (
            isinstance(dt, bool)
            or not isinstance(dt, (int, float))
            or not math.isfinite(float(dt))
            or dt <= 0.0
        ):
            raise ValueError("dt 必须是有限正数")
        transition = self.transition_matrix(float(dt))
        predicted = transition @ self._state
        predicted[2] = max(predicted[2], MIN_BOX_SIZE_PX)
        predicted[3] = max(predicted[3], MIN_BOX_SIZE_PX)
        return cxcywh_to_xyxy(predicted[:4])

    def update(self, bbox_xyxy: Any) -> NDArray[np.float64]:
        """用当前帧框观测更新预测状态；调用前通常应先执行一次 ``predict``。"""

        measurement = xyxy_to_cxcywh(bbox_xyxy)
        H = self._measurement_matrix
        S = H @ self._covariance @ H.T + self._measurement_noise
        PHt = self._covariance @ H.T
        try:
            # 求解 S K^T = (P H^T)^T，避免显式计算 S^{-1}。
            gain = np.linalg.solve(S, PHt.T).T
        except np.linalg.LinAlgError as error:
            raise FloatingPointError("Box Kalman 新息协方差奇异") from error
        innovation = measurement - H @ self._state
        self._state = self._state + gain @ innovation
        self._state[2] = max(self._state[2], MIN_BOX_SIZE_PX)
        self._state[3] = max(self._state[3], MIN_BOX_SIZE_PX)
        identity = np.eye(STATE_DIM, dtype=np.float64)
        I_KH = identity - gain @ H
        # Joseph 形式保证数值半正定与对称。
        self._covariance = (
            I_KH @ self._covariance @ I_KH.T
            + gain @ self._measurement_noise @ gain.T
        )
        self._covariance = (self._covariance + self._covariance.T) / 2.0
        if not np.isfinite(self._state).all() or not np.isfinite(self._covariance).all():
            raise FloatingPointError("Box Kalman 更新产生非有限数值")
        self._last_gain = gain
        self._last_innovation = innovation
        self._predicted = False
        return self.state


BoxKalman = BoxKalmanFilter
