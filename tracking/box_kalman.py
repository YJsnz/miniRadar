"""车辆检测框的 8 维卡尔曼滤波器。

状态 x 为 ``[cx, cy, w, h, vx, vy, vw, vh]``，测量 z 为
``[cx, cy, w, h]``：

* 位置、尺寸单位：像素；
* 速度单位：像素/秒。

模型假设每个坐标按恒定速度运动，并受到相互独立的随机加速度扰动。
``predict`` 推进状态和协方差，``update`` 使用带噪声的测量修正状态。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


STATE_DIM = 8
MEASUREMENT_DIM = 4
EXPECTED_STATE_NAMES = ("cx", "cy", "w", "h", "vx", "vy", "vw", "vh")
EXPECTED_MEASUREMENT_NAMES = ("cx", "cy", "w", "h")
CONFIG_KEYS = frozenset(
    {
        "state",
        "measurement",
        "sigma_accel_px_s2",
        "measurement_std_px",
        "initial_velocity_std_px_s",
        "min_width_px",
        "min_height_px",
    }
)


class BoxKalmanError(RuntimeError):
    """滤波输入、配置或数值计算失败。"""


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是数值，不能是布尔值")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} 必须是数值") from error
    if not np.isfinite(number):
        raise ValueError(f"{name} 必须是有限数值")
    return number


def _positive_float(value: Any, name: str) -> float:
    number = _finite_float(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} 必须大于 0")
    return number


def _nonnegative_float(value: Any, name: str) -> float:
    number = _finite_float(value, name)
    if number < 0.0:
        raise ValueError(f"{name} 不能小于 0")
    return number


@dataclass(frozen=True)
class BoxKalmanConfig:
    """``config/tracker.yaml`` 中 ``box_kalman`` 段的参数。"""

    sigma_accel_px_s2: float = 80.0
    measurement_std_px: float = 3.0
    initial_velocity_std_px_s: float = 80.0
    min_width_px: float = 2.0
    min_height_px: float = 2.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "sigma_accel_px_s2",
            _nonnegative_float(self.sigma_accel_px_s2, "sigma_accel_px_s2"),
        )
        object.__setattr__(
            self,
            "measurement_std_px",
            _positive_float(self.measurement_std_px, "measurement_std_px"),
        )
        object.__setattr__(
            self,
            "initial_velocity_std_px_s",
            _nonnegative_float(
                self.initial_velocity_std_px_s,
                "initial_velocity_std_px_s",
            ),
        )
        object.__setattr__(
            self,
            "min_width_px",
            _positive_float(self.min_width_px, "min_width_px"),
        )
        object.__setattr__(
            self,
            "min_height_px",
            _positive_float(self.min_height_px, "min_height_px"),
        )

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "BoxKalmanConfig":
        """从完整 tracker 配置或直接 ``box_kalman`` 映射构造参数。"""
        if not isinstance(value, Mapping):
            raise ValueError("box_kalman 配置必须是映射")
        section = value.get("box_kalman", value)
        if not isinstance(section, Mapping):
            raise ValueError("box_kalman 必须是映射")
        unknown = set(section) - CONFIG_KEYS
        if unknown:
            raise ValueError(
                "box_kalman 包含未知字段：" + ", ".join(sorted(map(str, unknown)))
            )

        state_names = section.get("state")
        if state_names is not None and tuple(state_names) != EXPECTED_STATE_NAMES:
            raise ValueError(
                "box_kalman.state 必须为 " + str(list(EXPECTED_STATE_NAMES))
            )
        measurement_names = section.get("measurement")
        if (
            measurement_names is not None
            and tuple(measurement_names) != EXPECTED_MEASUREMENT_NAMES
        ):
            raise ValueError(
                "box_kalman.measurement 必须为 "
                + str(list(EXPECTED_MEASUREMENT_NAMES))
            )

        defaults = cls()
        return cls(
            sigma_accel_px_s2=section.get(
                "sigma_accel_px_s2", defaults.sigma_accel_px_s2
            ),
            measurement_std_px=section.get(
                "measurement_std_px", defaults.measurement_std_px
            ),
            initial_velocity_std_px_s=section.get(
                "initial_velocity_std_px_s",
                defaults.initial_velocity_std_px_s,
            ),
            min_width_px=section.get("min_width_px", defaults.min_width_px),
            min_height_px=section.get("min_height_px", defaults.min_height_px),
        )

    @classmethod
    def from_tracker_yaml(cls, path: str | Path) -> "BoxKalmanConfig":
        """从 YAML 文件读取 ``box_kalman`` 段。"""
        config_path = Path(path).expanduser()
        if not config_path.is_file():
            raise ValueError(f"tracker 配置文件不存在：{config_path}")
        try:
            import yaml
        except ImportError as error:
            raise RuntimeError("读取 tracker.yaml 需要 PyYAML") from error
        try:
            content = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as error:
            raise ValueError(f"无法解析 tracker 配置：{config_path}：{error}") from error
        if not isinstance(content, Mapping):
            raise ValueError("tracker.yaml 顶层必须是映射")
        return cls.from_mapping(content)


def bbox_to_measurement(bbox_xyxy: Sequence[float]) -> np.ndarray:
    """把 ``[x1, y1, x2, y2]`` 转为观测 ``[cx, cy, w, h]``。"""
    box = np.asarray(bbox_xyxy, dtype=np.float64)
    if box.shape != (4,):
        raise ValueError("bbox_xyxy 必须是长度为 4 的序列")
    if not np.isfinite(box).all():
        raise ValueError("bbox_xyxy 必须全部是有限数值")
    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1
    if width <= 0.0 or height <= 0.0:
        raise ValueError("bbox_xyxy 必须满足 x2>x1 且 y2>y1")
    return np.array(
        [(x1 + x2) * 0.5, (y1 + y2) * 0.5, width, height],
        dtype=np.float64,
    )


def measurement_to_bbox(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """把 ``[cx, cy, w, h]`` 或 8 维状态转为 ``[x1, y1, x2, y2]``。"""
    array = np.asarray(values, dtype=np.float64)
    if array.shape not in ((MEASUREMENT_DIM,), (STATE_DIM,)):
        raise ValueError("输入必须是 [cx, cy, w, h] 或 8 维状态")
    if not np.isfinite(array).all():
        raise ValueError("框参数必须全部是有限数值")
    cx, cy, width, height = array[:4]
    if width <= 0.0 or height <= 0.0:
        raise ValueError("框宽高必须大于 0")
    return np.array(
        [
            cx - width * 0.5,
            cy - height * 0.5,
            cx + width * 0.5,
            cy + height * 0.5,
        ],
        dtype=np.float64,
    )


class BoxKalmanFilter:
    """车辆检测框的卡尔曼滤波器。

    第一次调用 :meth:`initialize` 时根据测量初始化位置和宽高，速度设为 0，
    并赋予较大的初始速度不确定度。之后每次跟踪按以下顺序调用::

        predicted = tracker.predict(dt_s)
        corrected = tracker.update(measurement_xywh)

    没有检测结果时只调用 :meth:`predict`，不调用 :meth:`update`。
    """

    def __init__(self, config: BoxKalmanConfig | None = None) -> None:
        self.config = config or BoxKalmanConfig()
        if not isinstance(self.config, BoxKalmanConfig):
            raise TypeError("config 必须是 BoxKalmanConfig")

        self._state = np.zeros(STATE_DIM, dtype=np.float64)
        self._covariance = np.eye(STATE_DIM, dtype=np.float64)
        self._initialized = False

        self._measurement_matrix = np.zeros(
            (MEASUREMENT_DIM, STATE_DIM), dtype=np.float64
        )
        self._measurement_matrix[:, :MEASUREMENT_DIM] = np.eye(MEASUREMENT_DIM)
        self._measurement_noise = (
            np.eye(MEASUREMENT_DIM, dtype=np.float64)
            * self.config.measurement_std_px**2
        )

    @classmethod
    def from_config(
        cls,
        config: BoxKalmanConfig | Mapping[str, Any],
    ) -> "BoxKalmanFilter":
        """从参数字典、完整 tracker 配置或配置对象创建滤波器。"""
        if isinstance(config, BoxKalmanConfig):
            return cls(config)
        return cls(BoxKalmanConfig.from_mapping(config))

    @classmethod
    def from_tracker_yaml(cls, path: str | Path) -> "BoxKalmanFilter":
        """从 ``config/tracker.yaml`` 创建滤波器。"""
        return cls(BoxKalmanConfig.from_tracker_yaml(path))

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def state(self) -> np.ndarray:
        """当前状态副本，形状为 ``(8,)``。"""
        return self._state.copy()

    @property
    def covariance(self) -> np.ndarray:
        """当前协方差矩阵副本，形状为 ``(8, 8)``。"""
        return self._covariance.copy()

    @property
    def xywh(self) -> np.ndarray:
        """当前 ``[cx, cy, w, h]`` 副本。"""
        return self._state[:MEASUREMENT_DIM].copy()

    @property
    def velocity_xywh(self) -> np.ndarray:
        """当前 ``[vx, vy, vw, vh]`` 副本。"""
        return self._state[MEASUREMENT_DIM:].copy()

    @property
    def bbox_xyxy(self) -> np.ndarray:
        """当前状态的 ``[x1, y1, x2, y2]`` 框。"""
        if not self._initialized:
            raise BoxKalmanError("滤波器尚未初始化")
        return measurement_to_bbox(self._state)

    def _normalize_measurement(self, measurement: Sequence[float]) -> np.ndarray:
        vector = np.asarray(measurement, dtype=np.float64)
        if vector.shape != (MEASUREMENT_DIM,):
            raise ValueError("measurement 必须是 [cx, cy, w, h] 四维向量")
        if not np.isfinite(vector).all():
            raise ValueError("measurement 必须全部是有限数值")
        if vector[2] <= 0.0 or vector[3] <= 0.0:
            raise ValueError("measurement 的宽和高必须大于 0")
        vector = vector.copy()
        vector[2] = max(vector[2], self.config.min_width_px)
        vector[3] = max(vector[3], self.config.min_height_px)
        return vector

    def _initial_covariance(self) -> np.ndarray:
        covariance = np.zeros((STATE_DIM, STATE_DIM), dtype=np.float64)
        covariance[:MEASUREMENT_DIM, :MEASUREMENT_DIM] = self._measurement_noise
        covariance[MEASUREMENT_DIM:, MEASUREMENT_DIM:] = (
            np.eye(MEASUREMENT_DIM, dtype=np.float64)
            * self.config.initial_velocity_std_px_s**2
        )
        return covariance

    def initialize(self, measurement_xywh: Sequence[float]) -> np.ndarray:
        """用第一次观测 ``[cx, cy, w, h]`` 初始化滤波器。"""
        measurement = self._normalize_measurement(measurement_xywh)
        self._state.fill(0.0)
        self._state[:MEASUREMENT_DIM] = measurement
        self._covariance = self._initial_covariance()
        self._initialized = True
        return self.state

    def initialize_bbox(self, bbox_xyxy: Sequence[float]) -> np.ndarray:
        """用 ``[x1, y1, x2, y2]`` 检测框初始化滤波器。"""
        return self.initialize(bbox_to_measurement(bbox_xyxy))

    def _enforce_size_constraints(self) -> None:
        min_width_index = 2
        min_height_index = 3
        width_velocity_index = 6
        height_velocity_index = 7

        if self._state[min_width_index] < self.config.min_width_px:
            self._state[min_width_index] = self.config.min_width_px
            if self._state[width_velocity_index] < 0.0:
                self._state[width_velocity_index] = 0.0
        if self._state[min_height_index] < self.config.min_height_px:
            self._state[min_height_index] = self.config.min_height_px
            if self._state[height_velocity_index] < 0.0:
                self._state[height_velocity_index] = 0.0

    def predict(self, dt_s: float) -> np.ndarray:
        """按时间间隔 ``dt_s``（秒）预测下一状态。"""
        if not self._initialized:
            raise BoxKalmanError("predict 前必须先调用 initialize")
        dt = _positive_float(dt_s, "dt_s")

        transition = np.eye(STATE_DIM, dtype=np.float64)
        transition[:MEASUREMENT_DIM, MEASUREMENT_DIM:] = (
            np.eye(MEASUREMENT_DIM, dtype=np.float64) * dt
        )

        # 四个坐标各自独立受随机加速度影响；G 将 4 维加速度映射到 8 维状态。
        acceleration_map = np.zeros((STATE_DIM, MEASUREMENT_DIM), dtype=np.float64)
        acceleration_map[:MEASUREMENT_DIM, :] = (
            np.eye(MEASUREMENT_DIM, dtype=np.float64) * (0.5 * dt * dt)
        )
        acceleration_map[MEASUREMENT_DIM:, :] = (
            np.eye(MEASUREMENT_DIM, dtype=np.float64) * dt
        )
        process_noise = (
            acceleration_map @ acceleration_map.T
        ) * self.config.sigma_accel_px_s2**2

        predicted_state = transition @ self._state
        predicted_covariance = (
            transition @ self._covariance @ transition.T + process_noise
        )
        predicted_covariance = 0.5 * (
            predicted_covariance + predicted_covariance.T
        )
        if not np.isfinite(predicted_state).all() or not np.isfinite(
            predicted_covariance
        ).all():
            raise BoxKalmanError("预测结果包含非有限数值")

        self._state = predicted_state
        self._covariance = predicted_covariance
        self._enforce_size_constraints()
        return self.state

    def innovation(
        self, measurement_xywh: Sequence[float]
    ) -> tuple[np.ndarray, np.ndarray]:
        """返回当前状态对测量的残差 ``y`` 和残差协方差 ``S``。"""
        if not self._initialized:
            raise BoxKalmanError("innovation 前必须先初始化滤波器")
        measurement = self._normalize_measurement(measurement_xywh)
        residual = measurement - self._measurement_matrix @ self._state
        residual_covariance = (
            self._measurement_matrix
            @ self._covariance
            @ self._measurement_matrix.T
            + self._measurement_noise
        )
        residual_covariance = 0.5 * (
            residual_covariance + residual_covariance.T
        )
        return residual, residual_covariance

    def mahalanobis_distance(self, measurement_xywh: Sequence[float]) -> float:
        """计算测量与当前预测之间的平方马氏距离。"""
        residual, residual_covariance = self.innovation(measurement_xywh)
        try:
            value = float(
                residual @ np.linalg.solve(residual_covariance, residual)
            )
        except np.linalg.LinAlgError as error:
            raise BoxKalmanError("残差协方差矩阵奇异，无法计算马氏距离") from error
        return max(0.0, value)

    def update(self, measurement_xywh: Sequence[float]) -> np.ndarray:
        """用观测修正预测状态；若尚未初始化，则直接完成初始化。"""
        if not self._initialized:
            return self.initialize(measurement_xywh)
        measurement = self._normalize_measurement(measurement_xywh)

        H = self._measurement_matrix
        residual = measurement - H @ self._state
        predicted_measurement_covariance = H @ self._covariance @ H.T
        residual_covariance = (
            predicted_measurement_covariance + self._measurement_noise
        )
        residual_covariance = 0.5 * (
            residual_covariance + residual_covariance.T
        )

        try:
            # K = P H^T S^-1，通过解线性方程避免显式求逆。
            cross_covariance = self._covariance @ H.T
            gain = np.linalg.solve(
                residual_covariance,
                cross_covariance.T,
            ).T
        except np.linalg.LinAlgError as error:
            raise BoxKalmanError("残差协方差矩阵奇异，无法更新滤波状态") from error

        corrected_state = self._state + gain @ residual
        identity_minus_gain_h = (
            np.eye(STATE_DIM, dtype=np.float64) - gain @ H
        )
        # Joseph 形式在有限精度下更稳定，并保持协方差对称半正定。
        corrected_covariance = (
            identity_minus_gain_h
            @ self._covariance
            @ identity_minus_gain_h.T
            + gain @ self._measurement_noise @ gain.T
        )
        corrected_covariance = 0.5 * (
            corrected_covariance + corrected_covariance.T
        )
        if not np.isfinite(corrected_state).all() or not np.isfinite(
            corrected_covariance
        ).all():
            raise BoxKalmanError("更新结果包含非有限数值")

        self._state = corrected_state
        self._covariance = corrected_covariance
        self._enforce_size_constraints()
        return self.state

    def update_bbox(self, bbox_xyxy: Sequence[float]) -> np.ndarray:
        """用 ``[x1, y1, x2, y2]`` 检测框修正状态。"""
        return self.update(bbox_to_measurement(bbox_xyxy))


BoxKalman = BoxKalmanFilter

__all__ = [
    "BoxKalman",
    "BoxKalmanConfig",
    "BoxKalmanError",
    "BoxKalmanFilter",
    "bbox_to_measurement",
    "measurement_to_bbox",
]
