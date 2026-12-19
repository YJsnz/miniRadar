"""世界坐标位置/速度的四维卡尔曼滤波器。

状态 ``x = [X, Y, Vx, Vy]^T``，位置单位为米，速度单位为米/秒；观测
``z = [Xm, Ym]^T``。模型为独立随机加速度驱动的匀速模型，Q 随 dt 变化。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


STATE_DIM = 4
MEASUREMENT_DIM = 2


class WorldKalmanError(RuntimeError):
    """世界坐标卡尔曼配置、输入或数值计算失败。"""


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是数值")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} 必须是数值") from error
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限数值")
    return number


def _positive(value: Any, name: str) -> float:
    number = _finite(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} 必须大于 0")
    return number


def _nonnegative(value: Any, name: str) -> float:
    number = _finite(value, name)
    if number < 0.0:
        raise ValueError(f"{name} 不能小于 0")
    return number


def _pair_of(values: Any, name: str, *, positive: bool = False) -> tuple[float, float]:
    if (
        not isinstance(values, Sequence)
        or isinstance(values, (str, bytes))
        or len(values) != 2
    ):
        raise ValueError(f"{name} 必须包含两个数值")
    converter = _positive if positive else _nonnegative
    return converter(values[0], f"{name}[0]"), converter(values[1], f"{name}[1]")


@dataclass(frozen=True)
class WorldKalmanConfig:
    """``config/kalman.yaml`` 中世界坐标滤波器参数。"""

    sigma_accel_mps2: tuple[float, float] = (2.0, 2.0)
    sigma_measurement_m: tuple[float, float] = (0.10, 0.10)
    initial_position_std_m: float = 0.2
    initial_velocity_std_mps: float = 2.0
    gate_mahalanobis_sq: float = 9.21
    max_predict_s: float = 0.5
    min_dt_s: float = 1.0e-6
    max_dt_s: float = 0.5
    reset_after_gap_s: float = 0.5
    keep_raw_measurement: bool = True
    publish_covariance: bool = True
    clamp_in_field: bool = True

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "WorldKalmanConfig":
        if not isinstance(values, Mapping):
            raise ValueError("kalman 配置必须是映射")
        if "world" in values:
            unknown_top = set(values) - {"schema", "world", "output"}
            if unknown_top:
                raise ValueError(
                    "kalman 配置包含未知字段：" + ", ".join(sorted(unknown_top))
                )
            world_raw = values.get("world")
            if not isinstance(world_raw, Mapping):
                raise ValueError("kalman.world 必须是映射")
            output_raw = values.get("output", {})
            if not isinstance(output_raw, Mapping):
                raise ValueError("kalman.output 必须是映射")
        else:
            world_raw = values
            output_raw = {}

        world_keys = {
            "sigma_accel_mps2",
            "sigma_measurement_m",
            "initial_position_std_m",
            "initial_velocity_std_mps",
            "gate_mahalanobis_sq",
            "max_predict_s",
            "min_dt_s",
            "max_dt_s",
            "reset_after_gap_s",
        }
        output_keys = {
            "keep_raw_measurement",
            "publish_covariance",
            "clamp_in_field",
        }
        unknown_world = set(world_raw) - world_keys
        if unknown_world:
            raise ValueError(
                "kalman.world 包含未知字段：" + ", ".join(sorted(unknown_world))
            )
        unknown_output = set(output_raw) - output_keys
        if unknown_output:
            raise ValueError(
                "kalman.output 包含未知字段：" + ", ".join(sorted(unknown_output))
            )

        defaults = cls()
        sigma_accel = _pair_of(
            world_raw.get("sigma_accel_mps2", defaults.sigma_accel_mps2),
            "kalman.world.sigma_accel_mps2",
        )
        sigma_measurement = _pair_of(
            world_raw.get("sigma_measurement_m", defaults.sigma_measurement_m),
            "kalman.world.sigma_measurement_m",
            positive=True,
        )
        initial_position_std = _nonnegative(
            world_raw.get("initial_position_std_m", defaults.initial_position_std_m),
            "kalman.world.initial_position_std_m",
        )
        initial_velocity_std = _nonnegative(
            world_raw.get("initial_velocity_std_mps", defaults.initial_velocity_std_mps),
            "kalman.world.initial_velocity_std_mps",
        )
        gate = _positive(
            world_raw.get("gate_mahalanobis_sq", defaults.gate_mahalanobis_sq),
            "kalman.world.gate_mahalanobis_sq",
        )
        max_predict = _nonnegative(
            world_raw.get("max_predict_s", defaults.max_predict_s),
            "kalman.world.max_predict_s",
        )
        min_dt = _positive(
            world_raw.get("min_dt_s", defaults.min_dt_s),
            "kalman.world.min_dt_s",
        )
        max_dt = _positive(
            world_raw.get("max_dt_s", defaults.max_dt_s),
            "kalman.world.max_dt_s",
        )
        if max_dt <= min_dt:
            raise ValueError("kalman.world.max_dt_s 必须大于 min_dt_s")
        reset_gap = _nonnegative(
            world_raw.get("reset_after_gap_s", defaults.reset_after_gap_s),
            "kalman.world.reset_after_gap_s",
        )

        def _flag(name: str, default: bool) -> bool:
            value = output_raw.get(name, default)
            if not isinstance(value, bool):
                raise ValueError(f"kalman.output.{name} 必须是布尔值")
            return value

        return cls(
            sigma_accel_mps2=sigma_accel,
            sigma_measurement_m=sigma_measurement,
            initial_position_std_m=initial_position_std,
            initial_velocity_std_mps=initial_velocity_std,
            gate_mahalanobis_sq=gate,
            max_predict_s=max_predict,
            min_dt_s=min_dt,
            max_dt_s=max_dt,
            reset_after_gap_s=reset_gap,
            keep_raw_measurement=_flag("keep_raw_measurement", defaults.keep_raw_measurement),
            publish_covariance=_flag("publish_covariance", defaults.publish_covariance),
            clamp_in_field=_flag("clamp_in_field", defaults.clamp_in_field),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "WorldKalmanConfig":
        source = Path(path).expanduser()
        if not source.is_file():
            raise ValueError(f"卡尔曼配置文件不存在：{source}")
        try:
            import yaml
        except ImportError as error:
            raise RuntimeError("读取 kalman.yaml 需要 PyYAML") from error
        try:
            values = yaml.safe_load(source.read_text(encoding="utf-8"))
        except (OSError, ValueError, yaml.YAMLError) as error:
            raise ValueError(f"无法解析卡尔曼配置 {source}：{error}") from error
        if not isinstance(values, Mapping):
            raise ValueError("kalman.yaml 顶层必须是映射")
        return cls.from_mapping(values)


@dataclass(frozen=True)
class WorldKalmanUpdate:
    """一次预测/更新后的状态与门控诊断。"""

    accepted: bool
    reason: str | None
    mahalanobis_sq: float | None
    gain: np.ndarray | None
    state: np.ndarray
    covariance: np.ndarray
    innovation: np.ndarray | None = None
    predicted_only: bool = False


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.T)


def _check_covariance(matrix: np.ndarray, name: str) -> None:
    if not np.isfinite(matrix).all():
        raise WorldKalmanError(f"{name} 包含非有限数值")
    eigenvalues = np.linalg.eigvalsh(_symmetrize(matrix))
    scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    if float(np.min(eigenvalues)) < -1e-7 * scale:
        raise WorldKalmanError(f"{name} 不是半正定矩阵")


class WorldKalmanFilter:
    """每条轨迹独立的 4 维世界坐标卡尔曼滤波器。"""

    def __init__(self, config: WorldKalmanConfig | None = None) -> None:
        self.config = config or WorldKalmanConfig()
        if not isinstance(self.config, WorldKalmanConfig):
            raise TypeError("config 必须是 WorldKalmanConfig")
        self._state = np.zeros(STATE_DIM, dtype=np.float64)
        self._covariance = np.eye(STATE_DIM, dtype=np.float64)
        self._initialized = False
        self._last_timestamp_s: float | None = None
        self._last_update_timestamp_s: float | None = None
        self._predict_count = 0
        self._update_count = 0

        self.H = np.zeros((MEASUREMENT_DIM, STATE_DIM), dtype=np.float64)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.R = np.diag(
            np.square(np.asarray(self.config.sigma_measurement_m, dtype=np.float64))
        )

    @classmethod
    def from_config(
        cls,
        config: WorldKalmanConfig | Mapping[str, Any],
    ) -> "WorldKalmanFilter":
        if isinstance(config, WorldKalmanConfig):
            return cls(config)
        return cls(WorldKalmanConfig.from_mapping(config))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "WorldKalmanFilter":
        return cls(WorldKalmanConfig.from_yaml(path))

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def last_timestamp_s(self) -> float | None:
        return self._last_timestamp_s

    @property
    def last_update_timestamp_s(self) -> float | None:
        return self._last_update_timestamp_s

    @property
    def predict_count(self) -> int:
        return self._predict_count

    @property
    def update_count(self) -> int:
        return self._update_count

    @property
    def state(self) -> np.ndarray:
        if not self._initialized:
            raise WorldKalmanError("滤波器尚未初始化")
        return self._state.copy()

    @property
    def covariance(self) -> np.ndarray:
        if not self._initialized:
            raise WorldKalmanError("滤波器尚未初始化")
        return self._covariance.copy()

    @property
    def position(self) -> np.ndarray:
        return self.state[:2].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.state[2:].copy()

    @staticmethod
    def _validate_timestamp(timestamp_s: Any) -> float:
        timestamp = _finite(timestamp_s, "timestamp_s")
        if timestamp < 0.0:
            raise ValueError("timestamp_s 不能小于 0")
        return timestamp

    @staticmethod
    def _validate_measurement(measurement: Sequence[float]) -> np.ndarray:
        try:
            vector = np.asarray(measurement, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as error:
            raise ValueError("measurement 必须是 [X, Y] 两维向量") from error
        if vector.shape != (MEASUREMENT_DIM,):
            raise ValueError("measurement 必须是 [X, Y] 两维向量")
        if not np.isfinite(vector).all():
            raise ValueError("measurement 必须全部是有限数值")
        return vector

    def _initial_covariance(self) -> np.ndarray:
        position_var = self.config.initial_position_std_m**2
        velocity_var = self.config.initial_velocity_std_mps**2
        return np.diag(
            [
                position_var,
                position_var,
                velocity_var,
                velocity_var,
            ]
        )

    def initialize(
        self,
        timestamp_s: float,
        measurement_xy_m: Sequence[float],
    ) -> np.ndarray:
        """以首次有效测量初始化位置、零速度及较大速度协方差。"""
        timestamp = self._validate_timestamp(timestamp_s)
        z = self._validate_measurement(measurement_xy_m)
        self._state = np.array([z[0], z[1], 0.0, 0.0], dtype=np.float64)
        self._covariance = self._initial_covariance()
        self._initialized = True
        self._last_timestamp_s = timestamp
        self._last_update_timestamp_s = timestamp
        self._predict_count = 0
        self._update_count = 1
        return self.state

    def _process_noise(self, dt: float) -> np.ndarray:
        acceleration = np.asarray(self.config.sigma_accel_mps2, dtype=np.float64)
        if not np.isfinite(acceleration).all():
            raise WorldKalmanError("sigma_accel_mps2 包含非有限值")
        # 每步独立随机加速度模型：4 维状态关联 2 维加速度噪声。
        G = np.zeros((STATE_DIM, 2), dtype=np.float64)
        G[0, 0] = 0.5 * dt * dt
        G[1, 1] = 0.5 * dt * dt
        G[2, 0] = dt
        G[3, 1] = dt
        noise = np.diag(np.square(acceleration))
        return _symmetrize(G @ noise @ G.T)

    def predict(self, timestamp_s: float) -> np.ndarray:
        """推进到新时间戳；同一时间戳不能重复预测。"""
        if not self._initialized or self._last_timestamp_s is None:
            raise WorldKalmanError("predict 前必须先调用 initialize")
        timestamp = self._validate_timestamp(timestamp_s)
        if timestamp <= self._last_timestamp_s:
            if timestamp == self._last_timestamp_s:
                raise WorldKalmanError("不能在同一时间戳重复预测")
            raise WorldKalmanError("时间戳必须单调递增")
        dt = timestamp - self._last_timestamp_s
        if dt < self.config.min_dt_s:
            raise WorldKalmanError(
                f"dt={dt:.9g}s 小于最小时间步 {self.config.min_dt_s:g}s"
            )
        if dt > self.config.max_dt_s:
            raise WorldKalmanError(
                f"dt={dt:.6g}s 超过最大时间步 {self.config.max_dt_s:g}s"
            )

        # 状态与协方差的线性预测。
        F = np.eye(STATE_DIM, dtype=np.float64)
        F[0, 2] = dt
        F[1, 3] = dt
        Q = self._process_noise(dt)
        predicted_state = F @ self._state
        predicted_covariance = F @ self._covariance @ F.T + Q
        predicted_covariance = _symmetrize(predicted_covariance)
        if not np.isfinite(predicted_state).all():
            raise WorldKalmanError("预测状态包含非有限数值")
        _check_covariance(predicted_covariance, "预测协方差")

        self._state = predicted_state
        self._covariance = predicted_covariance
        self._last_timestamp_s = timestamp
        self._predict_count += 1
        return self.state

    def innovation(
        self, measurement_xy_m: Sequence[float]
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self._initialized:
            raise WorldKalmanError("innovation 前必须先初始化")
        z = self._validate_measurement(measurement_xy_m)
        residual = z - self.H @ self._state
        residual_covariance = _symmetrize(
            self.H @ self._covariance @ self.H.T + self.R
        )
        return residual, residual_covariance

    def mahalanobis_sq(self, measurement_xy_m: Sequence[float]) -> float:
        residual, covariance = self.innovation(measurement_xy_m)
        try:
            value = float(residual @ np.linalg.solve(covariance, residual))
        except np.linalg.LinAlgError as error:
            raise WorldKalmanError("残差协方差矩阵奇异") from error
        if not math.isfinite(value):
            raise WorldKalmanError("马氏距离为非有限值")
        return max(0.0, value)

    def update(
        self,
        measurement_xy_m: Sequence[float],
        *,
        gate: bool = True,
    ) -> WorldKalmanUpdate:
        """在当前时间戳用测量修正状态；门控拒绝时不改动状态。"""
        if not self._initialized:
            raise WorldKalmanError("update 前必须先初始化")
        z = self._validate_measurement(measurement_xy_m)
        residual, residual_covariance = self.innovation(z)
        try:
            mahalanobis_sq = float(
                residual @ np.linalg.solve(residual_covariance, residual)
            )
        except np.linalg.LinAlgError as error:
            raise WorldKalmanError("残差协方差矩阵奇异，无法更新") from error
        mahalanobis_sq = max(0.0, mahalanobis_sq)
        if not math.isfinite(mahalanobis_sq):
            raise WorldKalmanError("创新马氏距离为非有限值")

        if gate and mahalanobis_sq > self.config.gate_mahalanobis_sq:
            return WorldKalmanUpdate(
                accepted=False,
                reason="mahalanobis_gate",
                mahalanobis_sq=mahalanobis_sq,
                gain=None,
                state=self.state,
                covariance=self.covariance,
                innovation=residual.copy(),
                predicted_only=True,
            )

        cross_covariance = self._covariance @ self.H.T
        try:
            # K = P H^T S^-1，通过解线性方程避免显式求逆。
            gain = np.linalg.solve(
                residual_covariance, cross_covariance.T
            ).T
        except np.linalg.LinAlgError as error:
            raise WorldKalmanError("无法求解卡尔曼增益") from error

        corrected_state = self._state + gain @ residual
        identity_minus_gain_h = (
            np.eye(STATE_DIM, dtype=np.float64) - gain @ self.H
        )
        # Joseph 形式保持协方差对称半正定。
        corrected_covariance = (
            identity_minus_gain_h
            @ self._covariance
            @ identity_minus_gain_h.T
            + gain @ self.R @ gain.T
        )
        corrected_covariance = _symmetrize(corrected_covariance)
        if not np.isfinite(corrected_state).all():
            raise WorldKalmanError("更新状态包含非有限数值")
        _check_covariance(corrected_covariance, "更新协方差")

        self._state = corrected_state
        self._covariance = corrected_covariance
        self._last_update_timestamp_s = self._last_timestamp_s
        self._update_count += 1
        return WorldKalmanUpdate(
            accepted=True,
            reason=None,
            mahalanobis_sq=mahalanobis_sq,
            gain=gain.copy(),
            state=self.state,
            covariance=self.covariance,
            innovation=residual.copy(),
            predicted_only=False,
        )

    def step(
        self,
        timestamp_s: float,
        measurement_xy_m: Sequence[float] | None = None,
        *,
        gate: bool = True,
    ) -> WorldKalmanUpdate:
        """顺序处理一帧：首次测量初始化，之后每帧只预测一次并按需更新。"""
        if not self._initialized:
            if measurement_xy_m is None:
                raise WorldKalmanError("尚未初始化且本帧没有有效测量")
            self.initialize(timestamp_s, measurement_xy_m)
            return WorldKalmanUpdate(
                accepted=True,
                reason="initialized",
                mahalanobis_sq=None,
                gain=None,
                state=self.state,
                covariance=self.covariance,
                predicted_only=False,
            )
        timestamp = self._validate_timestamp(timestamp_s)
        if self._last_timestamp_s is None:
            raise WorldKalmanError("滤波器时间戳缺失")
        if timestamp <= self._last_timestamp_s:
            raise WorldKalmanError("同一时间戳不能重复调用 step/predict")
        self.predict(timestamp)
        if measurement_xy_m is None:
            return WorldKalmanUpdate(
                accepted=False,
                reason="no_measurement",
                mahalanobis_sq=None,
                gain=None,
                state=self.state,
                covariance=self.covariance,
                predicted_only=True,
            )
        return self.update(measurement_xy_m, gate=gate)

    def prediction_age_s(self, timestamp_s: float) -> float:
        if not self._initialized or self._last_update_timestamp_s is None:
            raise WorldKalmanError("滤波器尚未初始化")
        timestamp = self._validate_timestamp(timestamp_s)
        return timestamp - self._last_update_timestamp_s

    def within_prediction_limit(self, timestamp_s: float) -> bool:
        if not self._initialized:
            return False
        age = self.prediction_age_s(timestamp_s)
        return -self.config.min_dt_s <= age <= self.config.max_predict_s + 1e-12


__all__ = [
    "MEASUREMENT_DIM",
    "STATE_DIM",
    "WorldKalmanConfig",
    "WorldKalmanError",
    "WorldKalmanFilter",
    "WorldKalmanUpdate",
]
