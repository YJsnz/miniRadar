"""标定档案的严格校验与几何绑定。

本模块把配置文件中“已经标定”的声明转换为运行时可直接使用的只读数值模型。
有效内参、有效单应性和运行分辨率必须属于同一个 ``geometry_id``；任何缺失、
非有限矩阵、不可逆矩阵或分辨率不一致都会在定位开始前被拒绝。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from core.config import (
    ConfigError,
    HomographyConfig,
    IntrinsicsConfig,
    PROJECT_ROOT,
    load_homography_config,
    load_intrinsics_config,
    validate_geometry_consistency,
)


class CalibrationError(ValueError):
    """标定档案无效、几何不匹配或运行时坐标计算失败。"""


class GeometryMismatchError(CalibrationError):
    """分辨率、内参、单应性或 geometry_id 不属于同一几何。"""


class ProjectionError(CalibrationError):
    """单应性投影遇到退化点、零分母或非有限结果。"""


class HomographyError(CalibrationError):
    """单应性矩阵或对应点退化。"""


class OutOfBoundsError(CalibrationError):
    """世界坐标位于配置场地范围之外。"""

    def __init__(self, xy_m: tuple[float, float], bounds: tuple[float, float]) -> None:
        self.xy_m = xy_m
        self.bounds = bounds
        super().__init__(
            f"世界坐标 ({xy_m[0]:.4f}, {xy_m[1]:.4f}) m 超出场地 "
            f"X=[0, {bounds[0]}], Y=[0, {bounds[1]}] m"
        )


def _finite_pair(value: Any, label: str) -> tuple[float, float]:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise CalibrationError(f"{label} 必须是二元素列表")
    result: list[float] = []
    for index, item in enumerate(value):
        if isinstance(item, bool):
            raise CalibrationError(f"{label}[{index}] 必须是有限数值")
        try:
            number = float(item)
        except (TypeError, ValueError) as error:
            raise CalibrationError(f"{label}[{index}] 必须是有限数值") from error
        if not math.isfinite(number):
            raise CalibrationError(f"{label}[{index}] 必须是有限数值")
        result.append(number)
    return result[0], result[1]


def _positive_size(value: Any, label: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise CalibrationError(f"{label} 必须是 [width, height]")
    result: list[int] = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise CalibrationError(f"{label}[{index}] 必须是正整数")
        result.append(item)
    return result[0], result[1]


def _finite_matrix(
    value: Any, shape: tuple[int, int], label: str
) -> NDArray[np.float64]:
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise CalibrationError(f"{label} 必须是 {shape[0]}×{shape[1]} 数值矩阵") from error
    if matrix.shape != shape:
        raise CalibrationError(f"{label} 必须是 {shape[0]}×{shape[1]} 矩阵")
    if not np.isfinite(matrix).all():
        raise CalibrationError(f"{label} 不能包含 NaN 或 Inf")
    copy = matrix.copy()
    copy.setflags(write=False)
    return copy


@dataclass(frozen=True, slots=True)
class IntrinsicsCalibration:
    """已通过结构校验的 OpenCV 针孔相机内参。"""

    K: NDArray[np.float64]
    D: NDArray[np.float64]
    K_new: NDArray[np.float64]
    image_size: tuple[int, int]
    geometry_id: str
    simulated: bool = False

    def __post_init__(self) -> None:
        matrix = _finite_matrix(self.K, (3, 3), "K")
        new_matrix = _finite_matrix(self.K_new, (3, 3), "K_new")
        for name, item in (("K", matrix), ("K_new", new_matrix)):
            try:
                rank = int(np.linalg.matrix_rank(item))
            except np.linalg.LinAlgError as error:
                raise CalibrationError(f"{name} 的矩阵秩计算失败") from error
            if rank != 3:
                raise CalibrationError(f"{name} 必须是可逆 3×3 矩阵")
        try:
            distortion = np.asarray(self.D, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise CalibrationError("D 必须是 OpenCV 五参数畸变列表") from error
        if (
            distortion.size != 5
            or distortion.shape not in ((5,), (1, 5), (5, 1))
            or not np.isfinite(distortion).all()
        ):
            raise CalibrationError("D 必须是有限的 OpenCV 五参数畸变列表")
        distortion = distortion.reshape(5).copy()
        distortion.setflags(write=False)
        image_size = _positive_size(self.image_size, "image_size")
        if not isinstance(self.geometry_id, str) or not self.geometry_id.strip():
            raise CalibrationError("geometry_id 必须是非空字符串")
        if not isinstance(self.simulated, bool):
            raise CalibrationError("simulated 必须是 bool")
        object.__setattr__(self, "K", matrix)
        object.__setattr__(self, "K_new", new_matrix)
        object.__setattr__(self, "D", distortion)
        object.__setattr__(self, "image_size", image_size)
        object.__setattr__(self, "geometry_id", self.geometry_id.strip())

    @classmethod
    def from_config(
        cls, config: IntrinsicsConfig, *, require_valid: bool = True
    ) -> IntrinsicsCalibration:
        if require_valid and config.valid is not True:
            raise CalibrationError("相机内参文件未标记 valid=true，禁止用于去畸变或定位")
        missing = [
            name
            for name, value in (
                ("K", config.K),
                ("D", config.D),
                ("K_new", config.K_new),
                ("image_size", config.image_size),
                ("geometry_id", config.geometry_id),
            )
            if value is None
        ]
        if missing:
            raise CalibrationError(f"内参缺少字段：{', '.join(missing)}")
        return cls(
            K=config.K,
            D=config.D,
            K_new=config.K_new,
            image_size=config.image_size,
            geometry_id=config.geometry_id,
            simulated=config.simulated,
        )

    def require_frame_size(self, image_size: tuple[int, int]) -> None:
        """拒绝任何隐式缩放、裁剪或不同 ROI 的输出尺寸。"""

        if image_size != self.image_size:
            raise GeometryMismatchError(
                f"运行图像尺寸 {image_size[0]}×{image_size[1]} 与内参尺寸 "
                f"{self.image_size[0]}×{self.image_size[1]} 不一致"
            )


@dataclass(frozen=True, slots=True)
class HomographyCalibration:
    """已通过矩阵有效性检查的图像像素到世界米制单应性。"""

    H: NDArray[np.float64]
    image_size: tuple[int, int]
    geometry_id: str
    map_size: tuple[float, float] | None = None
    simulated: bool = False

    def __post_init__(self) -> None:
        # 延迟导入避免 perspective <-> calibration 的模块初始化循环。
        from .perspective import validate_homography_matrix

        matrix = validate_homography_matrix(self.H)
        matrix.setflags(write=False)
        image_size = _positive_size(self.image_size, "image_size")
        if not isinstance(self.geometry_id, str) or not self.geometry_id.strip():
            raise CalibrationError("geometry_id 必须是非空字符串")
        map_size = (
            _finite_pair(self.map_size, "map_size")
            if self.map_size is not None
            else None
        )
        if map_size is not None and (map_size[0] <= 0 or map_size[1] <= 0):
            raise CalibrationError("map_size 的宽高必须大于 0")
        if not isinstance(self.simulated, bool):
            raise CalibrationError("simulated 必须是 bool")
        object.__setattr__(self, "H", matrix)
        object.__setattr__(self, "image_size", image_size)
        object.__setattr__(self, "geometry_id", self.geometry_id.strip())
        object.__setattr__(self, "map_size", map_size)

    @classmethod
    def from_config(
        cls, config: HomographyConfig, *, require_valid: bool = True
    ) -> HomographyCalibration:
        if require_valid and config.valid is not True:
            raise CalibrationError("单应性文件未标记 valid=true，禁止用于定位")
        missing = [
            name
            for name, value in (
                ("H", config.H),
                ("image_size", config.image_size),
                ("geometry_id", config.geometry_id),
            )
            if value is None
        ]
        if missing:
            raise CalibrationError(f"单应性缺少字段：{', '.join(missing)}")
        return cls(
            H=config.H,
            image_size=config.image_size,
            geometry_id=config.geometry_id,
            map_size=config.map_size,
            simulated=config.simulated,
        )

    def require_frame_size(self, image_size: tuple[int, int]) -> None:
        if image_size != self.image_size:
            raise GeometryMismatchError(
                f"运行图像尺寸 {image_size[0]}×{image_size[1]} 与单应性尺寸 "
                f"{self.image_size[0]}×{self.image_size[1]} 不一致"
            )


@dataclass(frozen=True, slots=True)
class CalibrationBundle:
    """同一相机几何下可直接运行的内参与单应性。"""

    intrinsics: IntrinsicsCalibration
    homography: HomographyCalibration

    @classmethod
    def from_configs(
        cls,
        intrinsics_config: IntrinsicsConfig,
        homography_config: HomographyConfig,
        *,
        expected_image_size: tuple[int, int] | None = None,
        expected_map_size: tuple[float, float] | None = None,
    ) -> CalibrationBundle:
        try:
            validate_geometry_consistency(
                intrinsics_config,
                homography_config,
                expected_image_size=expected_image_size,
                require_calibrated=True,
            )
        except ConfigError as error:
            raise GeometryMismatchError(str(error)) from error

        intrinsics = IntrinsicsCalibration.from_config(intrinsics_config)
        homography = HomographyCalibration.from_config(homography_config)
        if intrinsics.geometry_id != homography.geometry_id:
            raise GeometryMismatchError(
                "内参与单应性的 geometry_id 不一致："
                f"{intrinsics.geometry_id} != {homography.geometry_id}"
            )
        if intrinsics.image_size != homography.image_size:
            raise GeometryMismatchError(
                "内参与单应性的 image_size 不一致："
                f"{intrinsics.image_size} != {homography.image_size}"
            )
        if expected_image_size is not None:
            intrinsics.require_frame_size(expected_image_size)
            homography.require_frame_size(expected_image_size)
        if expected_map_size is not None:
            expected_size = _finite_pair(expected_map_size, "expected_map_size")
            if expected_size[0] <= 0 or expected_size[1] <= 0:
                raise CalibrationError("expected_map_size 的宽高必须大于 0")
            if homography.map_size is not None and any(
                not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)
                for actual, expected in zip(homography.map_size, expected_size)
            ):
                raise GeometryMismatchError(
                    f"单应性 map_size={homography.map_size} 与地图配置 "
                    f"{expected_size} 不一致"
                )
        return cls(intrinsics=intrinsics, homography=homography)


def load_intrinsics(
    path: str | Path = "config/camera_intrinsics.yaml",
    *,
    root: str | Path = PROJECT_ROOT,
    require_valid: bool = True,
) -> IntrinsicsCalibration | None:
    """加载内参 YAML 并转换为严格运行时模型。"""

    config = load_intrinsics_config(path, root=root)
    if require_valid or config.valid:
        return IntrinsicsCalibration.from_config(
            config, require_valid=require_valid
        )
    return None


def load_homography(
    path: str | Path = "config/homography.yaml",
    *,
    root: str | Path = PROJECT_ROOT,
    require_valid: bool = True,
) -> HomographyCalibration | None:
    """加载单应性 YAML 并转换为严格运行时模型。"""

    config = load_homography_config(path, root=root)
    if require_valid or config.valid:
        return HomographyCalibration.from_config(
            config, require_valid=require_valid
        )
    return None


def load_calibration_bundle(
    intrinsics_path: str | Path = "config/camera_intrinsics.yaml",
    homography_path: str | Path = "config/homography.yaml",
    *,
    root: str | Path = PROJECT_ROOT,
    expected_image_size: tuple[int, int] | None = None,
    expected_map_size: tuple[float, float] | None = None,
) -> CalibrationBundle:
    intrinsics_config = load_intrinsics_config(intrinsics_path, root=root)
    homography_config = load_homography_config(homography_path, root=root)
    return CalibrationBundle.from_configs(
        intrinsics_config,
        homography_config,
        expected_image_size=expected_image_size,
        expected_map_size=expected_map_size,
    )
