"""单应性矩阵拟合、图像像素与世界坐标互转及几何一致性检查。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from core.config import load_yaml_mapping
from core.types import Point2D
from .calibration import CameraIntrinsics


FOUR_POINT_CALIBRATION_METHOD = "field_four_point"


class HomographyError(ValueError):
    """单应性矩阵、对应点或几何档案无效。"""


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise HomographyError(f"{name} 必须是有限数值")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise HomographyError(f"{name} 必须是有限数值") from error
    if not math.isfinite(number):
        raise HomographyError(f"{name} 必须是有限数值")
    return number


def validate_homography_matrix(matrix: Any) -> np.ndarray:
    """校验单应矩阵为有限满秩 3×3 矩阵。"""
    try:
        array = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise HomographyError("H 必须是数值 3×3 矩阵") from error
    if array.shape != (3, 3) or not np.isfinite(array).all():
        raise HomographyError("H 必须是有限的 3×3 矩阵")
    norm = float(np.linalg.norm(array))
    if norm <= 0.0:
        raise HomographyError("H 不能是零矩阵")
    rank = int(np.linalg.matrix_rank(array, tol=max(1e-12, norm * 1e-10)))
    if rank < 3:
        raise HomographyError("H 不可逆（秩小于 3）")
    return array.copy()


def _parse_pair(item: Any, *, allow_validation_reference: bool = False) -> tuple[list[float], list[float]]:
    if isinstance(item, Mapping):
        image_raw = item.get("image_px")
        world_raw = item.get("world_xy_m")
        if world_raw is None and allow_validation_reference:
            world_raw = item.get("reference_xy_m")
        if image_raw is None or world_raw is None:
            raise HomographyError("每个对应点必须包含 image_px 和 world_xy_m")
        image = list(image_raw)
        world = list(world_raw)
    elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) == 4:
        image = [item[0], item[1]]
        world = [item[2], item[3]]
    else:
        raise HomographyError(
            "对应点应为 {image_px, world_xy_m} 或 [u, v, X, Y]"
        )
    if len(image) != 2 or len(world) != 2:
        raise HomographyError("图像点和世界点都必须是二维坐标")
    return (
        [_finite_number(image[0], "image_px[0]"), _finite_number(image[1], "image_px[1]")],
        [ _finite_number(world[0], "world_xy_m[0]"), _finite_number(world[1], "world_xy_m[1]")],
    )


def fit_homography(
    correspondences: Sequence[Any],
    ransac_threshold_m: float = 0.05,
) -> tuple[np.ndarray, list[int]]:
    """从至少 4 组非退化对应点求图像像素到世界米的 H。"""
    if ransac_threshold_m <= 0 or not math.isfinite(ransac_threshold_m):
        raise HomographyError("ransac_threshold_m 必须是正有限数")
    if len(correspondences) < 4:
        raise HomographyError("拟合单应矩阵至少需要 4 组对应点")
    pairs = [_parse_pair(item) for item in correspondences]
    image_points = np.asarray([pair[0] for pair in pairs], dtype=np.float64)
    world_points = np.asarray([pair[1] for pair in pairs], dtype=np.float64)
    if not np.isfinite(image_points).all() or not np.isfinite(world_points).all():
        raise HomographyError("对应点不能包含非有限坐标")
    # 至少在各自坐标系内有 4 个不同且非共线的点。
    if len(np.unique(image_points, axis=0)) < 4 or len(np.unique(world_points, axis=0)) < 4:
        raise HomographyError("对应点退化：至少需要 4 个不同点")

    method = 0 if len(correspondences) == 4 else cv2.RANSAC
    matrix, mask = cv2.findHomography(
        image_points,
        world_points,
        method,
        ransac_threshold_m,
    )
    if matrix is None:
        raise HomographyError("对应点退化，无法求出单应矩阵")
    matrix = validate_homography_matrix(matrix)
    inliers = (
        np.flatnonzero(mask.reshape(-1)).tolist()
        if mask is not None
        else list(range(len(correspondences)))
    )
    if method == cv2.RANSAC and len(inliers) < 4:
        raise HomographyError("RANSAC 内点少于 4 组，拟合结果无效")
    return matrix, inliers


def project_points(matrix: np.ndarray, points: Sequence[Any]) -> np.ndarray:
    """用 H 将 N×2 图像点投影为 N×2 世界点，并检查分母。"""
    H = validate_homography_matrix(matrix)
    source = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if source.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if not np.isfinite(source).all():
        raise HomographyError("待投影点包含非有限数值")
    homogeneous = np.column_stack((source, np.ones(len(source), dtype=np.float64)))
    transformed = homogeneous @ H.T
    denominator = transformed[:, 2]
    if not np.isfinite(denominator).all() or np.any(np.abs(denominator) < 1e-12):
        raise HomographyError("投影分母为零或非有限，无法得到有效世界坐标")
    result = transformed[:, :2] / denominator[:, None]
    if not np.isfinite(result).all():
        raise HomographyError("投影结果包含非有限数值")
    return result


def inverse_homography(matrix: np.ndarray) -> np.ndarray:
    """求世界坐标到图像像素的逆矩阵。"""
    H = validate_homography_matrix(matrix)
    try:
        inverse = np.linalg.inv(H)
    except np.linalg.LinAlgError as error:
        raise HomographyError("单应矩阵不可逆") from error
    return validate_homography_matrix(inverse)


def project_world_to_image(matrix: np.ndarray, points: Sequence[Any]) -> np.ndarray:
    return project_points(inverse_homography(matrix), points)


def _validate_image_size(value: Sequence[Any]) -> tuple[int, int]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != 2
        or any(
            isinstance(item, bool) or not isinstance(item, int) or item <= 0
            for item in value
        )
    ):
        raise HomographyError("image_size 必须是 [宽, 高] 两个正整数")
    return int(value[0]), int(value[1])


def _validate_map_size(value: Sequence[Any]) -> tuple[float, float]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != 2
    ):
        raise HomographyError("map_size 必须是 [宽, 高]")
    width_m = _finite_number(value[0], "map_size[0]")
    height_m = _finite_number(value[1], "map_size[1]")
    if width_m <= 0.0 or height_m <= 0.0:
        raise HomographyError("map_size 必须为正")
    return width_m, height_m


def _triangle_area(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    return abs(
        (float(b[0]) - float(a[0])) * (float(c[1]) - float(a[1]))
        - (float(b[1]) - float(a[1])) * (float(c[0]) - float(a[0]))
    ) * 0.5


def _reject_near_collinear_points(
    points: Sequence[Sequence[float]],
    *,
    label: str,
) -> None:
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    diagonal_sq = (max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2
    threshold = max(1e-9, diagonal_sq * 1e-5)
    for first in range(len(points)):
        for second in range(first + 1, len(points)):
            for third in range(second + 1, len(points)):
                if _triangle_area(
                    points[first], points[second], points[third]
                ) <= threshold:
                    raise HomographyError(
                        f"{label}存在重复、共线或过于接近的点，"
                        "请重新选择分散的四个点"
                    )


def build_field_four_point_homography(
    correspondences: Sequence[Any],
    *,
    geometry_id: str,
    image_size: Sequence[int],
    map_size: Sequence[float],
) -> tuple["Homography", dict[str, Any]]:
    """由控制台选取的四组像素/世界点构建可即时使用的外参标定。

    四组点没有冗余，因此该结果显式标记为 ``field_four_point``，不冒充独立验证。
    """
    if len(correspondences) != 4:
        raise HomographyError("四点外参标定必须恰好提供 4 组对应点")
    normalized_geometry_id = str(geometry_id or "").strip()
    if not normalized_geometry_id:
        raise HomographyError("四点外参标定缺少相机内参 geometry_id")
    normalized_image_size = _validate_image_size(image_size)
    normalized_map_size = _validate_map_size(map_size)
    pairs = [_parse_pair(item) for item in correspondences]
    image_points = [pair[0] for pair in pairs]
    world_points = [pair[1] for pair in pairs]
    width_px, height_px = normalized_image_size
    width_m, height_m = normalized_map_size
    tolerance_px = 1e-6
    for u, v in image_points:
        if not (
            -tolerance_px <= u <= width_px + tolerance_px
            and -tolerance_px <= v <= height_px + tolerance_px
        ):
            raise HomographyError("相机点超出当前画面范围")
    tolerance_m = 1e-6
    for x_m, y_m in world_points:
        if not (
            -tolerance_m <= x_m <= width_m + tolerance_m
            and -tolerance_m <= y_m <= height_m + tolerance_m
        ):
            raise HomographyError("场地点超出地图范围")
    _reject_near_collinear_points(image_points, label="相机画面四点")
    _reject_near_collinear_points(world_points, label="场地地图四点")
    normalized_pairs = [
        {"image_px": image, "world_xy_m": world}
        for image, world in pairs
    ]
    matrix, _ = fit_homography(normalized_pairs)
    predicted_world = project_points(matrix, image_points)
    projected_image = project_world_to_image(matrix, world_points)
    world_errors = [
        float(np.linalg.norm(estimate - np.asarray(reference, dtype=np.float64)))
        for estimate, reference in zip(predicted_world, world_points)
    ]
    pixel_errors = [
        float(np.linalg.norm(estimate - np.asarray(reference, dtype=np.float64)))
        for estimate, reference in zip(projected_image, image_points)
    ]
    mapping: dict[str, Any] = {
        "schema": "miniradar.homography.v1",
        "valid": True,
        "validation_confirmed": False,
        "calibration_method": FOUR_POINT_CALIBRATION_METHOD,
        "geometry_id": normalized_geometry_id,
        "transform": "image_px_to_world_m",
        "image_size": [width_px, height_px],
        "map_size": [width_m, height_m],
        "origin": "bottom_left",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "correspondences": normalized_pairs,
        "validation_points": [],
        "H": matrix.tolist(),
        "fit_residual_mean_m": float(np.mean(world_errors)),
        "fit_residual_max_m": float(np.max(world_errors)),
        "fit_residual_rms_px": float(np.sqrt(np.mean(np.square(pixel_errors)))),
        "validation_mean_error_m": None,
        "validation_max_error_m": None,
        "note": (
            "由雷达控制台四点外参标定生成；仅经过四点拟合，"
            "无独立验证点，定位精度需另行复核。"
        ),
    }
    homography = Homography.from_mapping(mapping, require_valid=True)
    return homography, mapping


def validate_validation_points(
    matrix: np.ndarray,
    map_size: Sequence[float],
    points: Sequence[Any],
) -> list[dict[str, Any]]:
    """计算独立验证点误差和是否位于场地内。"""
    if len(map_size) != 2:
        raise HomographyError("map_size 必须是 [宽, 高]")
    width_m = _finite_number(map_size[0], "map_size[0]")
    height_m = _finite_number(map_size[1], "map_size[1]")
    if width_m <= 0 or height_m <= 0:
        raise HomographyError("map_size 必须为正")
    if not points:
        return []
    pairs = [
        _parse_pair(item, allow_validation_reference=True)
        for item in points
    ]
    predicted = project_points(matrix, [pair[0] for pair in pairs])
    results: list[dict[str, Any]] = []
    for (image_px, reference_xy), estimate in zip(pairs, predicted):
        reference = np.asarray(reference_xy, dtype=np.float64)
        error_m = float(np.linalg.norm(estimate - reference))
        x_m, y_m = float(estimate[0]), float(estimate[1])
        results.append(
            {
                "image_px": image_px,
                "reference_xy_m": reference_xy,
                "predicted_xy_m": [x_m, y_m],
                "error_m": error_m,
                "inside_map": bool(
                    -1e-9 <= x_m <= width_m + 1e-9
                    and -1e-9 <= y_m <= height_m + 1e-9
                ),
            }
        )
    return results


@dataclass
class Homography:
    """已校验的像素到世界坐标变换。"""

    matrix: np.ndarray
    inverse: np.ndarray
    map_size: tuple[float, float]
    geometry_id: str | None = None
    image_size: tuple[int, int] | None = None
    valid: bool = True
    validation_confirmed: bool = False
    simulated: bool = False
    correspondences: tuple[Any, ...] = ()
    validation_points: tuple[Any, ...] = ()
    calibration_method: str | None = None
    transform: str = "image_px_to_world_m"
    source_path: str | None = None

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, Any],
        *,
        require_valid: bool = True,
        source_path: str | Path | None = None,
    ) -> "Homography":
        if not isinstance(values, Mapping):
            raise HomographyError("单应性配置顶层必须是映射")
        transform = str(values.get("transform") or "image_px_to_world_m")
        if transform != "image_px_to_world_m":
            raise HomographyError(
                f"不支持的单应性方向：{transform}；必须为 image_px_to_world_m"
            )
        map_size_raw = values.get("map_size", [8.0, 8.0])
        if (
            not isinstance(map_size_raw, Sequence)
            or isinstance(map_size_raw, (str, bytes))
            or len(map_size_raw) != 2
        ):
            raise HomographyError("map_size 必须是 [宽, 高]")
        width_m = _finite_number(map_size_raw[0], "map_size[0]")
        height_m = _finite_number(map_size_raw[1], "map_size[1]")
        if width_m <= 0 or height_m <= 0:
            raise HomographyError("map_size 必须为正")

        image_size_raw = values.get("image_size")
        image_size: tuple[int, int] | None = None
        if image_size_raw is not None:
            if (
                not isinstance(image_size_raw, Sequence)
                or isinstance(image_size_raw, (str, bytes))
                or len(image_size_raw) != 2
                or any(
                    isinstance(item, bool)
                    or not isinstance(item, int)
                    or item <= 0
                    for item in image_size_raw
                )
            ):
                raise HomographyError("image_size 必须是 [宽, 高] 两个正整数")
            image_size = (int(image_size_raw[0]), int(image_size_raw[1]))

        valid = values.get("valid") is True
        validation_confirmed = values.get("validation_confirmed") is True
        simulated = bool(values.get("simulated", False))
        calibration_method = values.get("calibration_method")
        if calibration_method is not None:
            calibration_method = str(calibration_method).strip() or None
        geometry_id = values.get("geometry_id")
        if geometry_id is not None:
            geometry_id = str(geometry_id).strip() or None
        source_str = None if source_path is None else str(source_path)

        if not valid:
            if require_valid:
                raise HomographyError("单应性配置 valid 未设为 true，请先完成标定验证")
            return cls(
                matrix=np.empty((0, 0), dtype=np.float64),
                inverse=np.empty((0, 0), dtype=np.float64),
                map_size=(width_m, height_m),
                geometry_id=geometry_id,
                image_size=image_size,
                valid=False,
                validation_confirmed=validation_confirmed,
                simulated=simulated,
                correspondences=tuple(values.get("correspondences") or ()),
                validation_points=tuple(values.get("validation_points") or ()),
                calibration_method=calibration_method,
                transform=transform,
                source_path=source_str,
            )

        four_point_field_calibration = (
            calibration_method == FOUR_POINT_CALIBRATION_METHOD
        )
        if not validation_confirmed and not four_point_field_calibration:
            raise HomographyError("valid 单应性配置必须经过独立验证并设置 validation_confirmed: true")
        if not geometry_id:
            raise HomographyError("有效的单应性配置必须提供 geometry_id")
        if values.get("H") is None:
            raise HomographyError("有效的单应性配置必须提供 H")
        matrix = validate_homography_matrix(values.get("H"))
        return cls(
            matrix=matrix,
            inverse=inverse_homography(matrix),
            map_size=(width_m, height_m),
            geometry_id=geometry_id,
            image_size=image_size,
            valid=True,
            validation_confirmed=validation_confirmed,
            simulated=simulated,
            correspondences=tuple(values.get("correspondences") or ()),
            validation_points=tuple(values.get("validation_points") or ()),
            calibration_method=calibration_method,
            transform=transform,
            source_path=source_str,
        )

    def project_image_to_world(self, uv: Sequence[float]) -> Point2D:
        if not self.valid or self.matrix.size == 0:
            raise HomographyError("单应性配置无效，不能投影世界坐标")
        result = project_points(self.matrix, [uv])
        return (float(result[0, 0]), float(result[0, 1]))

    def project_world_to_image(self, xy_m: Sequence[float]) -> Point2D:
        if not self.valid or self.inverse.size == 0:
            raise HomographyError("单应性配置无效，不能反投影像素坐标")
        result = project_points(self.inverse, [xy_m])
        return (float(result[0, 0]), float(result[0, 1]))

    def in_field(self, xy_m: Sequence[float], tolerance_m: float = 1e-9) -> bool:
        if len(xy_m) != 2:
            return False
        x, y = float(xy_m[0]), float(xy_m[1])
        if not math.isfinite(x) or not math.isfinite(y):
            return False
        width_m, height_m = self.map_size
        return (
            -tolerance_m <= x <= width_m + tolerance_m
            and -tolerance_m <= y <= height_m + tolerance_m
        )

    def validate_points(self, points: Sequence[Any]) -> list[dict[str, Any]]:
        if not self.valid:
            raise HomographyError("单应性配置无效，不能计算验证误差")
        return validate_validation_points(self.matrix, self.map_size, points)

    def check_intrinsics(self, intrinsics: CameraIntrinsics) -> None:
        """校验单应性与内参属于同一几何档案。"""
        if not intrinsics.valid:
            raise HomographyError("相机内参无效，不能用于定位")
        if not self.valid:
            raise HomographyError("单应性配置无效，不能用于定位")
        if not self.geometry_id or not intrinsics.geometry_id:
            raise HomographyError("内参或单应性缺少 geometry_id，拒绝定位")
        if self.geometry_id != intrinsics.geometry_id:
            raise HomographyError(
                "内参与单应性 geometry_id 不一致，拒绝定位"
            )
        if (
            self.image_size is not None
            and intrinsics.image_size is not None
            and self.image_size != intrinsics.image_size
        ):
            raise HomographyError(
                "单应性 image_size 与内参 image_size 不一致"
            )
        if self.simulated != intrinsics.simulated:
            raise HomographyError("真实与模拟几何配置不能混用")


def load_homography(
    path: str | Path,
    *,
    root: str | Path | None = None,
    require_valid: bool = True,
) -> Homography:
    values, resolved = load_yaml_mapping(path, root=root, label="单应性配置")
    return Homography.from_mapping(
        values,
        require_valid=require_valid,
        source_path=resolved,
    )


__all__ = [
    "FOUR_POINT_CALIBRATION_METHOD",
    "Homography",
    "HomographyError",
    "build_field_four_point_homography",
    "fit_homography",
    "inverse_homography",
    "load_homography",
    "project_points",
    "project_world_to_image",
    "validate_homography_matrix",
    "validate_validation_points",
]
