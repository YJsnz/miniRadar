"""单应性拟合、验证与像素/世界坐标投影。

约定 ``H`` 的方向为图像像素到世界米制：
``[a, b, c]^T = H @ [u, v, 1]^T``，世界坐标为 ``(a/c, b/c)``。
所有投影都会检查矩阵、分母和输出有限性，避免退化点产生不可用的坐标。
"""

from __future__ import annotations

from itertools import combinations
import math
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from .calibration import HomographyError, ProjectionError


DEFAULT_DENOMINATOR_EPS = 1e-12


def _as_point(value: Any, label: str) -> tuple[float, float]:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ProjectionError(f"{label} 必须是二元素坐标")
    result: list[float] = []
    for index, item in enumerate(value):
        if isinstance(item, bool):
            raise ProjectionError(f"{label}[{index}] 必须是有限数值")
        try:
            number = float(item)
        except (TypeError, ValueError) as error:
            raise ProjectionError(f"{label}[{index}] 必须是有限数值") from error
        if not math.isfinite(number):
            raise ProjectionError(f"{label}[{index}] 必须是有限数值")
        result.append(number)
    return result[0], result[1]


def _as_points(points: Any, label: str) -> NDArray[np.float64]:
    try:
        array = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ProjectionError(f"{label} 必须是 N×2 数值坐标") from error
    if array.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if array.shape == (2,):
        array = array.reshape(1, 2)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ProjectionError(f"{label} 必须是 N×2 数值坐标")
    if not np.isfinite(array).all():
        raise ProjectionError(f"{label} 不能包含 NaN 或 Inf")
    return array.copy()


def validate_homography_matrix(matrix: Any) -> NDArray[np.float64]:
    """校验 ``H`` 为有限、满秩、可逆的 3×3 矩阵并返回 float64 副本。"""

    try:
        result = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise HomographyError("H 必须是 3×3 数值矩阵") from error
    if result.shape != (3, 3):
        raise HomographyError("H 必须是 3×3 矩阵")
    if not np.isfinite(result).all():
        raise HomographyError("H 不能包含 NaN 或 Inf")
    magnitude = float(np.max(np.abs(result)))
    if magnitude == 0.0 or not math.isfinite(magnitude):
        raise HomographyError("H 不能是零矩阵")
    normalized = result / magnitude
    try:
        rank = int(np.linalg.matrix_rank(normalized))
    except np.linalg.LinAlgError as error:
        raise HomographyError("H 的矩阵秩计算失败") from error
    if rank != 3:
        raise HomographyError("H 秩不足 3，无法进行可逆投影")
    try:
        determinant = float(np.linalg.det(normalized))
    except np.linalg.LinAlgError as error:
        raise HomographyError("H 行列式计算失败") from error
    if not math.isfinite(determinant) or determinant == 0.0:
        raise HomographyError("H 行列式为零，无法进行投影")
    return result.copy()


def invert_homography(matrix: Any) -> NDArray[np.float64]:
    """返回 ``H`` 的逆矩阵；输入无效或奇异时抛出 ``HomographyError``。"""

    validated = validate_homography_matrix(matrix)
    normalized = validated / float(np.max(np.abs(validated)))
    try:
        # 单应性矩阵只定义到非零比例因子；归一化后求逆可避免极大/极小尺度溢出。
        inverse = np.linalg.inv(normalized)
    except np.linalg.LinAlgError as error:
        raise HomographyError("H 不可逆") from error
    if not np.isfinite(inverse).all():
        raise HomographyError("H 的逆矩阵包含非有限数值")
    return inverse


def _project(
    matrix: NDArray[np.float64],
    homogeneous_points: NDArray[np.float64],
    *,
    denominator_epsilon: float,
    direction: str,
) -> NDArray[np.float64]:
    if (
        isinstance(denominator_epsilon, bool)
        or not isinstance(denominator_epsilon, (int, float))
        or not math.isfinite(float(denominator_epsilon))
        or denominator_epsilon <= 0
    ):
        raise ProjectionError("denominator_epsilon 必须是有限正数")

    normalized = matrix / float(np.max(np.abs(matrix)))
    projected_h = homogeneous_points @ normalized.T
    denominator = projected_h[:, 2]
    denominator_row_norm = float(np.linalg.norm(normalized[2, :]))
    point_norm = np.linalg.norm(homogeneous_points, axis=1)
    scale = denominator_row_norm * point_norm
    if not math.isfinite(denominator_row_norm) or not np.isfinite(scale).all():
        raise ProjectionError(f"{direction} 投影的数值尺度溢出")
    threshold = float(denominator_epsilon) * np.maximum(
        scale, np.finfo(np.float64).tiny
    )
    critical = np.flatnonzero(np.abs(denominator) <= threshold)
    if critical.size:
        index = int(critical[0])
        raise ProjectionError(
            f"{direction} 投影第 {index} 个点时分母接近零："
            f"{float(denominator[index]):.3e}"
        )
    result = projected_h[:, :2] / denominator[:, None]
    if not np.isfinite(result).all():
        raise ProjectionError(f"{direction} 投影结果包含 NaN 或 Inf")
    return result


def pixels_to_world(
    matrix: Any,
    image_points: Any,
    *,
    denominator_epsilon: float = DEFAULT_DENOMINATOR_EPS,
) -> NDArray[np.float64]:
    """把 ``N×2`` 图像像素坐标批量转换为 ``N×2`` 世界米制坐标。"""

    homography = validate_homography_matrix(matrix)
    points = _as_points(image_points, "image_points")
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float64)
    homogeneous = np.column_stack(
        (points, np.ones(len(points), dtype=np.float64))
    )
    return _project(
        homography,
        homogeneous,
        denominator_epsilon=denominator_epsilon,
        direction="像素到世界",
    )


def pixel_to_world(
    matrix: Any,
    point: Any,
    *,
    denominator_epsilon: float = DEFAULT_DENOMINATOR_EPS,
) -> tuple[float, float]:
    """把单个图像像素位置转换为世界米制坐标。"""

    uv = _as_point(point, "image_point")
    result = pixels_to_world(
        matrix,
        np.asarray(uv, dtype=np.float64),
        denominator_epsilon=denominator_epsilon,
    )[0]
    return float(result[0]), float(result[1])


def worlds_to_pixels(
    image_to_world_matrix: Any,
    world_points: Any,
    *,
    denominator_epsilon: float = DEFAULT_DENOMINATOR_EPS,
) -> NDArray[np.float64]:
    """使用 ``H`` 的逆矩阵把世界米制坐标批量恢复到图像像素。"""

    inverse = invert_homography(image_to_world_matrix)
    points = _as_points(world_points, "world_points")
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float64)
    homogeneous = np.column_stack(
        (points, np.ones(len(points), dtype=np.float64))
    )
    return _project(
        inverse,
        homogeneous,
        denominator_epsilon=denominator_epsilon,
        direction="世界到像素",
    )


def world_to_pixel(
    image_to_world_matrix: Any,
    world_point: Any,
    *,
    denominator_epsilon: float = DEFAULT_DENOMINATOR_EPS,
) -> tuple[float, float]:
    xy = _as_point(world_point, "world_point")
    result = worlds_to_pixels(
        image_to_world_matrix,
        np.asarray(xy, dtype=np.float64),
        denominator_epsilon=denominator_epsilon,
    )[0]
    return float(result[0]), float(result[1])


def _parse_correspondences(
    correspondences: Sequence[Mapping[str, Any]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if not isinstance(correspondences, Sequence) or isinstance(
        correspondences, (str, bytes)
    ):
        raise HomographyError("correspondences 必须是点对列表")
    image_points: list[tuple[float, float]] = []
    world_points: list[tuple[float, float]] = []
    for index, item in enumerate(correspondences):
        if not isinstance(item, Mapping):
            raise HomographyError(f"correspondences[{index}] 必须是映射")
        if "image_px" not in item or "world_xy_m" not in item:
            raise HomographyError(
                f"correspondences[{index}] 需要 image_px 与 world_xy_m"
            )
        try:
            image_point = _as_point(
                item["image_px"], f"correspondences[{index}].image_px"
            )
            world_point = _as_point(
                item["world_xy_m"], f"correspondences[{index}].world_xy_m"
            )
        except ProjectionError as error:
            raise HomographyError(str(error)) from error
        image_points.append(image_point)
        world_points.append(world_point)
    return (
        np.asarray(image_points, dtype=np.float64).reshape(-1, 2),
        np.asarray(world_points, dtype=np.float64).reshape(-1, 2),
    )


def _assert_non_degenerate_points(
    points: NDArray[np.float64], label: str
) -> None:
    if len(points) < 4:
        raise HomographyError(f"{label} 至少需要 4 个非退化点")
    rounded = np.round(points, decimals=12)
    if len(np.unique(rounded, axis=0)) < 4:
        raise HomographyError(f"{label} 至少需要 4 个互不相同的点")
    centered = points - points.mean(axis=0)
    scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if scale <= np.finfo(np.float64).eps:
        raise HomographyError(f"{label} 全部重合")
    singular_values = np.linalg.svd(centered, compute_uv=False)
    if len(singular_values) < 2 or singular_values[1] <= 1e-12 * scale:
        raise HomographyError(f"{label} 共线，无法确定单应性")
    if len(points) == 4:
        tolerance = 1e-12 * scale * scale
        for first, second, third in combinations(range(4), 3):
            a = points[second] - points[first]
            b = points[third] - points[first]
            area = abs(float(a[0] * b[1] - a[1] * b[0]))
            if area <= tolerance:
                raise HomographyError(
                    f"{label} 的前四个拟合点中存在三点共线"
                )


def fit_homography(
    correspondences: Sequence[Mapping[str, Any]],
    ransac_threshold_m: float = 0.05,
) -> tuple[NDArray[np.float64], list[int]]:
    """由图像/世界地面对应点拟合 ``H_image→world``。

    恰好 4 点时直接求解；更多点使用 RANSAC，阈值单位为目标世界坐标米。
    """

    if (
        isinstance(ransac_threshold_m, bool)
        or not isinstance(ransac_threshold_m, (int, float))
        or not math.isfinite(float(ransac_threshold_m))
        or ransac_threshold_m <= 0
    ):
        raise HomographyError("ransac_threshold_m 必须是有限正数")
    image_points, world_points = _parse_correspondences(correspondences)
    if len(image_points) < 4:
        raise HomographyError("拟合单应矩阵至少需要 4 组对应点")
    _assert_non_degenerate_points(image_points, "图像拟合点")
    _assert_non_degenerate_points(world_points, "世界拟合点")

    method = 0 if len(image_points) == 4 else cv2.RANSAC
    try:
        matrix, mask = cv2.findHomography(
            image_points,
            world_points,
            method,
            float(ransac_threshold_m),
        )
    except cv2.error as error:
        raise HomographyError(f"OpenCV 单应性求解失败：{error}") from error
    if matrix is None:
        raise HomographyError("对应点退化，无法求出有限的 3×3 单应矩阵")
    try:
        matrix = validate_homography_matrix(matrix)
    except HomographyError as error:
        raise HomographyError(f"拟合结果无效：{error}") from error
    inliers = (
        np.flatnonzero(mask.reshape(-1)).tolist()
        if mask is not None
        else list(range(len(image_points)))
    )
    if len(inliers) < 4:
        raise HomographyError("RANSAC 内点少于 4 组，拟合结果无效")
    if len(inliers) == 4:
        _assert_non_degenerate_points(image_points[inliers], "图像内点")
        _assert_non_degenerate_points(world_points[inliers], "世界内点")
    return matrix, inliers


# 兼容旧工具的命名；主体实现只有 fit_homography 一份。
fit_matrix = fit_homography
project = pixels_to_world


def validation_statistics(
    validation_results: Sequence[Mapping[str, Any]],
) -> tuple[float | None, float | None]:
    """返回独立验证点的平均误差与最大误差（米）。"""

    errors = [float(item["error_m"]) for item in validation_results]
    if not errors or not np.isfinite(errors).all():
        return None, None
    return float(np.mean(errors)), float(np.max(errors))


def validate_mapping(
    matrix: Any,
    validation_points: Sequence[Mapping[str, Any]],
    *,
    map_size: tuple[float, float] | None = None,
    denominator_epsilon: float = DEFAULT_DENOMINATOR_EPS,
) -> list[dict[str, Any]]:
    """用独立点检查 H，不把这些点混入拟合过程。"""

    homography = validate_homography_matrix(matrix)
    if not isinstance(validation_points, Sequence) or isinstance(
        validation_points, (str, bytes)
    ):
        raise HomographyError("validation_points 必须是列表")
    if map_size is not None:
        if not isinstance(map_size, (list, tuple)) or len(map_size) != 2:
            raise ProjectionError("map_size 必须是 [width_m, height_m]")
        map_width = float(map_size[0])
        map_height = float(map_size[1])
        if (
            not math.isfinite(map_width)
            or not math.isfinite(map_height)
            or map_width <= 0
            or map_height <= 0
        ):
            raise ProjectionError("map_size 的宽高必须是有限正数")
    else:
        map_width = map_height = 0.0

    pixel_points: list[tuple[float, float]] = []
    reference_points: list[tuple[float, float]] = []
    for index, item in enumerate(validation_points):
        if not isinstance(item, Mapping):
            raise HomographyError(f"validation_points[{index}] 必须是映射")
        if "image_px" not in item:
            raise HomographyError(f"validation_points[{index}] 缺少 image_px")
        reference = item.get("world_xy_m", item.get("reference_xy_m"))
        if reference is None:
            raise HomographyError(
                f"validation_points[{index}] 缺少 world_xy_m/reference_xy_m"
            )
        try:
            pixel_points.append(
                _as_point(item["image_px"], f"validation_points[{index}].image_px")
            )
            reference_points.append(
                _as_point(reference, f"validation_points[{index}].world_xy_m")
            )
        except ProjectionError as error:
            raise HomographyError(str(error)) from error

    if not pixel_points:
        return []
    estimated = pixels_to_world(
        homography,
        np.asarray(pixel_points, dtype=np.float64),
        denominator_epsilon=denominator_epsilon,
    )
    results: list[dict[str, Any]] = []
    for pixel, reference, predicted in zip(
        pixel_points, reference_points, estimated
    ):
        error = float(np.linalg.norm(predicted - np.asarray(reference)))
        if not math.isfinite(error):
            raise ProjectionError("独立验证点误差不是有限数值")
        inside_map = (
            bool(
                0.0 <= predicted[0] <= map_width
                and 0.0 <= predicted[1] <= map_height
            )
            if map_size is not None
            else None
        )
        results.append(
            {
                "image_px": [float(pixel[0]), float(pixel[1])],
                "reference_xy_m": [float(reference[0]), float(reference[1])],
                "predicted_xy_m": [float(predicted[0]), float(predicted[1])],
                "error_m": error,
                "inside_map": inside_map,
            }
        )
    return results
