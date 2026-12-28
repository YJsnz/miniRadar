"""MiniRadar 配置读取、校验、路径解析与几何一致性检查。

配置文件均使用 ``yaml.safe_load`` 兼容的安全加载器读取；重复字段、未知字段、
错误类型、无效矩阵和坐标几何不一致都会抛出带上下文的 :class:`ConfigError`。
配置内的相对路径统一相对于项目根目录解析。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from .types import Point2D


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_SOURCES = frozenset({"synthetic", "industrial", "video", "webcam"})


class ConfigError(ValueError):
    """配置内容、字段或几何关系无效。"""


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """在 YAML 安全加载基础上拒绝重复映射键。"""


def _construct_unique_mapping(
    loader: _UniqueKeySafeLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    if not isinstance(node, yaml.MappingNode):
        raise yaml.constructor.ConstructorError(
            None, None, "预期 YAML 映射", node.start_mark
        )
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as error:
            raise yaml.constructor.ConstructorError(
                None, None, "YAML 映射键必须是标量", key_node.start_mark
            ) from error
        if duplicate:
            raise yaml.constructor.ConstructorError(
                None, None, f"YAML 映射存在重复字段：{key}", key_node.start_mark
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def resolve_path(value: str | Path, root: str | Path = PROJECT_ROOT) -> Path:
    """解析项目内相对路径；绝对路径保持原样并规范化。"""

    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ConfigError("路径必须是非空字符串或 Path")
    base = Path(root).expanduser().resolve()
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    try:
        return candidate.resolve()
    except OSError as error:
        raise ConfigError(f"无法解析路径 {value!r}：{error}") from error


def load_yaml(
    path: str | Path,
    *,
    root: str | Path = PROJECT_ROOT,
    allow_empty: bool = False,
) -> dict[str, Any]:
    """安全加载单个 YAML 映射，拒绝未知 Python 标签和重复键。"""

    source = resolve_path(path, root)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as error:
        raise ConfigError(f"无法读取 YAML 文件 {source}：{error}") from error
    try:
        data = yaml.load(text, Loader=_UniqueKeySafeLoader)
    except yaml.YAMLError as error:
        raise ConfigError(f"YAML 格式无效：{source}：{error}") from error
    if data is None:
        if allow_empty:
            return {}
        raise ConfigError(f"YAML 文件为空：{source}")
    if not isinstance(data, dict):
        raise ConfigError(f"YAML 顶层必须是映射：{source}")
    return data


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{label} 必须是 YAML 映射")
    return value


def _check_keys(
    values: Mapping[str, Any], label: str, allowed: set[str] | frozenset[str]
) -> None:
    unknown = sorted(str(key) for key in values if key not in allowed)
    if unknown:
        raise ConfigError(f"{label} 包含未知字段：{', '.join(unknown)}")


def _as_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{label} 必须是 true 或 false")
    return value


def _as_str(value: Any, label: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{label} 必须是字符串")
    result = value.strip()
    if not allow_empty and not result:
        raise ConfigError(f"{label} 不能为空")
    return result


def _as_int(
    value: Any,
    label: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{label} 必须是整数")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{label} 不能小于 {minimum}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{label} 不能大于 {maximum}")
    return value


def _as_float(
    value: Any,
    label: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    minimum_inclusive: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{label} 必须是数值")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"{label} 必须是有限数值")
    if minimum is not None:
        if minimum_inclusive and result < minimum:
            raise ConfigError(f"{label} 不能小于 {minimum}")
        if not minimum_inclusive and result <= minimum:
            raise ConfigError(f"{label} 必须大于 {minimum}")
    if maximum is not None and result > maximum:
        raise ConfigError(f"{label} 不能大于 {maximum}")
    return result


def _pair(
    value: Any,
    label: str,
    *,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> Point2D:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ConfigError(f"{label} 必须是二元素列表")
    result: list[float] = []
    for index, item in enumerate(value):
        minimum = 0.0 if strictly_positive or non_negative else None
        item_value = _as_float(
            item,
            f"{label}[{index}]",
            minimum=minimum,
            minimum_inclusive=not strictly_positive,
        )
        result.append(item_value)
    return (result[0], result[1])


def _matrix(value: Any, rows: int, columns: int, label: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ConfigError(f"{label} 必须是 {rows}×{columns} 数值矩阵") from error
    if array.shape != (rows, columns):
        raise ConfigError(f"{label} 必须是 {rows}×{columns} 矩阵")
    if not np.isfinite(array).all():
        raise ConfigError(f"{label} 不能包含 NaN 或 Inf")
    return array.copy()


def _image_size(value: Any, label: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ConfigError(f"{label} 必须是 [width, height]")
    width = _as_int(value[0], f"{label}[0]", minimum=1)
    height = _as_int(value[1], f"{label}[1]", minimum=1)
    return (width, height)


def _optional_path(
    value: Any, label: str, root: Path
) -> Path | None:
    if value is None:
        return None
    return resolve_path(_as_str(value, label), root)


@dataclass(frozen=True, slots=True)
class SystemConfig:
    source: str = "synthetic"
    headless: bool = False
    record: bool = True
    queue_size: int = 2


@dataclass(frozen=True, slots=True)
class CameraConfig:
    source: str = "synthetic"
    device_index: int | None = None
    serial: str | None = None
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    exposure_us: int = 11000
    gain: float | None = None
    timeout_ms: int = 1000
    video: Path | None = None


@dataclass(frozen=True, slots=True)
class MapConfig:
    image: Path
    width_m: float = 8.0
    height_m: float = 8.0
    pixels_per_meter: int = 100
    origin: str = "bottom_left"
    x_axis: str = "right"
    y_axis: str = "up"
    grid_m: float | None = 1.0
    grid_cells: tuple[int, int] | None = (8, 8)


@dataclass(frozen=True, slots=True)
class IntrinsicsConfig:
    valid: bool = False
    simulated: bool = False
    schema: str | None = None
    distortion_model: str = "opencv_pinhole_5"
    physical_validation_confirmed: bool = False
    image_size: tuple[int, int] | None = None
    K: np.ndarray | None = None
    D: np.ndarray | None = None
    K_new: np.ndarray | None = None
    geometry_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class HomographyConfig:
    valid: bool = False
    simulated: bool = False
    schema: str | None = None
    H: np.ndarray | None = None
    geometry_id: str | None = None
    image_size: tuple[int, int] | None = None
    map_size: tuple[float, float] | None = None
    origin: str = "bottom_left"
    correspondences: tuple[Any, ...] = ()
    validation_points: tuple[Any, ...] = ()
    validation_confirmed: bool = False
    metadata: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class ModelConfig:
    weights: Path
    format: str
    input_size: tuple[int, int]
    class_names: tuple[str, ...]
    target_classes: tuple[str, ...]
    confidence_threshold: float = 0.25
    nms_iou_threshold: float = 0.45
    roi_canvas_size: tuple[int, int] | None = None
    roi_margin_ratio: float = 0.0


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    device: str
    simulated: bool
    vehicle: ModelConfig
    armor: ModelConfig
    schema: str | None = None


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    min_hits: int = 3
    max_lost_s: float = 1.0
    min_iou: float = 0.2


@dataclass(frozen=True, slots=True)
class BoxKalmanConfig:
    sigma_accel_px_s2: Point2D = (30.0, 30.0)
    sigma_size_accel_px_s2: Point2D = (10.0, 10.0)
    sigma_measurement_px: Point2D = (2.0, 2.0)
    sigma_size_measurement_px: Point2D = (2.0, 2.0)
    initial_position_std_px: float = 10.0
    initial_size_std_px: float = 10.0
    initial_velocity_std_px_s: float = 80.0
    initial_size_velocity_std_px_s: float = 40.0
    max_predict_s: float = 1.0


@dataclass(frozen=True, slots=True)
class WorldKalmanConfig:
    sigma_accel_mps2: Point2D = (2.0, 2.0)
    sigma_measurement_m: Point2D = (0.10, 0.10)
    initial_position_std_m: float = 0.2
    initial_velocity_std_mps: float = 2.0
    gate_mahalanobis_sq: float = 9.21
    max_predict_s: float = 0.5


@dataclass(frozen=True, slots=True)
class KalmanConfig:
    box: BoxKalmanConfig = field(default_factory=BoxKalmanConfig)
    world: WorldKalmanConfig = field(default_factory=WorldKalmanConfig)


@dataclass(frozen=True, slots=True)
class SyntheticTargetConfig:
    ground_truth_id: str
    robot_id: str
    start_xy_m: Point2D
    velocity_mps: Point2D


@dataclass(frozen=True, slots=True)
class SyntheticCameraConfig:
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    seed: int = 2027


@dataclass(frozen=True, slots=True)
class SyntheticDetectionConfig:
    simulated: bool
    mode: str
    confidence_threshold: float
    targets: tuple[SyntheticTargetConfig, ...]


@dataclass(frozen=True, slots=True)
class SyntheticConfig:
    simulated: bool
    schema: str
    camera: SyntheticCameraConfig
    intrinsics: IntrinsicsConfig
    homography: HomographyConfig
    detection: SyntheticDetectionConfig


@dataclass(frozen=True, slots=True)
class ApplicationConfig:
    root: Path
    system: SystemConfig
    camera: CameraConfig
    map: MapConfig
    intrinsics: IntrinsicsConfig
    homography: HomographyConfig
    detector: DetectorConfig
    tracker: TrackerConfig
    kalman: KalmanConfig


def _parse_system(values: Mapping[str, Any]) -> SystemConfig:
    _check_keys(values, "system.yaml", {"source", "headless", "record", "queue_size"})
    source = _as_str(values.get("source", "synthetic"), "system.source")
    if source not in SUPPORTED_SOURCES:
        raise ConfigError(
            f"system.source 必须是 {sorted(SUPPORTED_SOURCES)} 之一"
        )
    return SystemConfig(
        source=source,
        headless=_as_bool(values.get("headless", False), "system.headless"),
        record=_as_bool(values.get("record", True), "system.record"),
        queue_size=_as_int(
            values.get("queue_size", 2), "system.queue_size", minimum=1
        ),
    )


def _parse_camera(values: Mapping[str, Any], root: Path) -> CameraConfig:
    _check_keys(
        values,
        "camera.yaml",
        {
            "source",
            "device_index",
            "serial",
            "width",
            "height",
            "fps",
            "exposure_us",
            "gain",
            "timeout_ms",
            "video",
        },
    )
    source = _as_str(values.get("source", "synthetic"), "camera.source")
    if source not in SUPPORTED_SOURCES:
        raise ConfigError(
            f"camera.source 必须是 {sorted(SUPPORTED_SOURCES)} 之一"
        )
    device_index = values.get("device_index")
    if device_index is not None:
        device_index = _as_int(device_index, "camera.device_index", minimum=0)
    serial = values.get("serial")
    if serial is not None:
        serial = _as_str(serial, "camera.serial")
    gain = values.get("gain")
    if gain is not None:
        gain = _as_float(gain, "camera.gain", minimum=0.0)
    return CameraConfig(
        source=source,
        device_index=device_index,
        serial=serial,
        width=_as_int(values.get("width", 1280), "camera.width", minimum=1),
        height=_as_int(values.get("height", 720), "camera.height", minimum=1),
        fps=_as_float(
            values.get("fps", 30.0), "camera.fps", minimum=0.0, minimum_inclusive=False
        ),
        exposure_us=_as_int(
            values.get("exposure_us", 11000), "camera.exposure_us", minimum=1
        ),
        gain=gain,
        timeout_ms=_as_int(
            values.get("timeout_ms", 1000), "camera.timeout_ms", minimum=1
        ),
        video=_optional_path(values.get("video"), "camera.video", root),
    )


def _parse_map(values: Mapping[str, Any], root: Path) -> MapConfig:
    _check_keys(
        values,
        "map.yaml",
        {
            "image",
            "map_image",
            "width_m",
            "height_m",
            "pixels_per_meter",
            "grid_cells",
            "grid_m",
            "origin",
            "x_axis",
            "y_axis",
        },
    )
    if values.get("image") is not None and values.get("map_image") is not None:
        raise ConfigError("map.yaml 的 image 与 map_image 只能填写一个")
    image_value = values.get("image", values.get("map_image", "assets/maps/field.png"))
    image_path = resolve_path(_as_str(image_value, "map.image"), root)
    width_m = _as_float(
        values.get("width_m", 8.0), "map.width_m", minimum=0.0, minimum_inclusive=False
    )
    height_m = _as_float(
        values.get("height_m", 8.0), "map.height_m", minimum=0.0, minimum_inclusive=False
    )
    pixels_per_meter = _as_int(
        values.get("pixels_per_meter", 100), "map.pixels_per_meter", minimum=1
    )
    origin = _as_str(values.get("origin", "bottom_left"), "map.origin")
    x_axis = _as_str(values.get("x_axis", "right"), "map.x_axis")
    y_axis = _as_str(values.get("y_axis", "up"), "map.y_axis")
    if origin != "bottom_left" or x_axis != "right" or y_axis != "up":
        raise ConfigError(
            "map.yaml 必须使用 origin=bottom_left、x_axis=right、y_axis=up"
        )

    grid_m: float | None = None
    if values.get("grid_m") is not None:
        grid_m = _as_float(
            values["grid_m"],
            "map.grid_m",
            minimum=0.0,
            minimum_inclusive=False,
        )

    grid_cells: tuple[int, int] | None = None
    if values.get("grid_cells") is not None:
        raw_cells = values["grid_cells"]
        if not isinstance(raw_cells, (list, tuple)) or len(raw_cells) != 2:
            raise ConfigError("map.grid_cells 必须是 [columns, rows]")
        grid_cells = (
            _as_int(raw_cells[0], "map.grid_cells[0]", minimum=1),
            _as_int(raw_cells[1], "map.grid_cells[1]", minimum=1),
        )
        derived_x = width_m / grid_cells[0]
        derived_y = height_m / grid_cells[1]
        if grid_m is None:
            if not math.isclose(derived_x, derived_y, rel_tol=1e-6, abs_tol=1e-9):
                raise ConfigError("map.grid_cells 产生的横纵网格尺寸不一致")
            grid_m = derived_x
        elif (
            not math.isclose(grid_m, derived_x, rel_tol=1e-6, abs_tol=1e-9)
            or not math.isclose(grid_m, derived_y, rel_tol=1e-6, abs_tol=1e-9)
        ):
            raise ConfigError("map.grid_m 与 grid_cells/场地尺寸不一致")
    elif grid_m is not None:
        columns = width_m / grid_m
        rows = height_m / grid_m
        if (
            not math.isclose(columns, round(columns), abs_tol=1e-6)
            or not math.isclose(rows, round(rows), abs_tol=1e-6)
            or round(columns) < 1
            or round(rows) < 1
        ):
            raise ConfigError("map.grid_m 无法整除场地尺寸")
        grid_cells = (int(round(columns)), int(round(rows)))
    return MapConfig(
        image=image_path,
        width_m=width_m,
        height_m=height_m,
        pixels_per_meter=pixels_per_meter,
        origin=origin,
        x_axis=x_axis,
        y_axis=y_axis,
        grid_m=grid_m,
        grid_cells=grid_cells,
    )


_INTRINSICS_KEYS = {
    "schema",
    "valid",
    "simulated",
    "physical_validation_confirmed",
    "distortion_model",
    "image_size",
    "K",
    "D",
    "K_new",
    "geometry_id",
    "rms_px",
    "reprojection_rms_px",
    "board",
    "accepted_images",
    "rejected_images",
    "created_at_utc",
    "source_directory",
    "capture_metadata",
    "quality_check",
    "note",
}
_INTRINSICS_METADATA_KEYS = _INTRINSICS_KEYS - {
    "schema",
    "valid",
    "simulated",
    "physical_validation_confirmed",
    "distortion_model",
    "image_size",
    "K",
    "D",
    "K_new",
    "geometry_id",
}


def _parse_intrinsics(
    values: Mapping[str, Any], label: str = "camera_intrinsics.yaml"
) -> IntrinsicsConfig:
    _check_keys(values, label, _INTRINSICS_KEYS)
    valid = _as_bool(values.get("valid", False), f"{label}.valid")
    simulated = _as_bool(values.get("simulated", False), f"{label}.simulated")
    schema = values.get("schema")
    if schema is not None:
        schema = _as_str(schema, f"{label}.schema")
    distortion_model = _as_str(
        values.get("distortion_model", "opencv_pinhole_5"),
        f"{label}.distortion_model",
    )
    physical = _as_bool(
        values.get("physical_validation_confirmed", False),
        f"{label}.physical_validation_confirmed",
    )
    image_size = (
        _image_size(values["image_size"], f"{label}.image_size")
        if values.get("image_size") is not None
        else None
    )
    matrix = (
        _matrix(values["K"], 3, 3, f"{label}.K")
        if values.get("K") is not None
        else None
    )
    distortion: np.ndarray | None = None
    if values.get("D") is not None:
        try:
            raw_distortion = np.asarray(values["D"], dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ConfigError(f"{label}.D 必须是五参数数值列表") from error
        if raw_distortion.shape == (1, 5):
            raw_distortion = raw_distortion.reshape(5)
        if raw_distortion.shape != (5,):
            raise ConfigError(f"{label}.D 必须是五参数列表")
        if not np.isfinite(raw_distortion).all():
            raise ConfigError(f"{label}.D 不能包含 NaN 或 Inf")
        distortion = raw_distortion.copy()
    new_matrix = (
        _matrix(values["K_new"], 3, 3, f"{label}.K_new")
        if values.get("K_new") is not None
        else None
    )
    geometry_id = values.get("geometry_id")
    if geometry_id is not None:
        geometry_id = _as_str(geometry_id, f"{label}.geometry_id")

    for name, matrix_value in (("K", matrix), ("K_new", new_matrix)):
        if matrix_value is not None:
            determinant = float(np.linalg.det(matrix_value))
            if not math.isfinite(determinant) or abs(determinant) < 1e-12:
                raise ConfigError(f"{label}.{name} 必须是可逆内参矩阵")
    if valid:
        missing = [
            name
            for name, item in (
                ("K", matrix),
                ("D", distortion),
                ("K_new", new_matrix),
                ("image_size", image_size),
                ("geometry_id", geometry_id),
            )
            if item is None
        ]
        if missing:
            raise ConfigError(
                f"{label} 标记 valid=true，但缺少字段：{', '.join(missing)}"
            )

    metadata = {
        key: values[key]
        for key in _INTRINSICS_METADATA_KEYS
        if key in values
    }
    result = IntrinsicsConfig(
        valid=valid,
        simulated=simulated,
        schema=schema,
        distortion_model=distortion_model,
        physical_validation_confirmed=physical,
        image_size=image_size,
        K=matrix,
        D=distortion,
        K_new=new_matrix,
        geometry_id=geometry_id,
        metadata=metadata,
    )
    if result.simulated and result.valid:
        expected = compute_intrinsics_geometry_id(result)
        if result.geometry_id != expected:
            raise ConfigError(
                f"{label}.geometry_id 与 simulated 内参参数不一致；"
                f"应为 {expected}"
            )
    return result


_HOMOGRAPHY_KEYS = {
    "schema",
    "valid",
    "simulated",
    "H",
    "geometry_id",
    "image_size",
    "map_size",
    "origin",
    "correspondences",
    "validation_points",
    "validation_confirmed",
    "created_at_utc",
    "note",
    "source_image",
    "camera_source",
    "camera_metadata",
    "fit_statistics",
}
_HOMOGRAPHY_METADATA_KEYS = {
    "created_at_utc",
    "note",
    "source_image",
    "camera_source",
    "camera_metadata",
    "fit_statistics",
}


def _parse_homography(
    values: Mapping[str, Any], label: str = "homography.yaml"
) -> HomographyConfig:
    _check_keys(values, label, _HOMOGRAPHY_KEYS)
    valid = _as_bool(values.get("valid", False), f"{label}.valid")
    simulated = _as_bool(values.get("simulated", False), f"{label}.simulated")
    schema = values.get("schema")
    if schema is not None:
        schema = _as_str(schema, f"{label}.schema")
    matrix = (
        _matrix(values["H"], 3, 3, f"{label}.H")
        if values.get("H") is not None
        else None
    )
    if matrix is not None and np.linalg.matrix_rank(matrix) != 3:
        raise ConfigError(f"{label}.H 必须是秩为 3 的可逆矩阵")
    geometry_id = values.get("geometry_id")
    if geometry_id is not None:
        geometry_id = _as_str(geometry_id, f"{label}.geometry_id")
    image_size = (
        _image_size(values["image_size"], f"{label}.image_size")
        if values.get("image_size") is not None
        else None
    )
    map_size_raw = values.get("map_size")
    map_size: tuple[float, float] | None = None
    if map_size_raw is not None:
        if not isinstance(map_size_raw, (list, tuple)) or len(map_size_raw) != 2:
            raise ConfigError(f"{label}.map_size 必须是 [width_m, height_m]")
        map_size = (
            _as_float(
                map_size_raw[0],
                f"{label}.map_size[0]",
                minimum=0.0,
                minimum_inclusive=False,
            ),
            _as_float(
                map_size_raw[1],
                f"{label}.map_size[1]",
                minimum=0.0,
                minimum_inclusive=False,
            ),
        )
    origin = _as_str(values.get("origin", "bottom_left"), f"{label}.origin")
    if origin != "bottom_left":
        raise ConfigError(f"{label}.origin 必须为 bottom_left")
    correspondences = values.get("correspondences", [])
    validation_points = values.get("validation_points", [])
    for field_name, raw_list in (
        ("correspondences", correspondences),
        ("validation_points", validation_points),
    ):
        if not isinstance(raw_list, list):
            raise ConfigError(f"{label}.{field_name} 必须是列表")
    validation_confirmed = _as_bool(
        values.get("validation_confirmed", False),
        f"{label}.validation_confirmed",
    )
    if valid:
        missing = [
            name
            for name, item in (
                ("H", matrix),
                ("geometry_id", geometry_id),
                ("image_size", image_size),
            )
            if item is None
        ]
        if missing:
            raise ConfigError(
                f"{label} 标记 valid=true，但缺少字段：{', '.join(missing)}"
            )
        if not validation_confirmed or not validation_points:
            raise ConfigError(
                f"{label} 标记 valid=true，必须包含独立 validation_points "
                "且 validation_confirmed=true"
            )
    return HomographyConfig(
        valid=valid,
        simulated=simulated,
        schema=schema,
        H=matrix,
        geometry_id=geometry_id,
        image_size=image_size,
        map_size=map_size,
        origin=origin,
        correspondences=tuple(correspondences),
        validation_points=tuple(validation_points),
        validation_confirmed=validation_confirmed,
        metadata={
            key: values[key] for key in _HOMOGRAPHY_METADATA_KEYS if key in values
        },
    )


_MODEL_KEYS = {
    "weights",
    "format",
    "input_size",
    "roi_canvas_size",
    "roi_margin_ratio",
    "class_names",
    "target_classes",
    "confidence_threshold",
    "nms_iou_threshold",
}


def _parse_model(
    values: Any, label: str, root: Path, *, require_targets: bool
) -> ModelConfig:
    mapping = _mapping(values, label)
    _check_keys(mapping, label, _MODEL_KEYS)
    if mapping.get("weights") is None:
        raise ConfigError(f"{label}.weights 缺失")
    weights = resolve_path(_as_str(mapping["weights"], f"{label}.weights"), root)
    model_format = _as_str(mapping.get("format"), f"{label}.format")
    input_size_raw = mapping.get("input_size")
    if not isinstance(input_size_raw, (list, tuple)) or len(input_size_raw) != 2:
        raise ConfigError(f"{label}.input_size 必须是 [height, width]")
    input_size = (
        _as_int(input_size_raw[0], f"{label}.input_size[0]", minimum=1),
        _as_int(input_size_raw[1], f"{label}.input_size[1]", minimum=1),
    )
    roi_canvas_size: tuple[int, int] | None = None
    if mapping.get("roi_canvas_size") is not None:
        raw_roi = mapping["roi_canvas_size"]
        if not isinstance(raw_roi, (list, tuple)) or len(raw_roi) != 2:
            raise ConfigError(f"{label}.roi_canvas_size 必须是 [height, width]")
        roi_canvas_size = (
            _as_int(raw_roi[0], f"{label}.roi_canvas_size[0]", minimum=1),
            _as_int(raw_roi[1], f"{label}.roi_canvas_size[1]", minimum=1),
        )
    raw_names = mapping.get("class_names")
    if not isinstance(raw_names, list) or not raw_names:
        raise ConfigError(f"{label}.class_names 必须是非空列表")
    class_names = tuple(_as_str(item, f"{label}.class_names") for item in raw_names)
    if len(set(class_names)) != len(class_names):
        raise ConfigError(f"{label}.class_names 不能包含重复类别")
    raw_targets = mapping.get("target_classes")
    if raw_targets is None:
        if require_targets:
            raise ConfigError(f"{label}.target_classes 缺失")
        targets = class_names
    else:
        if not isinstance(raw_targets, list) or not raw_targets:
            raise ConfigError(f"{label}.target_classes 必须是非空列表")
        targets = tuple(
            _as_str(item, f"{label}.target_classes") for item in raw_targets
        )
        if len(set(targets)) != len(targets):
            raise ConfigError(f"{label}.target_classes 不能包含重复类别")
        unknown = sorted(set(targets) - set(class_names))
        if unknown:
            raise ConfigError(
                f"{label}.target_classes 包含未声明类别：{', '.join(unknown)}"
            )
    confidence = _as_float(
        mapping.get("confidence_threshold", 0.25),
        f"{label}.confidence_threshold",
        minimum=0.0,
        maximum=1.0,
    )
    nms_iou = _as_float(
        mapping.get("nms_iou_threshold", 0.45),
        f"{label}.nms_iou_threshold",
        minimum=0.0,
        maximum=1.0,
        minimum_inclusive=False,
    )
    roi_margin_ratio = _as_float(
        mapping.get("roi_margin_ratio", 0.0),
        f"{label}.roi_margin_ratio",
        minimum=0.0,
        maximum=0.5,
    )
    return ModelConfig(
        weights=weights,
        format=model_format,
        input_size=input_size,
        class_names=class_names,
        target_classes=targets,
        confidence_threshold=confidence,
        nms_iou_threshold=nms_iou,
        roi_canvas_size=roi_canvas_size,
        roi_margin_ratio=roi_margin_ratio,
    )


def _parse_detector(values: Mapping[str, Any], root: Path) -> DetectorConfig:
    _check_keys(
        values,
        "detector.yaml",
        {"schema", "device", "simulated", "vehicle", "armor"},
    )
    schema = values.get("schema")
    if schema is not None:
        schema = _as_str(schema, "detector.schema")
    return DetectorConfig(
        device=_as_str(values.get("device", "auto"), "detector.device"),
        simulated=_as_bool(values.get("simulated", False), "detector.simulated"),
        vehicle=_parse_model(
            values.get("vehicle"), "detector.vehicle", root, require_targets=True
        ),
        armor=_parse_model(
            values.get("armor"), "detector.armor", root, require_targets=False
        ),
        schema=schema,
    )


def _parse_tracker(values: Mapping[str, Any]) -> TrackerConfig:
    _check_keys(values, "tracker.yaml", {"min_hits", "max_lost_s", "min_iou"})
    return TrackerConfig(
        min_hits=_as_int(values.get("min_hits", 3), "tracker.min_hits", minimum=1),
        max_lost_s=_as_float(
            values.get("max_lost_s", 1.0),
            "tracker.max_lost_s",
            minimum=0.0,
        ),
        min_iou=_as_float(
            values.get("min_iou", 0.2),
            "tracker.min_iou",
            minimum=0.0,
            maximum=1.0,
        ),
    )


_BOX_KALMAN_KEYS = {
    "sigma_accel_px_s2",
    "sigma_size_accel_px_s2",
    "sigma_measurement_px",
    "sigma_size_measurement_px",
    "initial_position_std_px",
    "initial_size_std_px",
    "initial_velocity_std_px_s",
    "initial_size_velocity_std_px_s",
    "max_predict_s",
}
_WORLD_KALMAN_KEYS = {
    "sigma_accel_mps2",
    "sigma_measurement_m",
    "initial_position_std_m",
    "initial_velocity_std_mps",
    "gate_mahalanobis_sq",
    "max_predict_s",
}


def _parse_box_kalman(values: Any) -> BoxKalmanConfig:
    mapping = _mapping(values, "kalman.box")
    _check_keys(mapping, "kalman.box", _BOX_KALMAN_KEYS)
    defaults = BoxKalmanConfig()
    return BoxKalmanConfig(
        sigma_accel_px_s2=_pair(
            mapping.get("sigma_accel_px_s2", defaults.sigma_accel_px_s2),
            "kalman.box.sigma_accel_px_s2",
            strictly_positive=True,
        ),
        sigma_size_accel_px_s2=_pair(
            mapping.get(
                "sigma_size_accel_px_s2", defaults.sigma_size_accel_px_s2
            ),
            "kalman.box.sigma_size_accel_px_s2",
            strictly_positive=True,
        ),
        sigma_measurement_px=_pair(
            mapping.get("sigma_measurement_px", defaults.sigma_measurement_px),
            "kalman.box.sigma_measurement_px",
            strictly_positive=True,
        ),
        sigma_size_measurement_px=_pair(
            mapping.get(
                "sigma_size_measurement_px", defaults.sigma_size_measurement_px
            ),
            "kalman.box.sigma_size_measurement_px",
            strictly_positive=True,
        ),
        initial_position_std_px=_as_float(
            mapping.get(
                "initial_position_std_px", defaults.initial_position_std_px
            ),
            "kalman.box.initial_position_std_px",
            minimum=0.0,
            minimum_inclusive=False,
        ),
        initial_size_std_px=_as_float(
            mapping.get("initial_size_std_px", defaults.initial_size_std_px),
            "kalman.box.initial_size_std_px",
            minimum=0.0,
            minimum_inclusive=False,
        ),
        initial_velocity_std_px_s=_as_float(
            mapping.get(
                "initial_velocity_std_px_s", defaults.initial_velocity_std_px_s
            ),
            "kalman.box.initial_velocity_std_px_s",
            minimum=0.0,
            minimum_inclusive=False,
        ),
        initial_size_velocity_std_px_s=_as_float(
            mapping.get(
                "initial_size_velocity_std_px_s",
                defaults.initial_size_velocity_std_px_s,
            ),
            "kalman.box.initial_size_velocity_std_px_s",
            minimum=0.0,
            minimum_inclusive=False,
        ),
        max_predict_s=_as_float(
            mapping.get("max_predict_s", defaults.max_predict_s),
            "kalman.box.max_predict_s",
            minimum=0.0,
        ),
    )


def _parse_world_kalman(values: Any) -> WorldKalmanConfig:
    mapping = _mapping(values, "kalman.world")
    _check_keys(mapping, "kalman.world", _WORLD_KALMAN_KEYS)
    defaults = WorldKalmanConfig()
    return WorldKalmanConfig(
        sigma_accel_mps2=_pair(
            mapping.get("sigma_accel_mps2", defaults.sigma_accel_mps2),
            "kalman.world.sigma_accel_mps2",
            strictly_positive=True,
        ),
        sigma_measurement_m=_pair(
            mapping.get("sigma_measurement_m", defaults.sigma_measurement_m),
            "kalman.world.sigma_measurement_m",
            strictly_positive=True,
        ),
        initial_position_std_m=_as_float(
            mapping.get(
                "initial_position_std_m", defaults.initial_position_std_m
            ),
            "kalman.world.initial_position_std_m",
            minimum=0.0,
            minimum_inclusive=False,
        ),
        initial_velocity_std_mps=_as_float(
            mapping.get(
                "initial_velocity_std_mps", defaults.initial_velocity_std_mps
            ),
            "kalman.world.initial_velocity_std_mps",
            minimum=0.0,
            minimum_inclusive=False,
        ),
        gate_mahalanobis_sq=_as_float(
            mapping.get("gate_mahalanobis_sq", defaults.gate_mahalanobis_sq),
            "kalman.world.gate_mahalanobis_sq",
            minimum=0.0,
            minimum_inclusive=False,
        ),
        max_predict_s=_as_float(
            mapping.get("max_predict_s", defaults.max_predict_s),
            "kalman.world.max_predict_s",
            minimum=0.0,
        ),
    )


def _parse_kalman(values: Mapping[str, Any]) -> KalmanConfig:
    _check_keys(values, "kalman.yaml", {"box", "world"})
    return KalmanConfig(
        box=_parse_box_kalman(values.get("box", {}))
        if values.get("box") is not None
        else BoxKalmanConfig(),
        world=_parse_world_kalman(values.get("world", {}))
        if values.get("world") is not None
        else WorldKalmanConfig(),
    )


def load_system_config(
    path: str | Path = "config/system.yaml",
    *,
    root: str | Path = PROJECT_ROOT,
) -> SystemConfig:
    return _parse_system(load_yaml(path, root=root))


def load_camera_config(
    path: str | Path = "config/camera.yaml",
    *,
    root: str | Path = PROJECT_ROOT,
) -> CameraConfig:
    project_root = Path(root).expanduser().resolve()
    return _parse_camera(load_yaml(path, root=project_root), project_root)


def load_map_config(
    path: str | Path = "config/map.yaml",
    *,
    root: str | Path = PROJECT_ROOT,
) -> MapConfig:
    project_root = Path(root).expanduser().resolve()
    return _parse_map(load_yaml(path, root=project_root), project_root)


def load_intrinsics_config(
    path: str | Path = "config/camera_intrinsics.yaml",
    *,
    root: str | Path = PROJECT_ROOT,
) -> IntrinsicsConfig:
    return _parse_intrinsics(load_yaml(path, root=root), str(path))


def load_homography_config(
    path: str | Path = "config/homography.yaml",
    *,
    root: str | Path = PROJECT_ROOT,
) -> HomographyConfig:
    return _parse_homography(load_yaml(path, root=root), str(path))


def load_detector_config(
    path: str | Path = "config/detector.yaml",
    *,
    root: str | Path = PROJECT_ROOT,
) -> DetectorConfig:
    project_root = Path(root).expanduser().resolve()
    return _parse_detector(load_yaml(path, root=project_root), project_root)


def load_tracker_config(
    path: str | Path = "config/tracker.yaml",
    *,
    root: str | Path = PROJECT_ROOT,
) -> TrackerConfig:
    return _parse_tracker(load_yaml(path, root=root))


def load_kalman_config(
    path: str | Path = "config/kalman.yaml",
    *,
    root: str | Path = PROJECT_ROOT,
) -> KalmanConfig:
    return _parse_kalman(load_yaml(path, root=root))


def _application_file(config_dir: Path, name: str) -> Path:
    return config_dir / name


def load_application_config(
    config_dir: str | Path = "config",
    *,
    root: str | Path = PROJECT_ROOT,
    validate_geometry: bool = True,
) -> ApplicationConfig:
    """加载八个正式配置模板，并解析其中路径。"""

    project_root = Path(root).expanduser().resolve()
    directory = resolve_path(config_dir, project_root)
    system = _parse_system(
        load_yaml(_application_file(directory, "system.yaml"), root=project_root)
    )
    camera = _parse_camera(
        load_yaml(_application_file(directory, "camera.yaml"), root=project_root),
        project_root,
    )
    map_config = _parse_map(
        load_yaml(_application_file(directory, "map.yaml"), root=project_root),
        project_root,
    )
    intrinsics = _parse_intrinsics(
        load_yaml(
            _application_file(directory, "camera_intrinsics.yaml"),
            root=project_root,
        ),
        "camera_intrinsics.yaml",
    )
    homography = _parse_homography(
        load_yaml(
            _application_file(directory, "homography.yaml"), root=project_root
        ),
        "homography.yaml",
    )
    detector = _parse_detector(
        load_yaml(_application_file(directory, "detector.yaml"), root=project_root),
        project_root,
    )
    tracker = _parse_tracker(
        load_yaml(_application_file(directory, "tracker.yaml"), root=project_root)
    )
    kalman = _parse_kalman(
        load_yaml(_application_file(directory, "kalman.yaml"), root=project_root)
    )
    if validate_geometry:
        validate_geometry_consistency(intrinsics, homography)
    return ApplicationConfig(
        root=project_root,
        system=system,
        camera=camera,
        map=map_config,
        intrinsics=intrinsics,
        homography=homography,
        detector=detector,
        tracker=tracker,
        kalman=kalman,
    )


# 简短别名，便于命令行和调用方统一使用 load_config。
load_config = load_application_config


_SYNTHETIC_TARGET_KEYS = {
    "ground_truth_id",
    "robot_id",
    "start_xy_m",
    "velocity_mps",
}


def _parse_synthetic_target(values: Any, index: int) -> SyntheticTargetConfig:
    label = f"synthetic.detection.targets[{index}]"
    mapping = _mapping(values, label)
    _check_keys(mapping, label, _SYNTHETIC_TARGET_KEYS)
    return SyntheticTargetConfig(
        ground_truth_id=_as_str(
            mapping.get("ground_truth_id"), f"{label}.ground_truth_id"
        ),
        robot_id=_as_str(mapping.get("robot_id"), f"{label}.robot_id"),
        start_xy_m=_pair(mapping.get("start_xy_m"), f"{label}.start_xy_m"),
        velocity_mps=_pair(
            mapping.get("velocity_mps"), f"{label}.velocity_mps"
        ),
    )


def _parse_synthetic(
    values: Mapping[str, Any], label: str = "synthetic.yaml"
) -> SyntheticConfig:
    _check_keys(
        values,
        label,
        {"schema", "simulated", "camera", "intrinsics", "homography", "detection"},
    )
    simulated = _as_bool(values.get("simulated", False), f"{label}.simulated")
    if not simulated:
        raise ConfigError(f"{label}.simulated 必须显式为 true")
    schema = _as_str(
        values.get("schema", "miniradar.synthetic.v1"), f"{label}.schema"
    )

    camera_values = _mapping(values.get("camera"), f"{label}.camera")
    _check_keys(
        camera_values,
        f"{label}.camera",
        {"width", "height", "fps", "seed"},
    )
    camera = SyntheticCameraConfig(
        width=_as_int(
            camera_values.get("width", 1280), f"{label}.camera.width", minimum=1
        ),
        height=_as_int(
            camera_values.get("height", 720), f"{label}.camera.height", minimum=1
        ),
        fps=_as_float(
            camera_values.get("fps", 30.0),
            f"{label}.camera.fps",
            minimum=0.0,
            minimum_inclusive=False,
        ),
        seed=_as_int(
            camera_values.get("seed", 2027), f"{label}.camera.seed", minimum=0
        ),
    )
    intrinsics = _parse_intrinsics(
        _mapping(values.get("intrinsics"), f"{label}.intrinsics"),
        f"{label}.intrinsics",
    )
    homography = _parse_homography(
        _mapping(values.get("homography"), f"{label}.homography"),
        f"{label}.homography",
    )
    if not intrinsics.simulated or not homography.simulated:
        raise ConfigError(f"{label} 的内参与单应性都必须标记 simulated=true")
    validate_geometry_consistency(
        intrinsics, homography, expected_image_size=(camera.width, camera.height)
    )

    detection_values = _mapping(
        values.get("detection"), f"{label}.detection"
    )
    _check_keys(
        detection_values,
        f"{label}.detection",
        {"simulated", "mode", "confidence_threshold", "targets"},
    )
    detection_simulated = _as_bool(
        detection_values.get("simulated", False),
        f"{label}.detection.simulated",
    )
    if not detection_simulated:
        raise ConfigError(f"{label}.detection.simulated 必须为 true")
    mode = _as_str(
        detection_values.get("mode", "analytic_ground_truth"),
        f"{label}.detection.mode",
    )
    if mode != "analytic_ground_truth":
        raise ConfigError(
            f"{label}.detection.mode 必须是 analytic_ground_truth，"
            "避免模拟配置被误当作真实神经网络结果"
        )
    raw_targets = detection_values.get("targets")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ConfigError(f"{label}.detection.targets 必须是非空列表")
    targets = tuple(
        _parse_synthetic_target(item, index)
        for index, item in enumerate(raw_targets)
    )
    if len({item.ground_truth_id for item in targets}) != len(targets):
        raise ConfigError(f"{label}.detection.targets 的 ground_truth_id 必须唯一")
    return SyntheticConfig(
        simulated=simulated,
        schema=schema,
        camera=camera,
        intrinsics=intrinsics,
        homography=homography,
        detection=SyntheticDetectionConfig(
            simulated=detection_simulated,
            mode=mode,
            confidence_threshold=_as_float(
                detection_values.get("confidence_threshold", 0.99),
                f"{label}.detection.confidence_threshold",
                minimum=0.0,
                maximum=1.0,
            ),
            targets=targets,
        ),
    )


def load_synthetic_config(
    path: str | Path = "config/synthetic.yaml",
    *,
    root: str | Path = PROJECT_ROOT,
) -> SyntheticConfig:
    return _parse_synthetic(load_yaml(path, root=root), str(path))


def _json_compatible(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def compute_geometry_id(profile: Mapping[str, Any]) -> str:
    """对规范化 JSON 档案求 SHA-256，生成可复现的 ``geometry_id``。"""

    try:
        canonical = json.dumps(
            _json_compatible(profile),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ConfigError(f"geometry profile 无法规范化：{error}") from error
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_intrinsics_geometry_id(intrinsics: IntrinsicsConfig) -> str:
    """按标定工具的档案字段计算内参几何 ID。"""

    if not intrinsics.valid:
        raise ConfigError("只有 valid=true 的内参才能计算 geometry_id")
    assert intrinsics.image_size is not None
    assert intrinsics.K is not None
    assert intrinsics.D is not None
    assert intrinsics.K_new is not None

    capture_metadata = intrinsics.metadata.get("capture_metadata")
    if isinstance(capture_metadata, Mapping):
        profile: dict[str, Any] = {
            "camera_mode": capture_metadata.get("camera_mode"),
            "device": capture_metadata.get("device"),
            "resolution": capture_metadata.get("resolution"),
            "image_size": list(intrinsics.image_size),
            "K": intrinsics.K.tolist(),
            "D": intrinsics.D.reshape(-1).tolist(),
            "K_new": intrinsics.K_new.tolist(),
            "lens": capture_metadata.get("lens"),
            "focus": capture_metadata.get("focus"),
        }
    else:
        profile = {
            "camera_mode": "synthetic" if intrinsics.simulated else None,
            "image_size": list(intrinsics.image_size),
            "K": intrinsics.K.tolist(),
            "D": intrinsics.D.reshape(-1).tolist(),
            "K_new": intrinsics.K_new.tolist(),
            "distortion_model": intrinsics.distortion_model,
        }
    return compute_geometry_id(profile)


def validate_geometry_consistency(
    intrinsics: IntrinsicsConfig,
    homography: HomographyConfig,
    *,
    expected_image_size: tuple[int, int] | None = None,
    require_calibrated: bool = False,
) -> None:
    """检查内参与单应性是否属于同一相机几何。

    仅在单应性有效时拒绝未标定内参或不同 ``geometry_id``；同时检查两处声明的
    图像尺寸及运行帧尺寸，防止隐式缩放或 ROI 变化后误用旧标定。
    """

    if require_calibrated and (not intrinsics.valid or not homography.valid):
        raise ConfigError("当前流程要求有效内参与单应性标定")
    if homography.valid and not intrinsics.valid:
        raise ConfigError("homography valid=true，但 camera_intrinsics valid=false")
    if (
        intrinsics.geometry_id is not None
        and homography.geometry_id is not None
        and intrinsics.geometry_id != homography.geometry_id
    ):
        raise ConfigError(
            "内参与单应性的 geometry_id 不一致："
            f"{intrinsics.geometry_id} != {homography.geometry_id}"
        )
    if (
        intrinsics.image_size is not None
        and homography.image_size is not None
        and intrinsics.image_size != homography.image_size
    ):
        raise ConfigError(
            "内参与单应性的 image_size 不一致："
            f"{intrinsics.image_size} != {homography.image_size}"
        )
    if homography.valid:
        if not intrinsics.geometry_id or not homography.geometry_id:
            raise ConfigError("有效定位配置必须同时包含非空 geometry_id")
        if intrinsics.image_size is None or homography.image_size is None:
            raise ConfigError("有效定位配置必须同时包含 image_size")
    if expected_image_size is not None:
        if expected_image_size[0] <= 0 or expected_image_size[1] <= 0:
            raise ConfigError("expected_image_size 必须为正整数二元组")
        if (
            intrinsics.valid
            and intrinsics.image_size is not None
            and intrinsics.image_size != expected_image_size
        ):
            raise ConfigError(
                "当前图像尺寸与有效内参不一致："
                f"{expected_image_size} != {intrinsics.image_size}"
            )
        if (
            homography.valid
            and homography.image_size is not None
            and homography.image_size != expected_image_size
        ):
            raise ConfigError(
                "当前图像尺寸与有效单应性不一致："
                f"{expected_image_size} != {homography.image_size}"
            )


check_geometry_consistency = validate_geometry_consistency
