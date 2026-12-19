"""MiniRadar 配置加载与校验。

所有相对路径按项目根目录解析，配置缺失、字段未知或数值非法时给出可读错误。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ConfigError(ValueError):
    """配置文件缺失、格式错误或字段不兼容。"""


def project_path(value: str | Path, root: str | Path | None = None) -> Path:
    """把相对路径解析到项目根目录；绝对路径保持原样。"""
    base = Path(root).expanduser().resolve() if root is not None else PROJECT_ROOT
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def load_yaml_mapping(
    path: str | Path,
    *,
    root: str | Path | None = None,
    label: str = "配置",
) -> tuple[dict[str, Any], Path]:
    """安全读取 YAML 映射并返回 ``(mapping, resolved_path)``。"""
    resolved = project_path(path, root)
    if not resolved.is_file():
        raise ConfigError(f"{label}文件不存在：{resolved}")
    try:
        import yaml
    except ImportError as error:
        raise ConfigError("读取 YAML 配置需要安装 PyYAML") from error
    try:
        content = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise ConfigError(f"无法解析{label} {resolved}：{error}") from error
    if not isinstance(content, Mapping):
        raise ConfigError(f"{label}顶层必须是映射：{resolved}")
    return dict(content), resolved


def _check_unknown_keys(
    mapping: Mapping[str, Any],
    allowed: set[str],
    *,
    context: str,
    required: Sequence[str] = (),
) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ConfigError(f"{context} 包含未知字段：" + ", ".join(unknown))
    missing = [key for key in required if key not in mapping]
    if missing:
        raise ConfigError(f"{context} 缺少必填字段：" + ", ".join(missing))


def _section(mapping: Mapping[str, Any], name: str, *, context: str) -> dict[str, Any]:
    value = mapping.get(name, {})
    if not isinstance(value, Mapping):
        raise ConfigError(f"{context}.{name} 必须是映射")
    return dict(value)


def _bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{name} 必须是布尔值")
    return value


def _int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name} 必须是整数")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{name} 不能小于 {minimum}")
    return value


def _float(value: Any, name: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    import math

    if isinstance(value, bool):
        raise ConfigError(f"{name} 必须是数值")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ConfigError(f"{name} 必须是数值") from error
    if not math.isfinite(number):
        raise ConfigError(f"{name} 必须是有限数值")
    if positive and number <= 0.0:
        raise ConfigError(f"{name} 必须大于 0")
    if nonnegative and number < 0.0:
        raise ConfigError(f"{name} 不能小于 0")
    return number


def _string(value: Any, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{name} 必须是字符串")
    if not allow_empty and not value.strip():
        raise ConfigError(f"{name} 不能为空")
    return value


@dataclass(frozen=True)
class SystemConfig:
    source: str
    headless: bool
    record: bool
    queue_size: int
    max_frames: int
    realtime: bool
    configs: dict[str, str]
    simulation: dict[str, str]
    video: dict[str, Any]
    output: dict[str, Any]
    runtime: dict[str, Any]
    localization: dict[str, Any]

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "SystemConfig":
        context = "system.yaml"
        allowed = {
            "schema",
            "source",
            "headless",
            "record",
            "queue_size",
            "max_frames",
            "realtime",
            "configs",
            "simulation",
            "video",
            "output",
            "runtime",
            "localization",
        }
        _check_unknown_keys(
            values,
            allowed,
            context=context,
            required=("source", "configs"),
        )
        source = _string(values["source"], "system.source").lower()
        valid_sources = {"synthetic", "video", "webcam", "mindvision", "industrial"}
        if source not in valid_sources:
            raise ConfigError(
                "system.source 必须是以下之一：" + ", ".join(sorted(valid_sources))
            )

        configs_raw = values.get("configs")
        if not isinstance(configs_raw, Mapping):
            raise ConfigError("system.configs 必须是映射")
        configs = {str(k): _string(v, f"system.configs.{k}") for k, v in configs_raw.items()}
        required_configs = {
            "camera",
            "detector",
            "map",
            "camera_intrinsics",
            "homography",
            "tracker",
            "kalman",
        }
        missing_configs = sorted(required_configs - set(configs))
        if missing_configs:
            raise ConfigError("system.configs 缺少：" + ", ".join(missing_configs))
        allowed_config_keys = required_configs | {
            "synthetic_camera_intrinsics",
            "synthetic_homography",
        }
        unknown_configs = sorted(set(configs) - allowed_config_keys)
        if unknown_configs:
            raise ConfigError(
                "system.configs 包含未知字段：" + ", ".join(unknown_configs)
            )

        simulation_raw = values.get("simulation", {})
        if not isinstance(simulation_raw, Mapping):
            raise ConfigError("system.simulation 必须是映射")
        _check_unknown_keys(
            simulation_raw,
            {"camera_intrinsics", "homography"},
            context="system.simulation",
        )
        simulation = {
            str(key): _string(value, f"system.simulation.{key}")
            for key, value in simulation_raw.items()
        }

        video_raw = _section(values, "video", context=context)
        _check_unknown_keys(
            video_raw,
            {"path", "loop", "start_frame"},
            context="system.video",
        )
        video = {
            "path": video_raw.get("path"),
            "loop": _bool(video_raw.get("loop", False), "system.video.loop"),
            "start_frame": _int(
                video_raw.get("start_frame", 0), "system.video.start_frame", minimum=0
            ),
        }

        output_raw = _section(values, "output", context=context)
        _check_unknown_keys(
            output_raw,
            {
                "video_path",
                "trajectory_path",
                "metadata_path",
                "save_annotated_video",
            },
            context="system.output",
        )
        output = {
            "video_path": _string(
                output_raw.get("video_path", "data/results/miniradar.mp4"),
                "system.output.video_path",
            ),
            "trajectory_path": _string(
                output_raw.get("trajectory_path", "data/results/miniradar-trajectory.csv"),
                "system.output.trajectory_path",
            ),
            "metadata_path": _string(
                output_raw.get("metadata_path", "data/results/miniradar-metadata.json"),
                "system.output.metadata_path",
            ),
            "save_annotated_video": _bool(
                output_raw.get("save_annotated_video", True),
                "system.output.save_annotated_video",
            ),
        }

        runtime_raw = _section(values, "runtime", context=context)
        _check_unknown_keys(
            runtime_raw,
            {"latest_frame_only", "drop_stale_frames", "log_level"},
            context="system.runtime",
        )
        log_level = _string(
            runtime_raw.get("log_level", "INFO"), "system.runtime.log_level"
        ).upper()
        if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ConfigError("system.runtime.log_level 不是合法日志级别")
        runtime = {
            "latest_frame_only": _bool(
                runtime_raw.get("latest_frame_only", True),
                "system.runtime.latest_frame_only",
            ),
            "drop_stale_frames": _bool(
                runtime_raw.get("drop_stale_frames", True),
                "system.runtime.drop_stale_frames",
            ),
            "log_level": log_level,
        }

        localization_raw = _section(values, "localization", context=context)
        _check_unknown_keys(
            localization_raw,
            {"ground_point_offset_px"},
            context="system.localization",
        )
        offset = localization_raw.get("ground_point_offset_px", [0.0, 0.0])
        if not isinstance(offset, Sequence) or isinstance(offset, (str, bytes)) or len(offset) != 2:
            raise ConfigError("system.localization.ground_point_offset_px 必须是两个数值")
        localization = {
            "ground_point_offset_px": [
                _float(offset[0], "system.localization.ground_point_offset_px[0]"),
                _float(offset[1], "system.localization.ground_point_offset_px[1]"),
            ]
        }

        return cls(
            source=source,
            headless=_bool(values.get("headless", False), "system.headless"),
            record=_bool(values.get("record", False), "system.record"),
            queue_size=_int(values.get("queue_size", 2), "system.queue_size", minimum=1),
            max_frames=_int(values.get("max_frames", 0), "system.max_frames", minimum=0),
            realtime=_bool(values.get("realtime", False), "system.realtime"),
            configs=configs,
            simulation=simulation,
            video=video,
            output=output,
            runtime=runtime,
            localization=localization,
        )


@dataclass(frozen=True)
class CameraConfig:
    source: str
    device_index: int
    serial: str | None
    width: int
    height: int
    fps: float
    fourcc: str | int | None
    backend: int | None
    buffer_size: int
    warmup_frames: int
    timeout_ms: int
    synthetic: dict[str, Any]
    video: dict[str, Any]
    webcam: dict[str, Any]
    mindvision: dict[str, Any]

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "CameraConfig":
        context = "camera.yaml"
        allowed = {
            "schema",
            "source",
            "device_index",
            "serial",
            "width",
            "height",
            "fps",
            "fourcc",
            "backend",
            "buffer_size",
            "warmup_frames",
            "timeout_ms",
            "synthetic",
            "video",
            "webcam",
            "mindvision",
        }
        _check_unknown_keys(values, allowed, context=context)
        source = _string(values.get("source", "synthetic"), "camera.source").lower()
        if source not in {"synthetic", "video", "webcam", "mindvision"}:
            raise ConfigError(
                "camera.source 必须是 synthetic、video、webcam 或 mindvision"
            )
        serial = values.get("serial")
        if serial is not None:
            serial = _string(serial, "camera.serial")
        fourcc = values.get("fourcc")
        if fourcc is not None and not isinstance(fourcc, (str, int)):
            raise ConfigError("camera.fourcc 必须是字符串或整数")
        if isinstance(fourcc, bool):
            raise ConfigError("camera.fourcc 不能是布尔值")
        backend = values.get("backend")
        if backend is not None:
            backend = _int(backend, "camera.backend", minimum=0)

        synthetic_raw = _section(values, "synthetic", context=context)
        _check_unknown_keys(
            synthetic_raw,
            {
                "width",
                "height",
                "fps",
                "realtime",
                "start_frame",
                "max_frames",
                "loop",
            },
            context="camera.synthetic",
        )
        synthetic = {
            "width": _int(
                synthetic_raw.get("width", 1280), "camera.synthetic.width", minimum=1
            ),
            "height": _int(
                synthetic_raw.get("height", 720), "camera.synthetic.height", minimum=1
            ),
            "fps": _float(
                synthetic_raw.get("fps", 30.0), "camera.synthetic.fps", positive=True
            ),
            "realtime": _bool(
                synthetic_raw.get("realtime", False), "camera.synthetic.realtime"
            ),
            "start_frame": _int(
                synthetic_raw.get("start_frame", 0),
                "camera.synthetic.start_frame",
                minimum=0,
            ),
            "max_frames": (
                None
                if synthetic_raw.get("max_frames") is None
                else _int(
                    synthetic_raw.get("max_frames"),
                    "camera.synthetic.max_frames",
                    minimum=1,
                )
            ),
            "loop": _bool(synthetic_raw.get("loop", False), "camera.synthetic.loop"),
        }

        video_raw = _section(values, "video", context=context)
        _check_unknown_keys(
            video_raw,
            {"path", "loop", "start_frame", "backend"},
            context="camera.video",
        )
        video = {
            "path": video_raw.get("path"),
            "loop": _bool(video_raw.get("loop", False), "camera.video.loop"),
            "start_frame": _int(
                video_raw.get("start_frame", 0), "camera.video.start_frame", minimum=0
            ),
            "backend": (
                None
                if video_raw.get("backend") is None
                else _int(video_raw.get("backend"), "camera.video.backend", minimum=0)
            ),
        }

        webcam_raw = _section(values, "webcam", context=context)
        _check_unknown_keys(
            webcam_raw,
            {
                "device_index",
                "width",
                "height",
                "fps",
                "fourcc",
                "backend",
                "buffer_size",
                "warmup_frames",
            },
            context="camera.webcam",
        )
        webcam = {
            "device_index": _int(
                webcam_raw.get("device_index", 0),
                "camera.webcam.device_index",
                minimum=0,
            ),
            "width": _int(webcam_raw.get("width", 1280), "camera.webcam.width", minimum=1),
            "height": _int(webcam_raw.get("height", 720), "camera.webcam.height", minimum=1),
            "fps": _float(webcam_raw.get("fps", 30.0), "camera.webcam.fps", positive=True),
            "fourcc": webcam_raw.get("fourcc"),
            "backend": webcam_raw.get("backend"),
            "buffer_size": _int(
                webcam_raw.get("buffer_size", 1),
                "camera.webcam.buffer_size",
                minimum=1,
            ),
            "warmup_frames": _int(
                webcam_raw.get("warmup_frames", 0),
                "camera.webcam.warmup_frames",
                minimum=0,
            ),
        }

        mindvision_raw = _section(values, "mindvision", context=context)
        _check_unknown_keys(
            mindvision_raw,
            {"exposure_us", "device_serial", "timeout_ms", "require_single"},
            context="camera.mindvision",
        )
        exposure = _float(
            mindvision_raw.get("exposure_us", 11000),
            "camera.mindvision.exposure_us",
            positive=True,
        )
        if not 4.0 <= exposure <= 32400.0:
            raise ConfigError("camera.mindvision.exposure_us 应在 4–32400 μs 范围内")
        mindvision = {
            "exposure_us": int(round(exposure)),
            "device_serial": mindvision_raw.get("device_serial"),
            "timeout_ms": _int(
                mindvision_raw.get("timeout_ms", 1000),
                "camera.mindvision.timeout_ms",
                minimum=1,
            ),
            "require_single": _bool(
                mindvision_raw.get("require_single", True),
                "camera.mindvision.require_single",
            ),
        }

        return cls(
            source=source,
            device_index=_int(
                values.get("device_index", 0), "camera.device_index", minimum=0
            ),
            serial=serial,
            width=_int(values.get("width", 1280), "camera.width", minimum=1),
            height=_int(values.get("height", 720), "camera.height", minimum=1),
            fps=_float(values.get("fps", 30.0), "camera.fps", positive=True),
            fourcc=fourcc,
            backend=backend,
            buffer_size=_int(
                values.get("buffer_size", 1), "camera.buffer_size", minimum=1
            ),
            warmup_frames=_int(
                values.get("warmup_frames", 3), "camera.warmup_frames", minimum=0
            ),
            timeout_ms=_int(
                values.get("timeout_ms", 1000), "camera.timeout_ms", minimum=1
            ),
            synthetic=synthetic,
            video=video,
            webcam=webcam,
            mindvision=mindvision,
        )


@dataclass(frozen=True)
class MapConfig:
    image: str
    width_m: float
    height_m: float
    pixels_per_meter: float
    origin: str
    x_axis: str
    y_axis: str
    grid_cells: tuple[int, int]
    schema: str | None = None

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "MapConfig":
        context = "map.yaml"
        allowed = {
            "schema",
            "image",
            "map_image",
            "width_m",
            "height_m",
            "pixels_per_meter",
            "origin",
            "x_axis",
            "y_axis",
            "grid_cells",
            "grid_m",
        }
        _check_unknown_keys(values, allowed, context=context)
        width_m = _float(values.get("width_m", 8.0), "map.width_m", positive=True)
        height_m = _float(values.get("height_m", 8.0), "map.height_m", positive=True)
        ppm = _float(
            values.get("pixels_per_meter", 100),
            "map.pixels_per_meter",
            positive=True,
        )
        origin = _string(values.get("origin", "bottom_left"), "map.origin")
        if origin != "bottom_left":
            raise ConfigError("map.origin 当前仅支持 bottom_left")
        x_axis = _string(values.get("x_axis", "right"), "map.x_axis")
        y_axis = _string(values.get("y_axis", "up"), "map.y_axis")
        if x_axis != "right" or y_axis != "up":
            raise ConfigError("map 坐标轴约定必须为 x_axis=right、y_axis=up")
        grid_cells_raw = values.get("grid_cells", [round(width_m), round(height_m)])
        if (
            not isinstance(grid_cells_raw, Sequence)
            or isinstance(grid_cells_raw, (str, bytes))
            or len(grid_cells_raw) != 2
        ):
            raise ConfigError("map.grid_cells 必须包含两个正整数")
        grid_cells = (
            _int(grid_cells_raw[0], "map.grid_cells[0]", minimum=1),
            _int(grid_cells_raw[1], "map.grid_cells[1]", minimum=1),
        )
        image = values.get("image", values.get("map_image", "assets/maps/field.png"))
        return cls(
            schema=(
                None
                if values.get("schema") is None
                else _string(values.get("schema"), "map.schema")
            ),
            image=_string(image, "map.image"),
            width_m=width_m,
            height_m=height_m,
            pixels_per_meter=ppm,
            origin=origin,
            x_axis=x_axis,
            y_axis=y_axis,
            grid_cells=grid_cells,
        )


@dataclass(frozen=True)
class ConfigBundle:
    """一组已解析并校验配置文件的引用。"""

    root: Path
    system: SystemConfig
    camera: CameraConfig
    map: MapConfig
    detector: dict[str, Any]
    detector_path: Path
    tracker: dict[str, Any]
    kalman: dict[str, Any]
    camera_intrinsics_path: Path
    homography_path: Path
    simulation_camera_intrinsics_path: Path | None
    simulation_homography_path: Path | None
    config_files: tuple[Path, ...]
    config_version: str

    def with_system(self, **changes: Any) -> "ConfigBundle":
        return replace(self, system=replace(self.system, **changes))


def _validate_detector_mapping(
    values: Mapping[str, Any], path: Path
) -> dict[str, Any]:
    context = f"detector.yaml ({path.name})"
    _check_unknown_keys(
        values,
        {"schema", "device", "vehicle", "armor", "max_vehicles"},
        context=context,
        required=("vehicle", "armor"),
    )
    for section_name in ("vehicle", "armor"):
        section = values.get(section_name)
        if not isinstance(section, Mapping):
            raise ConfigError(f"{context}.{section_name} 必须是映射")
        _check_unknown_keys(
            section,
            {
                "weights",
                "format",
                "input_size",
                "class_names",
                "target_classes",
                "confidence_threshold",
                "iou_threshold",
                "max_detections",
                "roi_canvas_size",
            },
            context=f"{context}.{section_name}",
            required=("weights", "format", "input_size", "class_names"),
        )
        model_format = _string(
            section["format"], f"{context}.{section_name}.format"
        ).lower()
        if model_format != "yolov5_pt":
            raise ConfigError(
                f"{context}.{section_name}.format 当前仅支持 yolov5_pt"
            )
        _string(section["weights"], f"{context}.{section_name}.weights")
        names = section["class_names"]
        if not isinstance(names, Sequence) or isinstance(names, (str, bytes)) or not names:
            raise ConfigError(f"{context}.{section_name}.class_names 必须是非空列表")
        if len(set(map(str, names))) != len(names):
            raise ConfigError(f"{context}.{section_name}.class_names 不能重复")
    if "max_vehicles" in values:
        _int(values["max_vehicles"], f"{context}.max_vehicles", minimum=1)
    return dict(values)


def _hash_config_files(paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted({p.resolve() for p in paths}):
        digest.update(str(path.name).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def load_system_config(
    path: str | Path = "config/system.yaml",
    *,
    root: str | Path | None = None,
) -> tuple[SystemConfig, Path, Path]:
    resolved = project_path(path, root)
    values, resolved = load_yaml_mapping(resolved, label="系统配置")
    return SystemConfig.from_mapping(values), resolved, (
        Path(root).expanduser().resolve() if root is not None else PROJECT_ROOT
    )


def load_camera_config(
    path: str | Path, *, root: str | Path | None = None
) -> tuple[CameraConfig, Path]:
    values, resolved = load_yaml_mapping(path, root=root, label="相机配置")
    return CameraConfig.from_mapping(values), resolved


def load_map_config(
    path: str | Path, *, root: str | Path | None = None
) -> tuple[MapConfig, Path]:
    values, resolved = load_yaml_mapping(path, root=root, label="地图配置")
    return MapConfig.from_mapping(values), resolved


def load_detector_config(
    path: str | Path, *, root: str | Path | None = None
) -> tuple[dict[str, Any], Path]:
    values, resolved = load_yaml_mapping(path, root=root, label="检测器配置")
    return _validate_detector_mapping(values, resolved), resolved


def load_config_bundle(
    path: str | Path = "config/system.yaml",
    *,
    root: str | Path | None = None,
) -> ConfigBundle:
    """加载并校验整套配置，返回解析后的引用和版本哈希。"""
    system, system_path, project_root = load_system_config(path, root=root)
    files: list[Path] = [system_path]

    camera_path = project_path(system.configs["camera"], project_root)
    camera, camera_path = load_camera_config(camera_path, root=project_root)
    files.append(camera_path)

    detector_path = project_path(system.configs["detector"], project_root)
    detector, detector_path = load_detector_config(detector_path, root=project_root)
    files.append(detector_path)

    map_path = project_path(system.configs["map"], project_root)
    map_config, map_path = load_map_config(map_path, root=project_root)
    files.append(map_path)

    tracker_path = project_path(system.configs["tracker"], project_root)
    tracker, tracker_path = load_yaml_mapping(
        tracker_path, root=project_root, label="跟踪器配置"
    )
    files.append(tracker_path)

    kalman_path = project_path(system.configs["kalman"], project_root)
    kalman, kalman_path = load_yaml_mapping(
        kalman_path, root=project_root, label="卡尔曼配置"
    )
    files.append(kalman_path)

    intrinsics_path = project_path(
        system.configs["camera_intrinsics"], project_root
    )
    if not intrinsics_path.is_file():
        raise ConfigError(f"相机内参配置不存在：{intrinsics_path}")
    files.append(intrinsics_path)

    homography_path = project_path(system.configs["homography"], project_root)
    if not homography_path.is_file():
        raise ConfigError(f"单应性配置不存在：{homography_path}")
    files.append(homography_path)

    # 延迟导入以避免 core.config 与算法模块的循环依赖。
    from estimation.world_kalman import WorldKalmanConfig
    from tracking.tracker import TrackerConfig

    TrackerConfig.from_mapping(tracker)
    WorldKalmanConfig.from_mapping(kalman)

    sim_intrinsics_path: Path | None = None
    sim_homography_path: Path | None = None
    if "camera_intrinsics" in system.simulation:
        sim_intrinsics_path = project_path(
            system.simulation["camera_intrinsics"], project_root
        )
        if not sim_intrinsics_path.is_file():
            raise ConfigError(f"模拟内参配置不存在：{sim_intrinsics_path}")
        files.append(sim_intrinsics_path)
    if "homography" in system.simulation:
        sim_homography_path = project_path(
            system.simulation["homography"], project_root
        )
        if not sim_homography_path.is_file():
            raise ConfigError(f"模拟单应性配置不存在：{sim_homography_path}")
        files.append(sim_homography_path)

    version = _hash_config_files(files)
    return ConfigBundle(
        root=project_root,
        system=system,
        camera=camera,
        map=map_config,
        detector=detector,
        detector_path=detector_path,
        tracker=tracker,
        kalman=kalman,
        camera_intrinsics_path=intrinsics_path,
        homography_path=homography_path,
        simulation_camera_intrinsics_path=sim_intrinsics_path,
        simulation_homography_path=sim_homography_path,
        config_files=tuple(files),
        config_version=version,
    )


def config_summary(bundle: ConfigBundle) -> dict[str, Any]:
    """返回可写入运行元数据的配置摘要。"""
    return {
        "config_version": bundle.config_version,
        "source": bundle.system.source,
        "config_files": [str(path.relative_to(bundle.root)) for path in bundle.config_files],
        "map": {
            "width_m": bundle.map.width_m,
            "height_m": bundle.map.height_m,
            "pixels_per_meter": bundle.map.pixels_per_meter,
        },
    }


__all__ = [
    "CameraConfig",
    "ConfigBundle",
    "ConfigError",
    "MapConfig",
    "PROJECT_ROOT",
    "SystemConfig",
    "config_summary",
    "load_camera_config",
    "load_config_bundle",
    "load_detector_config",
    "load_map_config",
    "load_system_config",
    "load_yaml_mapping",
    "project_path",
]
