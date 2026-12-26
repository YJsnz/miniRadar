"""车辆与双层车辆/装甲板检测调度器。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .armor import ArmorDetection, ArmorDetector
from .roi import ImageSize, make_vehicle_roi, parse_image_size, validate_image
from .vehicle import VehicleDetection, VehicleDetector


class DetectorError(RuntimeError):
    """检测配置、模型或双层调度失败。"""


@dataclass
class DetectionResult:
    """一帧检测的完整结果。"""

    frame_size: tuple[int, int]
    vehicles: list[VehicleDetection] = field(default_factory=list)
    inference_ms: float = 0.0
    simulated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def armor_count(self) -> int:
        return sum(len(vehicle.armor_candidates) for vehicle in self.vehicles)

    def __repr__(self) -> str:
        prefix = "simulated " if self.simulated else ""
        return (
            f"DetectionResult({prefix}vehicles={len(self.vehicles)}, "
            f"armors={self.armor_count}, inference_ms={self.inference_ms:.2f})"
        )


def _as_mapping(config: Mapping[str, Any] | str | Path) -> tuple[dict[str, Any], Path | None]:
    if isinstance(config, Mapping):
        return dict(config), None
    path = Path(config).expanduser().resolve()
    if not path.is_file():
        raise DetectorError(f"检测配置不存在：{path}")
    try:
        import yaml
    except ImportError as error:
        raise DetectorError(
            "读取 detector.yaml 需要 PyYAML；也可以直接向 Detector.from_config "
            "传入配置字典"
        ) from error
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise DetectorError(f"无法解析检测配置：{path}：{error}") from error
    if not isinstance(loaded, dict):
        raise DetectorError("detector.yaml 顶层必须是映射")
    return loaded, path


def _section(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = config.get(name)
    if not isinstance(value, Mapping):
        raise DetectorError(f"检测配置缺少 {name} 映射")
    return dict(value)


def _resolve_path(value: Any, config_path: Path | None, name: str) -> Path:
    if value is None or str(value).strip() == "":
        raise DetectorError(f"检测配置缺少 {name}")
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path
    candidates = [Path.cwd() / path]
    if config_path is not None:
        project_root = (
            config_path.parent.parent
            if config_path.parent.name.lower() == "config"
            else config_path.parent
        )
        candidates.insert(0, project_root / path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return candidates[0].resolve()


def _class_names(value: Any, name: str) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise DetectorError(f"{name} 必须是类别名列表")
    names = [str(item) for item in value]
    if not names:
        raise DetectorError(f"{name} 不能为空")
    if len(set(names)) != len(names):
        raise DetectorError(f"{name} 不能包含重复名称")
    return names


def _create_vehicle_detector(
    values: Mapping[str, Any],
    config_path: Path | None,
    selected_device: str,
    vehicle_model: str | Path | None = None,
) -> VehicleDetector:
    vehicle = _section(values, "vehicle")
    model_format = str(vehicle.get("format", "yolov5_pt")).lower()
    if model_format != "yolov5_pt":
        raise DetectorError(
            f"vehicle.format={model_format!r} 不受支持；"
            "当前适配器要求 yolov5_pt"
        )
    weights = (
        Path(vehicle_model).expanduser()
        if vehicle_model is not None
        else _resolve_path(vehicle.get("weights"), config_path, "vehicle.weights")
    )
    names = _class_names(vehicle.get("class_names"), "vehicle.class_names")
    target_classes = vehicle.get("target_classes", ["car"])
    if not isinstance(target_classes, Sequence) or isinstance(
        target_classes, (str, bytes)
    ):
        raise DetectorError("vehicle.target_classes 必须是列表")
    return VehicleDetector(
        weights,
        vehicle.get("input_size", [640, 640]),
        names,
        target_classes=target_classes,
        confidence_threshold=float(vehicle.get("confidence_threshold", 0.25)),
        iou_threshold=float(vehicle.get("iou_threshold", 0.45)),
        max_detections=int(vehicle.get("max_detections", 100)),
        device=selected_device,
    )


class VehicleOnlyDetector:
    """单层车辆检测器：只加载 ``vehicle`` 模型，不加载装甲板模型。"""

    detector_mode = "vehicle_only"

    def __init__(
        self,
        vehicle_detector: VehicleDetector,
        *,
        max_vehicles: int = 20,
    ) -> None:
        if max_vehicles <= 0:
            raise ValueError("max_vehicles 必须大于 0")
        self.vehicle_detector = vehicle_detector
        self.max_vehicles = int(max_vehicles)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | str | Path,
        *,
        device: str | None = None,
        vehicle_model: str | Path | None = None,
    ) -> "VehicleOnlyDetector":
        values, config_path = _as_mapping(config)
        selected_device = str(device or values.get("device") or "auto")
        try:
            vehicle_component = _create_vehicle_detector(
                values,
                config_path,
                selected_device,
                vehicle_model,
            )
        except (OSError, TypeError, ValueError, RuntimeError) as error:
            raise DetectorError(f"初始化车辆检测器失败：{error}") from error
        return cls(
            vehicle_component,
            max_vehicles=int(values.get("max_vehicles", 20)),
        )

    @property
    def device_name(self) -> str:
        return self.vehicle_detector.device_name

    def detect(self, image: np.ndarray) -> DetectionResult:
        validate_image(image)
        started = time.perf_counter()
        vehicles = self.vehicle_detector.detect(image)[: self.max_vehicles]
        inference_ms = (time.perf_counter() - started) * 1000.0
        height, width = image.shape[:2]
        return DetectionResult(
            frame_size=(width, height),
            vehicles=vehicles,
            inference_ms=inference_ms,
            simulated=False,
            metadata={
                "mode": self.detector_mode,
                "vehicle_device": self.vehicle_detector.device_name,
            },
        )

    @staticmethod
    def draw(image: np.ndarray, result: DetectionResult) -> np.ndarray:
        return draw_detections(image, result)


class Detector:
    """先检测车辆，再逐车裁剪 ROI 并执行装甲板检测。"""

    detector_mode = "dual_stage"

    def __init__(
        self,
        vehicle_detector: VehicleDetector,
        armor_detector: ArmorDetector,
        *,
        roi_canvas_size: ImageSize = (640, 640),
        max_vehicles: int = 20,
    ) -> None:
        if max_vehicles <= 0:
            raise ValueError("max_vehicles 必须大于 0")
        self.vehicle_detector = vehicle_detector
        self.armor_detector = armor_detector
        self.roi_canvas_size = (
            int(roi_canvas_size[0]),
            int(roi_canvas_size[1]),
        )
        if self.roi_canvas_size[0] <= 0 or self.roi_canvas_size[1] <= 0:
            raise ValueError("roi_canvas_size 必须大于 0")
        self.max_vehicles = int(max_vehicles)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | str | Path,
        *,
        device: str | None = None,
        vehicle_model: str | Path | None = None,
        armor_model: str | Path | None = None,
    ) -> Detector:
        values, config_path = _as_mapping(config)
        armor = _section(values, "armor")
        selected_device = str(device or values.get("device") or "auto")
        armor_format = str(armor.get("format", "yolov5_pt")).lower()
        if armor_format != "yolov5_pt":
            raise DetectorError(
                f"armor.format={armor_format!r} 不受支持；"
                "当前适配器要求 yolov5_pt"
            )
        armor_weights = (
            Path(armor_model).expanduser()
            if armor_model is not None
            else _resolve_path(armor.get("weights"), config_path, "armor.weights")
        )
        armor_names = _class_names(armor.get("class_names"), "armor.class_names")
        roi_canvas = parse_image_size(
            armor.get("roi_canvas_size", [640, 640]),
            "armor.roi_canvas_size",
        )
        try:
            vehicle_component = _create_vehicle_detector(
                values,
                config_path,
                selected_device,
                vehicle_model,
            )
            armor_component = ArmorDetector(
                armor_weights,
                armor.get("input_size", [1280, 1280]),
                armor_names,
                confidence_threshold=float(
                    armor.get("confidence_threshold", 0.4)
                ),
                iou_threshold=float(armor.get("iou_threshold", 0.45)),
                max_detections=int(armor.get("max_detections", 20)),
                device=selected_device,
            )
        except (OSError, TypeError, ValueError, RuntimeError) as error:
            raise DetectorError(f"初始化双层检测器失败：{error}") from error
        return cls(
            vehicle_component,
            armor_component,
            roi_canvas_size=roi_canvas,
            max_vehicles=int(values.get("max_vehicles", 20)),
        )

    @classmethod
    def from_files(
        cls,
        vehicle_model: str | Path,
        armor_model: str | Path,
        config: str | Path,
        device: str = "auto",
    ) -> Detector:
        """供 ``tool/detector_test`` 使用的便捷工厂。"""
        return cls.from_config(
            config,
            device=device,
            vehicle_model=vehicle_model,
            armor_model=armor_model,
        )

    def detect(self, image: np.ndarray) -> DetectionResult:
        validate_image(image)
        started = time.perf_counter()
        vehicles = self.vehicle_detector.detect(image)[: self.max_vehicles]
        height, width = image.shape[:2]
        for vehicle in vehicles:
            try:
                roi = make_vehicle_roi(
                    image,
                    vehicle.bbox_xyxy,
                    self.roi_canvas_size,
                )
                local_armors = self.armor_detector.detect(roi.image)
            except ValueError:
                # 贴边或面积过小的车辆框会裁剪为空，不应中断整帧检测。
                vehicle.armor_candidates = []
                continue
            restored: list[ArmorDetection] = []
            for armor in local_armors:
                try:
                    full_box = roi.restore_box(armor.bbox_xyxy)
                except ValueError:
                    continue
                restored.append(
                    ArmorDetection(
                        bbox_xyxy=full_box,
                        confidence=armor.confidence,
                        robot_id=armor.robot_id,
                        class_id=armor.class_id,
                        class_name=armor.class_name,
                    )
                )
            vehicle.armor_candidates = restored
        inference_ms = (time.perf_counter() - started) * 1000.0
        return DetectionResult(
            frame_size=(width, height),
            vehicles=vehicles,
            inference_ms=inference_ms,
            simulated=False,
            metadata={
                "vehicle_device": self.vehicle_detector.device_name,
                "armor_device": self.armor_detector.device_name,
                "roi_canvas_size": list(self.roi_canvas_size),
            },
        )

    @staticmethod
    def draw(image: np.ndarray, result: DetectionResult) -> np.ndarray:
        return draw_detections(image, result)


def draw_detections(frame: np.ndarray, result: DetectionResult) -> np.ndarray:
    """在原图上绘制车辆、装甲板、身份和置信度。"""
    validate_image(frame, "frame")
    if frame.ndim == 2:
        output = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    else:
        output = frame.copy()
    if output.shape[2] == 4:
        output = cv2.cvtColor(output, cv2.COLOR_BGRA2BGR)
    min_side = min(output.shape[:2])
    thickness = max(1, min(3, min_side // 320))
    font_scale = max(0.45, min(0.8, min_side / 900.0))

    for vehicle_index, vehicle in enumerate(result.vehicles):
        x1, y1, x2, y2 = (int(round(value)) for value in vehicle.bbox_xyxy)
        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (50, 210, 245),
            thickness,
            cv2.LINE_AA,
        )
        label = f"V{vehicle_index} {vehicle.class_name} {vehicle.confidence:.2f}"
        cv2.putText(
            output,
            label,
            (x1, max(16, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (50, 210, 245),
            thickness,
            cv2.LINE_AA,
        )
        for armor in vehicle.armor_candidates:
            ax1, ay1, ax2, ay2 = (int(round(value)) for value in armor.bbox_xyxy)
            cv2.rectangle(
                output,
                (ax1, ay1),
                (ax2, ay2),
                (70, 110, 235),
                max(1, thickness),
                cv2.LINE_AA,
            )
            identity = armor.robot_id or "unknown"
            armor_label = f"{identity} {armor.confidence:.2f}"
            cv2.putText(
                output,
                armor_label,
                (ax1, min(output.shape[0] - 4, ay2 + int(18 * font_scale + 5))),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale * 0.85,
                (70, 110, 235),
                max(1, thickness - 1),
                cv2.LINE_AA,
            )
    if result.simulated:
        cv2.putText(
            output,
            "SIMULATED DETECTIONS",
            (18, max(24, output.shape[0] - 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 200, 255),
            thickness,
            cv2.LINE_AA,
        )
    return output


__all__ = [
    "DetectionResult",
    "Detector",
    "DetectorError",
    "VehicleOnlyDetector",
    "draw_detections",
]
