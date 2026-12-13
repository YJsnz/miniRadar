"""第一层车辆检测模型适配器。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sys
import types
from typing import Any, Iterable, Sequence
import warnings

import cv2
import numpy as np

from .roi import Box, ImageSize, letterbox, parse_image_size, validate_image


class VehicleDetectorError(RuntimeError):
    """车辆模型加载或第一层推理失败。"""


@dataclass
class RawDetection:
    """单层网络的原始检测结果，适合内部交换和测试。"""

    bbox_xyxy: Box
    confidence: float
    class_id: int
    class_name: str


@dataclass
class VehicleDetection:
    """车辆检测结果；装甲板候选由双层检测器填充。"""

    bbox_xyxy: Box
    confidence: float
    class_id: int = 0
    class_name: str = "car"
    armor_candidates: list[Any] = field(default_factory=list)
    simulated: bool = False

    @property
    def center_xy(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return (x1 + x2) * 0.5, (y1 + y2) * 0.5

    @property
    def ground_point_uv(self) -> tuple[float, float]:
        """车辆待定位的地面参考点：框底边中心。"""
        x1, _, x2, y2 = self.bbox_xyxy
        return (x1 + x2) * 0.5, y2


def resolve_device(requested: str | Any | None = None) -> tuple[Any, str]:
    """解析 PyTorch 设备，返回 ``(torch.device, 规范化名称)``。"""
    try:
        import torch
    except ImportError as error:
        raise VehicleDetectorError(
            "真实模型推理需要 PyTorch；无 GPU 时可安装 CPU 版本，"
            "或使用 SyntheticDetector 验证后续链路"
        ) from error

    name = str(requested or "auto").strip().lower()
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda:0"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise VehicleDetectorError(f"请求的设备 {name} 不可用，CUDA 当前未启用")
    device = torch.device(name)
    return device, str(device)


def _install_yolov5_compatibility() -> None:
    """为旧 YOLOv5 整模型权重注册 Ultralytics 类兼容映射。

    本项目权重由旧 YOLOv5 保存，pickle 中记录的是 ``models.common`` 和
    ``models.yolo``。当前 Ultralytics 已迁移这些类，但仍提供可复用的网络
    层实现。这里只接管推理前向，不修改原权重或 Ultralytics 安装。
    """
    marker = "_miniradar_yolov5_compat"
    existing_yolo = sys.modules.get("models.yolo")
    if existing_yolo is not None and getattr(existing_yolo, marker, False):
        return
    if existing_yolo is not None:
        required = ("Model", "Detect")
        if all(hasattr(existing_yolo, name) for name in required):
            return

    try:
        import torch
        import ultralytics.nn.modules as modules
        from ultralytics.nn.tasks import DetectionModel
    except ImportError as error:
        raise VehicleDetectorError(
            "加载 YOLOv5 .pt 权重需要 ultralytics 和 PyTorch"
        ) from error

    class YOLOv5Detect(torch.nn.Module):
        """只实现旧 YOLOv5 推理头的前向解码。"""

        def _make_grid(
            self,
            nx: int,
            ny: int,
            index: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            anchors = self.anchor_grid[index][0, :, 0, 0, :]
            dtype = anchors.dtype
            device = anchors.device
            yv, xv = torch.meshgrid(
                torch.arange(ny, device=device, dtype=dtype),
                torch.arange(nx, device=device, dtype=dtype),
                indexing="ij",
            )
            grid = torch.stack((xv, yv), 2)
            grid = grid.view(1, 1, ny, nx, 2).expand(1, self.na, ny, nx, 2).clone()
            anchor_grid = anchors.view(1, self.na, 1, 1, 2) * torch.ones(
                (1, self.na, ny, nx, 1),
                device=device,
                dtype=dtype,
            )
            return grid, anchor_grid.clone()

        def forward(self, features: Any) -> Any:
            if not isinstance(features, (list, tuple)):
                return self.m(features)
            outputs = []
            for index in range(self.nl):
                prediction = self.m[index](features[index])
                batch_size, _, ny, nx = prediction.shape
                if tuple(self.grid[index].shape[2:4]) != (ny, nx):
                    self.grid[index], self.anchor_grid[index] = self._make_grid(
                        nx, ny, index
                    )
                decoded = prediction.view(
                    batch_size, self.na, self.no, ny, nx
                ).sigmoid()
                grid = self.grid[index].permute(0, 1, 4, 2, 3)
                anchors = self.anchor_grid[index].permute(0, 1, 4, 2, 3)
                stride = prediction.new_tensor(float(self.stride[index]))
                decoded[:, :, 0:2] = (
                    decoded[:, :, 0:2] * 2.0 - 0.5 + grid
                ) * stride
                decoded[:, :, 2:4] = (decoded[:, :, 2:4] * 2.0) ** 2 * anchors
                outputs.append(
                    decoded.permute(0, 1, 3, 4, 2).reshape(
                        batch_size, -1, self.no
                    )
                )
            return torch.cat(outputs, 1)

    common = types.ModuleType("models.common")
    yolo = types.ModuleType("models.yolo")
    for name in ("Conv", "C3", "Bottleneck", "SPPF", "Concat"):
        if not hasattr(modules, name):
            raise VehicleDetectorError(
                f"当前 Ultralytics 缺少旧 YOLOv5 兼容层 models.common.{name}"
            )
        setattr(common, name, getattr(modules, name))
    yolo.Model = DetectionModel
    yolo.Detect = YOLOv5Detect
    setattr(yolo, marker, True)
    models = types.ModuleType("models")
    models.__path__ = []
    models.common = common
    models.yolo = yolo
    sys.modules["models"] = models
    sys.modules["models.common"] = common
    sys.modules["models.yolo"] = yolo


def _torch_load_checkpoint(path: Path) -> Any:
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except ModuleNotFoundError:
        # 首次加载旧权重时通常缺少 models.*；兼容模块由调用方预先注册。
        raise


def box_iou(first: Sequence[float], second: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    intersection_width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    intersection_height = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = intersection_width * intersection_height
    union = (
        max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        + max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        - intersection
    )
    return intersection / union if union > 0 else 0.0


def non_max_suppression(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float = 0.45,
    max_detections: int = 100,
) -> np.ndarray:
    """执行逐类别贪心 NMS，返回保留项索引。"""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    class_ids = np.asarray(class_ids, dtype=np.int64).reshape(-1)
    if not (len(boxes) == len(scores) == len(class_ids)):
        raise ValueError("boxes、scores 和 class_ids 长度必须一致")
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold 必须在 [0, 1] 范围内")
    if max_detections <= 0:
        raise ValueError("max_detections 必须大于 0")
    if len(boxes) == 0:
        return np.empty(0, dtype=np.int64)

    kept: list[int] = []
    for class_id in np.unique(class_ids):
        class_indices = np.flatnonzero(class_ids == class_id)
        order = class_indices[np.argsort(scores[class_indices])[::-1]]
        while order.size:
            current = int(order[0])
            kept.append(current)
            if order.size == 1:
                break
            remaining = order[1:]
            overlaps = np.asarray(
                [box_iou(boxes[current], boxes[index]) for index in remaining],
                dtype=np.float32,
            )
            order = remaining[overlaps <= iou_threshold]
    kept = sorted(kept, key=lambda index: float(scores[index]), reverse=True)
    return np.asarray(kept[:max_detections], dtype=np.int64)


class YOLOv5Detector:
    """加载旧 YOLOv5 整模型并输出单层检测。"""

    def __init__(
        self,
        weights: str | Path,
        input_size: Sequence[int],
        class_names: Sequence[str],
        *,
        device: str = "auto",
    ) -> None:
        self.weights = Path(weights).expanduser()
        if not self.weights.is_file():
            raise VehicleDetectorError(
                f"模型文件不存在：{self.weights}。请先准备 YOLOv5 .pt 权重"
            )
        self.input_size: ImageSize = parse_image_size(input_size, "input_size")
        self.class_names = [str(name) for name in class_names]
        if not self.class_names:
            raise VehicleDetectorError("class_names 不能为空")
        self.device, self.device_name = resolve_device(device)

        _install_yolov5_compatibility()
        try:
            checkpoint = _torch_load_checkpoint(self.weights)
        except Exception as error:
            raise VehicleDetectorError(
                f"无法加载 YOLOv5 权重 {self.weights}：{error}"
            ) from error
        model = (
            (checkpoint.get("ema") or checkpoint.get("model"))
            if isinstance(checkpoint, dict)
            else checkpoint
        )
        if model is None or not hasattr(model, "__call__"):
            raise VehicleDetectorError(f"权重中没有可用的 model 对象：{self.weights}")
        try:
            self.model = model.float().to(self.device).eval()
        except Exception as error:
            raise VehicleDetectorError(f"模型移动到 {self.device_name} 失败：{error}") from error

        model_names = getattr(self.model, "names", None)
        if model_names is not None:
            names = (
                [model_names[index] for index in sorted(model_names)]
                if isinstance(model_names, dict)
                else list(model_names)
            )
            if len(names) != len(self.class_names):
                warnings.warn(
                    f"模型类别数 {len(names)} 与配置类别数 {len(self.class_names)} "
                    "不一致，将按配置类别解释输出",
                    RuntimeWarning,
                    stacklevel=2,
                )
            elif names != self.class_names:
                warnings.warn(
                    "模型类别名与配置类别名不一致；将按配置顺序解释输出",
                    RuntimeWarning,
                    stacklevel=2,
                )

    def _preprocess(self, image: np.ndarray) -> tuple[np.ndarray, Any]:
        import torch

        validate_image(image)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        elif image.shape[2] != 3:
            raise VehicleDetectorError(f"不支持输入通道数：{image.shape[2]}")
        resized, transform = letterbox(image, self.input_size)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(
            rgb.transpose(2, 0, 1)[None],
            dtype=np.float32,
        )
        tensor /= 255.0
        return transform, torch.from_numpy(tensor).to(self.device)

    @staticmethod
    def _prediction_array(result: Any) -> np.ndarray:
        import torch

        value = result[0] if isinstance(result, (list, tuple)) else result
        if isinstance(value, torch.Tensor):
            value = value.detach().float().cpu().numpy()
        array = np.asarray(value, dtype=np.float32)
        if array.ndim == 3:
            array = array[0]
        if array.ndim != 2 or array.shape[1] < 6:
            raise VehicleDetectorError(f"不支持的 YOLO 输出形状：{array.shape}")
        return array

    def predict(
        self,
        image: np.ndarray,
        *,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        target_class_ids: Iterable[int] | None = None,
        max_detections: int = 100,
    ) -> list[RawDetection]:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold 必须在 [0, 1] 范围内")
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold 必须在 [0, 1] 范围内")
        if max_detections <= 0:
            raise ValueError("max_detections 必须大于 0")
        transform, tensor = self._preprocess(image)
        try:
            import torch

            with torch.inference_mode():
                raw_result = self.model(tensor)
        except Exception as error:
            raise VehicleDetectorError(f"YOLOv5 推理失败：{error}") from error
        prediction = self._prediction_array(raw_result)

        objectness = prediction[:, 4]
        class_scores = prediction[:, 5:]
        if class_scores.shape[1] != len(self.class_names):
            raise VehicleDetectorError(
                f"模型输出 {class_scores.shape[1]} 类，但配置提供 "
                f"{len(self.class_names)} 类"
            )
        class_ids = np.argmax(class_scores, axis=1)
        confidences = objectness * class_scores[np.arange(len(prediction)), class_ids]
        allowed = (
            np.asarray(sorted(set(int(value) for value in target_class_ids)), dtype=np.int64)
            if target_class_ids is not None
            else np.arange(len(self.class_names), dtype=np.int64)
        )
        valid_class = np.isin(class_ids, allowed)
        valid_score = confidences >= confidence_threshold
        valid_box = (
            np.isfinite(prediction[:, :4]).all(axis=1)
            & (prediction[:, 2] > 1.0)
            & (prediction[:, 3] > 1.0)
        )
        indices = np.flatnonzero(valid_class & valid_score & valid_box)
        if indices.size == 0:
            return []

        centers = prediction[indices, :4]
        boxes = np.empty((len(indices), 4), dtype=np.float32)
        boxes[:, 0] = centers[:, 0] - centers[:, 2] * 0.5
        boxes[:, 1] = centers[:, 1] - centers[:, 3] * 0.5
        boxes[:, 2] = centers[:, 0] + centers[:, 2] * 0.5
        boxes[:, 3] = centers[:, 1] + centers[:, 3] * 0.5
        selected = non_max_suppression(
            boxes,
            confidences[indices],
            class_ids[indices],
            iou_threshold=iou_threshold,
            max_detections=max_detections,
        )
        source_boxes = transform.to_source_boxes(boxes[selected])
        detections: list[RawDetection] = []
        for box, index in zip(source_boxes, indices[selected]):
            if box[2] - box[0] < 1.0 or box[3] - box[1] < 1.0:
                continue
            class_id = int(class_ids[index])
            detections.append(
                RawDetection(
                    bbox_xyxy=tuple(float(value) for value in box),
                    confidence=float(confidences[index]),
                    class_id=class_id,
                    class_name=self.class_names[class_id],
                )
            )
        return detections


class VehicleDetector:
    """第一层车辆检测器，只保留配置指定的车辆类别。"""

    def __init__(
        self,
        weights: str | Path,
        input_size: Sequence[int],
        class_names: Sequence[str],
        *,
        target_classes: Sequence[str] = ("car",),
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_detections: int = 100,
        device: str = "auto",
    ) -> None:
        self.class_names = [str(name) for name in class_names]
        if not self.class_names:
            raise VehicleDetectorError("车辆 class_names 不能为空")
        name_to_id = {name: index for index, name in enumerate(self.class_names)}
        if len(name_to_id) != len(self.class_names):
            raise VehicleDetectorError("车辆 class_names 不能包含重复名称")
        if not target_classes:
            raise VehicleDetectorError("车辆 target_classes 不能为空")
        missing = [name for name in target_classes if name not in name_to_id]
        if missing:
            raise VehicleDetectorError(
                "车辆 target_classes 不在 class_names 中：" + ", ".join(missing)
            )
        self.target_classes = [str(name) for name in target_classes]
        self.target_class_ids = tuple(name_to_id[name] for name in self.target_classes)
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.max_detections = int(max_detections)
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise VehicleDetectorError("车辆 confidence_threshold 必须在 [0, 1] 范围内")
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise VehicleDetectorError("车辆 iou_threshold 必须在 [0, 1] 范围内")
        if self.max_detections <= 0:
            raise VehicleDetectorError("车辆 max_detections 必须大于 0")
        self.predictor = YOLOv5Detector(
            weights,
            input_size,
            self.class_names,
            device=device,
        )

    @property
    def device_name(self) -> str:
        return self.predictor.device_name

    def detect(self, image: np.ndarray) -> list[VehicleDetection]:
        raw = self.predictor.predict(
            image,
            confidence_threshold=self.confidence_threshold,
            iou_threshold=self.iou_threshold,
            target_class_ids=self.target_class_ids,
            max_detections=self.max_detections,
        )
        return [
            VehicleDetection(
                bbox_xyxy=item.bbox_xyxy,
                confidence=item.confidence,
                class_id=item.class_id,
                class_name=item.class_name,
            )
            for item in raw
        ]


__all__ = [
    "RawDetection",
    "VehicleDetection",
    "VehicleDetector",
    "VehicleDetectorError",
    "YOLOv5Detector",
    "box_iou",
    "non_max_suppression",
    "resolve_device",
]
