"""自包含的 YOLOv5 `.pt` 推断适配器与旧版 checkpoint 兼容网络。

本项目提供的两个权重由 YOLOv5 训练脚本保存，pickle 中引用了
``models.common`` / ``models.yolo`` 的旧类名。这里只在反序列化期间临时映射到
本文件的兼容类，不依赖外部 YOLOv5 仓库或 ``.venv`` 中的源码。
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
import pickle
import pickletools
import sys
import types
from typing import Any, Iterator, Sequence
import zipfile

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.ops import nms

from .roi import letterbox_transform


def _autopad(kernel: int | tuple[int, int], padding: int | tuple[int, int] | None = None):
    if padding is not None:
        return padding
    if isinstance(kernel, int):
        return kernel // 2
    return [value // 2 for value in kernel]


class Conv(nn.Module):
    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 1,
        s: int = 1,
        p: int | None = None,
        g: int = 1,
        act: bool | nn.Module = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, _autopad(k, p), groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = (
            nn.SiLU()
            if act is True
            else (act if isinstance(act, nn.Module) else nn.Identity())
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x))


class Bottleneck(nn.Module):
    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
    ) -> None:
        super().__init__()
        hidden = int(c2 * e)
        self.cv1 = Conv(c1, hidden, 1, 1)
        self.cv2 = Conv(hidden, c2, 3, 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.cv2(self.cv1(x))
        return x + result if self.add else result


class C3(nn.Module):
    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
    ) -> None:
        super().__init__()
        hidden = int(c2 * e)
        self.cv1 = Conv(c1, hidden, 1, 1)
        self.cv2 = Conv(c1, hidden, 1, 1)
        self.cv3 = Conv(2 * hidden, c2, 1)
        self.m = nn.Sequential(
            *(
                Bottleneck(hidden, hidden, shortcut, g, e=1.0)
                for _ in range(n)
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class SPPF(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 5) -> None:
        super().__init__()
        hidden = c1 // 2
        self.cv1 = Conv(c1, hidden, 1, 1)
        self.cv2 = Conv(hidden * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1))


class Concat(nn.Module):
    def __init__(self, dimension: int = 1) -> None:
        super().__init__()
        self.d = dimension

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat(x, self.d)


class Detect(nn.Module):
    stride = None
    export = False

    def __init__(
        self,
        nc: int = 80,
        anchors: Sequence[Sequence[float]] = (),
        ch: Sequence[int] = (),
        inplace: bool = True,
    ) -> None:
        super().__init__()
        self.nc = nc
        self.no = nc + 5
        self.nl = len(anchors)
        self.na = len(anchors[0]) // 2
        self.grid = [torch.empty(0) for _ in range(self.nl)]
        self.anchor_grid = [torch.empty(0) for _ in range(self.nl)]
        self.register_buffer(
            "anchors",
            torch.tensor(anchors, dtype=torch.float32).view(self.nl, -1, 2),
        )
        self.m = nn.ModuleList(nn.Conv2d(x, self.no * self.na, 1) for x in ch)
        self.inplace = inplace

    def forward(self, x: list[torch.Tensor]):
        outputs: list[torch.Tensor] = []
        for index in range(self.nl):
            feature = self.m[index](x[index])
            batch, _, height, width = feature.shape
            feature = (
                feature.view(batch, self.na, self.no, height, width)
                .permute(0, 1, 3, 4, 2)
                .contiguous()
            )
            if not self.training:
                if self.grid[index].shape[2:4] != feature.shape[2:4]:
                    self.grid[index], self.anchor_grid[index] = self._make_grid(
                        width, height, index
                    )
                prediction = feature.sigmoid()
                if self.inplace:
                    prediction[..., 0:2] = (
                        prediction[..., 0:2] * 2.0 + self.grid[index]
                    ) * self.stride[index]
                    prediction[..., 2:4] = (
                        prediction[..., 2:4] * 2.0
                    ) ** 2 * self.anchor_grid[index]
                else:
                    xy, wh, confidence = prediction.split(
                        (2, 2, self.nc + 1), 4
                    )
                    xy = (xy * 2.0 + self.grid[index]) * self.stride[index]
                    wh = (wh * 2.0) ** 2 * self.anchor_grid[index]
                    prediction = torch.cat((xy, wh, confidence), 4)
                outputs.append(prediction.view(batch, -1, self.no))
        if self.training:
            return x
        decoded = torch.cat(outputs, 1)
        return (decoded,) if self.export else (decoded, x)

    def _make_grid(
        self, nx: int, ny: int, index: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.anchors[index].device
        dtype = self.anchors[index].dtype
        shape = (1, self.na, ny, nx, 2)
        y = torch.arange(ny, device=device, dtype=dtype)
        x = torch.arange(nx, device=device, dtype=dtype)
        yv, xv = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack((xv, yv), 2).expand(shape) - 0.5
        anchor_grid = (
            (self.anchors[index] * self.stride[index])
            .view(1, self.na, 1, 1, 2)
            .expand(shape)
        )
        return grid, anchor_grid


class Model(nn.Module):
    """旧 checkpoint 中保存的 ``models.yolo.Model`` 推断兼容类。"""

    def forward(self, x: torch.Tensor):
        outputs: list[torch.Tensor | None] = []
        for module in self.model:
            if module.f != -1:
                if isinstance(module.f, int):
                    x = outputs[module.f]
                else:
                    x = [
                        x if index == -1 else outputs[index]
                        for index in module.f
                    ]
            x = module(x)
            outputs.append(x if module.i in self.save else None)
        return x

    def _apply(self, fn, recurse: bool = True):
        self = super()._apply(fn, recurse=recurse)
        detect = self.model[-1]
        if isinstance(detect, Detect):
            detect.stride = fn(detect.stride)
            detect.grid = [fn(item) for item in detect.grid]
            detect.anchor_grid = [fn(item) for item in detect.anchor_grid]
        return self


_ALLOWED_CHECKPOINT_GLOBALS = frozenset(
    {
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("_codecs", "encode"),
        ("models.yolo", "Model"),
        ("models.yolo", "Detect"),
        ("models.common", "Conv"),
        ("models.common", "Bottleneck"),
        ("models.common", "C3"),
        ("models.common", "SPPF"),
        ("models.common", "Concat"),
        ("collections", "OrderedDict"),
        ("__builtin__", "set"),
        ("torch.nn.modules.container", "Sequential"),
        ("torch.nn.modules.container", "ModuleList"),
        ("torch.nn.modules.conv", "Conv2d"),
        ("torch.nn.modules.batchnorm", "BatchNorm2d"),
        ("torch.nn.modules.activation", "SiLU"),
        ("torch.nn.modules.pooling", "MaxPool2d"),
        ("torch.nn.modules.upsampling", "Upsample"),
        ("torch._utils", "_rebuild_parameter"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch", "HalfStorage"),
        ("torch", "FloatStorage"),
        ("torch", "DoubleStorage"),
        ("torch", "LongStorage"),
    }
)


def _validate_checkpoint_pickle(path: Path) -> None:
    """在禁用 weights_only 前确认 pickle 不引用未知执行目标。"""

    try:
        with zipfile.ZipFile(path) as archive:
            pickle_names = [
                name for name in archive.namelist() if name.endswith("data.pkl")
            ]
            if len(pickle_names) != 1:
                raise ValueError("checkpoint 必须恰好包含一个 data.pkl")
            data = archive.read(pickle_names[0])
    except (OSError, zipfile.BadZipFile) as error:
        raise ValueError(f"无法读取 PyTorch zip checkpoint：{error}") from error
    try:
        tokens = list(pickletools.genops(data))
    except (ValueError, pickle.UnpicklingError) as error:
        raise ValueError(f"checkpoint 的 pickle 结构无效：{error}") from error
    for opcode, argument, _ in tokens:
        if opcode.name == "STACK_GLOBAL":
            raise ValueError("不支持含 STACK_GLOBAL 的未验证 checkpoint")
        if opcode.name == "GLOBAL":
            module, separator, name = str(argument).partition(" ")
            if not separator or (module, name) not in _ALLOWED_CHECKPOINT_GLOBALS:
                raise ValueError(
                    f"checkpoint 引用未允许的 pickle 全局对象：{argument}"
                )


@contextmanager
def _legacy_models_modules() -> Iterator[None]:
    common = types.ModuleType("models.common")
    for name, value in {
        "Conv": Conv,
        "Bottleneck": Bottleneck,
        "C3": C3,
        "SPPF": SPPF,
        "Concat": Concat,
    }.items():
        setattr(common, name, value)
    yolo = types.ModuleType("models.yolo")
    yolo.Detect = Detect
    yolo.Model = Model
    package = types.ModuleType("models")
    package.__path__ = []  # type: ignore[attr-defined]
    package.common = common  # type: ignore[attr-defined]
    package.yolo = yolo  # type: ignore[attr-defined]
    modules = {
        "models": package,
        "models.common": common,
        "models.yolo": yolo,
    }
    previous = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name, old_module in previous.items():
            if old_module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old_module


def load_yolov5_checkpoint(path: str | Path) -> Model:
    """验证并加载旧式 YOLOv5 ``.pt`` checkpoint 中的完整模型。"""

    weights = Path(path).expanduser().resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"模型文件不存在：{weights}")
    _validate_checkpoint_pickle(weights)
    try:
        with _legacy_models_modules():
            checkpoint = torch.load(
                weights,
                map_location="cpu",
                weights_only=False,
            )
    except Exception as error:
        raise RuntimeError(f"加载 YOLOv5 checkpoint 失败：{weights}：{error}") from error
    if isinstance(checkpoint, Model):
        model = checkpoint
    elif isinstance(checkpoint, dict):
        model = checkpoint.get("ema") or checkpoint.get("model")
    else:
        model = None
    if not isinstance(model, Model):
        raise RuntimeError(
            f"checkpoint 不含受支持的 YOLOv5 Model，实际类型={type(model)!r}"
        )
    if not hasattr(model.model[-1], "nc") or not hasattr(model.model[-1], "stride"):
        raise RuntimeError("checkpoint 缺少 Detect 类别数或 stride 元数据")
    if not hasattr(model, "names"):
        raise RuntimeError("checkpoint 缺少类别名称 names")
    return model


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        device = "auto"
    if isinstance(device, torch.device):
        resolved = device
    else:
        text = str(device).strip().lower()
        if not text or text == "auto":
            resolved = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            try:
                resolved = torch.device(text)
            except RuntimeError as error:
                raise ValueError(f"无效推理设备：{device!r}") from error
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("请求了 CUDA 设备，但当前 PyTorch 不支持可用 CUDA")
    return resolved


def _normalized_model_names(names: Any) -> list[str]:
    if isinstance(names, dict):
        try:
            return [str(names[index]) for index in sorted(names)]
        except (KeyError, TypeError) as error:
            raise RuntimeError("checkpoint 类别映射索引不连续") from error
    if isinstance(names, (list, tuple)):
        return [str(name) for name in names]
    raise RuntimeError(f"不支持的 checkpoint names 类型：{type(names)!r}")


@dataclass(frozen=True, slots=True)
class RawDetection:
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str


class YoloV5Detector:
    """单层 YOLOv5 `.pt` 推理器；双层协调由 :class:`Detector` 完成。"""

    SUPPORTED_FORMAT = "yolov5_pt"

    def __init__(
        self,
        weights: str | Path,
        *,
        input_size: tuple[int, int],
        class_names: Sequence[str],
        target_classes: Sequence[str],
        confidence_threshold: float,
        nms_iou_threshold: float,
        device: str | torch.device | None = "auto",
        roi_canvas_size: tuple[int, int] | None = None,
        model_format: str = SUPPORTED_FORMAT,
        max_detections: int = 300,
    ) -> None:
        if model_format != self.SUPPORTED_FORMAT:
            raise ValueError(
                f"不支持的模型格式 {model_format!r}；当前适配器仅支持 "
                f"{self.SUPPORTED_FORMAT!r}"
            )
        if len(input_size) != 2 or min(input_size) <= 0:
            raise ValueError("input_size 必须是正整数 [height, width]")
        if (
            not math.isfinite(confidence_threshold)
            or not 0.0 <= confidence_threshold <= 1.0
        ):
            raise ValueError("confidence_threshold 必须在 [0, 1] 内")
        if (
            not math.isfinite(nms_iou_threshold)
            or not 0.0 < nms_iou_threshold <= 1.0
        ):
            raise ValueError("nms_iou_threshold 必须在 (0, 1] 内")
        if max_detections <= 0:
            raise ValueError("max_detections 必须大于 0")

        self.weights = Path(weights).expanduser().resolve()
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.roi_canvas_size = (
            (int(roi_canvas_size[0]), int(roi_canvas_size[1]))
            if roi_canvas_size is not None
            else None
        )
        self.confidence_threshold = float(confidence_threshold)
        self.nms_iou_threshold = float(nms_iou_threshold)
        self.max_detections = int(max_detections)
        self.device = _resolve_device(device)

        self.model = load_yolov5_checkpoint(self.weights)
        self.model = self.model.float().to(self.device).eval()
        self.class_names = _normalized_model_names(self.model.names)
        configured_names = [str(name) for name in class_names]
        if configured_names != self.class_names:
            raise ValueError(
                f"{self.weights.name} 的类别与配置不一致：模型={self.class_names}，"
                f"配置={configured_names}"
            )
        detect = self.model.model[-1]
        if int(detect.nc) != len(self.class_names):
            raise RuntimeError(
                f"Detect.nc={detect.nc} 与类别数量 {len(self.class_names)} 不一致"
            )
        target_names = [str(name) for name in target_classes]
        missing = sorted(set(target_names) - set(self.class_names))
        if missing:
            raise ValueError(f"target_classes 包含模型不存在的类别：{missing}")
        self.target_classes = tuple(target_names)
        self._target_ids = [
            self.class_names.index(name) for name in self.target_classes
        ]

    def _tensor_from_bgr(self, image: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1))
        return (
            torch.from_numpy(tensor)
            .to(self.device, dtype=torch.float32)
            .div_(255.0)
            .unsqueeze(0)
        )

    def _postprocess(
        self,
        prediction: torch.Tensor,
        *,
        transforms: Sequence[Any],
        source_size: tuple[int, int],
    ) -> list[RawDetection]:
        if prediction.ndim != 2:
            raise RuntimeError(f"YOLOv5 输出维度异常：{tuple(prediction.shape)}")
        if prediction.shape[1] != 5 + len(self.class_names):
            raise RuntimeError(
                f"YOLOv5 输出列数 {prediction.shape[1]} 与类别配置 "
                f"{len(self.class_names)} 不匹配"
            )
        objectness = prediction[:, 4]
        target_ids = torch.tensor(
            self._target_ids, device=prediction.device, dtype=torch.long
        )
        target_scores = prediction[:, 5 + target_ids]
        if len(self._target_ids) == 1:
            scores = objectness * target_scores[:, 0]
            class_ids = torch.full_like(
                scores, self._target_ids[0], dtype=torch.long
            )
        else:
            class_score, local_ids = target_scores.max(dim=1)
            scores = objectness * class_score
            class_ids = target_ids[local_ids]

        keep = torch.isfinite(scores) & (scores >= self.confidence_threshold)
        if not bool(keep.any()):
            return []
        boxes_xywh = prediction[keep, :4]
        scores = scores[keep]
        class_ids = class_ids[keep]
        xyxy = torch.empty_like(boxes_xywh)
        half = boxes_xywh[:, 2:4] / 2.0
        xyxy[:, 0:2] = boxes_xywh[:, 0:2] - half
        xyxy[:, 2:4] = boxes_xywh[:, 0:2] + half
        valid_size = torch.isfinite(xyxy).all(dim=1) & (
            (xyxy[:, 2] > xyxy[:, 0]) & (xyxy[:, 3] > xyxy[:, 1])
        )
        xyxy, scores, class_ids = xyxy[valid_size], scores[valid_size], class_ids[valid_size]
        if len(scores) == 0:
            return []

        max_coordinate = float(
            max(self.input_size + source_size, default=1)
        )
        offsets = class_ids.to(xyxy.dtype).unsqueeze(1) * (max_coordinate + 1.0)
        selected = nms(
            xyxy + offsets,
            scores,
            self.nms_iou_threshold,
        )[: self.max_detections]
        boxes = xyxy[selected].detach().cpu().numpy().astype(np.float64)
        selected_scores = scores[selected].detach().cpu().numpy()
        selected_classes = class_ids[selected].detach().cpu().numpy()
        for transform in reversed(transforms):
            boxes = transform.boxes_to_source(boxes)

        source_width, source_height = source_size
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(source_width))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(source_height))
        valid = (
            np.isfinite(boxes).all(axis=1)
            & (boxes[:, 2] - boxes[:, 0] > 1e-6)
            & (boxes[:, 3] - boxes[:, 1] > 1e-6)
        )
        detections: list[RawDetection] = []
        for box, score, class_id, is_valid in zip(
            boxes, selected_scores, selected_classes, valid
        ):
            if not bool(is_valid):
                continue
            index = int(class_id)
            detections.append(
                RawDetection(
                    bbox_xyxy=(
                        float(box[0]),
                        float(box[1]),
                        float(box[2]),
                        float(box[3]),
                    ),
                    confidence=float(score),
                    class_id=index,
                    class_name=self.class_names[index],
                )
            )
        return detections

    def predict(self, image: np.ndarray) -> list[RawDetection]:
        """对完整 BGR ROI 图像执行推理，坐标恢复到输入图像自身坐标系。"""

        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or image.shape[0] <= 0
            or image.shape[1] <= 0
        ):
            raise ValueError("检测输入必须是 H×W×3 的 BGR uint8 数组")
        source_height, source_width = image.shape[:2]
        working = image
        transforms = []
        if self.roi_canvas_size is not None:
            working, roi_transform = letterbox_transform(
                working,
                self.roi_canvas_size,
                stride=1,
            )
            transforms.append(roi_transform)
        model_image, model_transform = letterbox_transform(
            working,
            self.input_size,
            stride=32,
        )
        transforms.append(model_transform)
        tensor = self._tensor_from_bgr(model_image)
        with torch.inference_mode():
            raw_output = self.model(tensor)
        prediction = (
            raw_output[0]
            if isinstance(raw_output, (tuple, list))
            else raw_output
        )
        if prediction.ndim == 3:
            prediction = prediction[0]
        return self._postprocess(
            prediction,
            transforms=transforms,
            source_size=(source_width, source_height),
        )
