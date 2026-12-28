"""车辆/装甲板双层检测器与显式隔离的模拟检测器。

真实模型导出采用延迟导入，使没有安装 PyTorch/推理依赖的环境仍可单独使用
``SyntheticDetector``。
"""

from __future__ import annotations

import importlib
from typing import Any

from .synthetic import SyntheticDetector


_LAZY_EXPORTS = {
    "ArmorDetector": (".armor", "ArmorDetector"),
    "Detector": (".detector", "Detector"),
    "Model": (".yolov5", "Model"),
    "RawDetection": (".yolov5", "RawDetection"),
    "VehicleDetector": (".vehicle", "VehicleDetector"),
    "YoloV5Detector": (".yolov5", "YoloV5Detector"),
    "load_yolov5_checkpoint": (".yolov5", "load_yolov5_checkpoint"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    value = getattr(importlib.import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value

__all__ = [
    "ArmorDetector",
    "Detector",
    "Model",
    "RawDetection",
    "SyntheticDetector",
    "VehicleDetector",
    "YoloV5Detector",
    "load_yolov5_checkpoint",
    "SyntheticDetector",
]
