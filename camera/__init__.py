"""相机输入适配器。"""

from .base import Camera, CameraError
from .industrial import (
    IndustrialCamera,
    MindVisionCamera,
    MindVisionCameraError,
    MindVisionNoCamera,
    MindVisionSDKUnavailable,
    enumerate_mindvision_devices,
)

__all__ = [
    "Camera",
    "CameraError",
    "IndustrialCamera",
    "MindVisionCamera",
    "MindVisionCameraError",
    "MindVisionNoCamera",
    "MindVisionSDKUnavailable",
    "enumerate_mindvision_devices",
]
