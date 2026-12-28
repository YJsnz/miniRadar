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
from .synthetic import (
    DEFAULT_SYNTHETIC_VEHICLES,
    SYNTHETIC_FPS,
    SYNTHETIC_GEOMETRY_ID,
    SYNTHETIC_HEIGHT,
    SYNTHETIC_SEED,
    SYNTHETIC_WIDTH,
    SyntheticCamera,
    SyntheticVehicle,
    SyntheticVehicleBox,
    synthetic_geometry_id,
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
    "DEFAULT_SYNTHETIC_VEHICLES",
    "SYNTHETIC_FPS",
    "SYNTHETIC_GEOMETRY_ID",
    "SYNTHETIC_HEIGHT",
    "SYNTHETIC_SEED",
    "SYNTHETIC_WIDTH",
    "SyntheticCamera",
    "SyntheticVehicle",
    "SyntheticVehicleBox",
    "synthetic_geometry_id",
]
