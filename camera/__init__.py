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
from .synthetic import SyntheticCamera, SyntheticCameraError, synthetic_frame
from .video import VideoCamera, VideoCameraError
from .webcam import USBCamera, WebcamCamera, WebcamCameraError

__all__ = [
    "Camera",
    "CameraError",
    "IndustrialCamera",
    "MindVisionCamera",
    "MindVisionCameraError",
    "MindVisionNoCamera",
    "MindVisionSDKUnavailable",
    "SyntheticCamera",
    "SyntheticCameraError",
    "USBCamera",
    "VideoCamera",
    "VideoCameraError",
    "WebcamCamera",
    "WebcamCameraError",
    "enumerate_mindvision_devices",
    "synthetic_frame",
]
