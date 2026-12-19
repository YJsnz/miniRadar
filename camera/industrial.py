"""MindVision 工业相机 mvsdk 适配器（参考 27 赛季相机封装）。"""

from __future__ import annotations

import importlib
from typing import Any

import cv2
import numpy as np

from .base import Camera, CameraError


class MindVisionCameraError(CameraError):
    """迈德威视相机初始化或取流失败。"""


class MindVisionSDKUnavailable(MindVisionCameraError):
    """当前 Python 环境无法导入厂商 SDK。"""


class MindVisionNoCamera(MindVisionCameraError):
    """SDK 已加载，但没有发现匹配的相机。"""


def _load_sdk() -> Any:
    try:
        return importlib.import_module("mvsdk")
    except (ImportError, OSError) as error:
        official_error = error

    # 有些 Linux SDK 发布包只包含 libMVSDK.so 和 C 头文件，没有 Python
    # 包装 mvsdk.py；这种情况下使用项目内的 ctypes 兼容层。
    try:
        from .mindvision_ctypes import create_sdk

        return create_sdk()
    except (ImportError, OSError, RuntimeError) as fallback_error:
        raise MindVisionSDKUnavailable(
            "无法加载 MindVision SDK。请安装厂商 Linux SDK，并在 "
            "~/.config/shark-radar/mindvision.env 中设置 MINDVISION_SDK_ROOT；"
            "工具启动脚本会查找 mvsdk.py 和 SDK 共享库。"
            f" 官方 Python 模块导入详情：{official_error}；"
            f"libMVSDK.so 兼容层详情：{fallback_error}"
        ) from fallback_error


def _device_value(device: Any, method: str) -> Any:
    getter = getattr(device, method, None)
    if not callable(getter):
        return None
    value = getter()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").rstrip("\x00")
    return value


def enumerate_mindvision_devices() -> list[dict[str, Any]]:
    """枚举设备并返回公开信息；不打开设备或申请图像缓冲区。"""
    sdk = _load_sdk()
    enumerate_devices = getattr(sdk, "CameraEnumerateDevice", None)
    if not callable(enumerate_devices):
        raise MindVisionSDKUnavailable("当前 mvsdk 缺少 CameraEnumerateDevice")
    devices = enumerate_devices() or []
    fields = (
        ("friendly_name", "GetFriendlyName"),
        ("serial", "GetSn"),
        ("product_name", "GetProductName"),
        ("driver_version", "GetDriverVersion"),
        ("sensor_type", "GetSensorType"),
        ("port_type", "GetPortType"),
    )
    return [
        {"index": index, **{key: _device_value(device, method) for key, method in fields}}
        for index, device in enumerate(devices)
    ]


class MindVisionCamera(Camera):
    """将 MindVision 帧转换为可跨帧保留的 OpenCV BGR ndarray。"""

    _REQUIRED_API = (
        "CameraEnumerateDevice",
        "CameraInit",
        "CameraGetCapability",
        "CameraSetIspOutFormat",
        "CameraSetTriggerMode",
        "CameraSetAeState",
        "CameraSetExposureTime",
        "CameraAlignMalloc",
        "CameraPlay",
        "CameraGetImageBuffer",
        "CameraImageProcess",
        "CameraReleaseImageBuffer",
        "CameraUnInit",
        "CameraAlignFree",
        "c_ubyte",
    )

    def __init__(
        self,
        exposure_time_us: int | float = 11000,
        device_serial: str | None = None,
        timeout_ms: int = 1000,
        require_single: bool = True,
    ) -> None:
        exposure = float(exposure_time_us)
        if not 4 <= exposure <= 32400:
            raise ValueError("MV-SUA133GC 曝光时间应在 4～32400 μs 范围内")
        if int(timeout_ms) <= 0:
            raise ValueError("timeout_ms 必须大于 0")

        self.exposure_time_us = int(round(exposure))
        self.device_serial = device_serial
        self.timeout_ms = int(timeout_ms)
        self.require_single = require_single
        self.sdk: Any = None
        self.handle: Any = None
        self.frame_buffer: Any = None
        self.is_mono = False
        self.output_is_bgr = True
        self.device_info: dict[str, Any] = {}
        self._image_size: tuple[int, int] | None = None

    @property
    def is_open(self) -> bool:
        return self.handle is not None and self.frame_buffer is not None

    @staticmethod
    def _check_status(status: Any, operation: str) -> None:
        value = getattr(status, "value", status)
        if isinstance(value, (int, np.integer)) and value != 0:
            raise MindVisionCameraError(f"{operation}失败，SDK 状态码={value}")

    def open(self) -> None:
        if self.is_open:
            return
        self.sdk = _load_sdk()
        missing = [name for name in self._REQUIRED_API if not hasattr(self.sdk, name)]
        if missing:
            raise MindVisionSDKUnavailable("当前 mvsdk 缺少所需接口：" + ", ".join(missing))

        try:
            devices = self.sdk.CameraEnumerateDevice() or []
            if not devices:
                raise MindVisionNoCamera("未发现迈德威视相机")
            if self.device_serial:
                devices = [
                    device for device in devices
                    if str(_device_value(device, "GetSn")) == self.device_serial
                ]
                if len(devices) != 1:
                    raise MindVisionNoCamera(f"未唯一匹配相机序列号：{self.device_serial}")
            elif self.require_single and len(devices) != 1:
                raise MindVisionNoCamera("检测到多台相机，请通过 device_serial 指定设备")

            device = devices[0]
            info_fields = (
                ("friendly_name", "GetFriendlyName"),
                ("serial", "GetSn"),
                ("product_name", "GetProductName"),
                ("driver_version", "GetDriverVersion"),
                ("sensor_type", "GetSensorType"),
                ("port_type", "GetPortType"),
            )
            self.device_info = {
                key: _device_value(device, method) for key, method in info_fields
            }
            self.handle = self.sdk.CameraInit(device, -1, -1)
            capability = self.sdk.CameraGetCapability(self.handle)
            self.is_mono = bool(capability.sIspCapacity.bMonoSensor)

            if self.is_mono:
                output_format = getattr(self.sdk, "CAMERA_MEDIA_TYPE_MONO8", None)
                if output_format is None:
                    raise MindVisionCameraError(
                        "当前 mvsdk 缺少图像格式常量 CAMERA_MEDIA_TYPE_MONO8"
                    )
                self._check_status(
                    self.sdk.CameraSetIspOutFormat(self.handle, output_format),
                    "设置相机输出格式",
                )
            else:
                bgr_format = getattr(self.sdk, "CAMERA_MEDIA_TYPE_BGR8", None)
                bgr_status = (
                    self.sdk.CameraSetIspOutFormat(self.handle, bgr_format)
                    if bgr_format is not None
                    else -4
                )
                if getattr(bgr_status, "value", bgr_status) == 0:
                    self.output_is_bgr = True
                else:
                    rgb_format = getattr(self.sdk, "CAMERA_MEDIA_TYPE_RGB8", None)
                    if rgb_format is None:
                        raise MindVisionCameraError(
                            "当前 mvsdk 缺少图像格式常量 CAMERA_MEDIA_TYPE_RGB8"
                        )
                    self._check_status(
                        self.sdk.CameraSetIspOutFormat(self.handle, rgb_format),
                        "设置相机输出格式(RGB8)",
                    )
                    self.output_is_bgr = False
            self._check_status(self.sdk.CameraSetTriggerMode(self.handle, 0), "设置连续采集")
            self._check_status(self.sdk.CameraSetAeState(self.handle, 0), "关闭自动曝光")
            self._check_status(
                self.sdk.CameraSetExposureTime(self.handle, self.exposure_time_us), "设置曝光时间"
            )

            width = int(capability.sResolutionRange.iWidthMax)
            height = int(capability.sResolutionRange.iHeightMax)
            channels = 1 if self.is_mono else 3
            buffer_size = width * height * channels
            if buffer_size <= 0:
                raise MindVisionCameraError("相机 SDK 返回了无效的最大图像尺寸")
            self.frame_buffer = self.sdk.CameraAlignMalloc(buffer_size, 16)
            if not self.frame_buffer:
                raise MindVisionCameraError(f"无法分配相机图像缓冲区（{buffer_size} 字节）")
            self._check_status(self.sdk.CameraPlay(self.handle), "启动相机采集")
            self._image_size = self._read_resolution()
        except Exception:
            self.close()
            raise

    def _read_resolution(self) -> tuple[int, int] | None:
        getter = getattr(self.sdk, "CameraGetImageResolution", None)
        if not callable(getter):
            return None
        resolution = getter(self.handle)
        try:
            width, height = int(resolution.iWidth), int(resolution.iHeight)
        except (AttributeError, TypeError, ValueError):
            return None
        return (width, height) if width > 0 and height > 0 else None

    @staticmethod
    def _plain_value(value: Any) -> Any:
        value = getattr(value, "value", value)
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace").rstrip("\x00")
        if isinstance(value, (int, float, str, bool)) or value is None:
            return value
        try:
            return int(value)
        except (TypeError, ValueError):
            return str(value)

    def get_metadata(self) -> dict[str, Any]:
        if not self.is_open:
            raise MindVisionCameraError("相机尚未打开，无法读取设备信息")
        metadata: dict[str, Any] = {
            "camera_mode": "mindvision",
            "device": dict(self.device_info),
            "output_format": (
                "MONO8"
                if self.is_mono
                else ("BGR8" if self.output_is_bgr else "RGB8")
            ),
            "mono_sensor": self.is_mono,
            "image_size": list(self._image_size) if self._image_size else None,
        }
        for field, method, args in (
            ("exposure_us", "CameraGetExposureTime", (self.handle,)),
            ("analog_gain", "CameraGetAnalogGain", (self.handle,)),
            ("sdk_version", "CameraSdkGetVersionString", ()),
        ):
            getter = getattr(self.sdk, method, None)
            metadata[field] = getter(*args) if callable(getter) else None

        getter = getattr(self.sdk, "CameraGetImageResolution", None)
        resolution = getter(self.handle) if callable(getter) else None
        fields = getattr(resolution, "_fields_", ()) if resolution is not None else ()
        metadata["resolution"] = (
            {
                name: self._plain_value(getattr(resolution, name))
                for name, *_ in fields
                if name != "acDescription"
            }
            if fields else None
        )
        return metadata

    def read(self, timeout_s: float = 1.0) -> np.ndarray:
        if not self.is_open:
            raise MindVisionCameraError("相机尚未打开")
        if timeout_s <= 0:
            raise ValueError("timeout_s 必须大于 0")
        timeout_ms = max(1, int(round(timeout_s * 1000)))
        try:
            raw_data, frame_head = self.sdk.CameraGetImageBuffer(self.handle, timeout_ms)
        except Exception as error:
            raise MindVisionCameraError(f"等待 MindVision 相机帧失败：{error}") from error

        try:
            self._check_status(
                self.sdk.CameraImageProcess(self.handle, raw_data, self.frame_buffer, frame_head),
                "转换相机图像",
            )
            width, height = int(frame_head.iWidth), int(frame_head.iHeight)
            byte_count = int(frame_head.uBytes)
            channels = 1 if self.is_mono else 3
            expected = width * height * channels
            if width <= 0 or height <= 0 or byte_count < expected:
                raise MindVisionCameraError(
                    f"相机帧规格无效：{width}×{height}，数据长度={byte_count}"
                )
            address = getattr(self.frame_buffer, "value", self.frame_buffer)
            buffer_view = (self.sdk.c_ubyte * expected).from_address(int(address))
            image = np.frombuffer(buffer_view, dtype=np.uint8, count=expected)
            if self.is_mono:
                return cv2.cvtColor(image.reshape(height, width), cv2.COLOR_GRAY2BGR)
            bgr_image = image.reshape(height, width, 3).copy()
            if not self.output_is_bgr:
                bgr_image = cv2.cvtColor(bgr_image, cv2.COLOR_RGB2BGR)
            return bgr_image
        finally:
            self.sdk.CameraReleaseImageBuffer(self.handle, raw_data)

    def close(self) -> None:
        if self.handle is not None:
            stop = getattr(self.sdk, "CameraStop", None)
            if callable(stop):
                try:
                    stop(self.handle)
                except Exception:
                    pass
            try:
                self.sdk.CameraUnInit(self.handle)
            except Exception:
                pass
            self.handle = None
        if self.frame_buffer is not None:
            try:
                self.sdk.CameraAlignFree(self.frame_buffer)
            except Exception:
                pass
            self.frame_buffer = None
        self.output_is_bgr = True
        self._image_size = None

    def __enter__(self) -> MindVisionCamera:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()


IndustrialCamera = MindVisionCamera
