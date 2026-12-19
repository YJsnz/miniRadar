"""MindVision Linux SDK 的纯 ctypes 兼容层。

部分 Linux SDK 发布包只包含 ``libMVSDK.so`` 和 C 头文件，没有 Python
封装 ``mvsdk.py``。本模块按 ``CameraDefine.h`` / ``CameraApi.h`` 的 ABI
提供 :class:`camera.industrial.MindVisionCamera` 所需的最小同步接口。
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from pathlib import Path
from typing import Any


class MindVisionCtypesError(RuntimeError):
    """ctypes SDK 加载、ABI 或调用失败。"""


CAMERA_STATUS_SUCCESS = 0
CAMERA_STATUS_NO_DEVICE_FOUND = -16

CAMERA_MEDIA_TYPE_MONO8 = 0x01080001
CAMERA_MEDIA_TYPE_RGB8 = 0x02180014
CAMERA_MEDIA_TYPE_BGR8 = 0x02180015

STATUS_TEXT = {
    0: "成功",
    -1: "一般性失败",
    -2: "SDK 内部错误",
    -4: "相机或 SDK 不支持该操作",
    -5: "SDK 尚未初始化",
    -6: "参数无效",
    -7: "参数超出范围",
    -12: "等待图像超时",
    -13: "硬件 I/O 错误",
    -14: "通信错误",
    -15: "总线错误",
    -16: "未发现设备",
    -18: "相机已被其他程序占用",
    -19: "相机已经关闭",
    -21: "内存不足",
    -25: "图像采集失败",
    -26: "图像数据丢失",
    -28: "相机忙",
    -33: "USB 控制传输错误",
    -34: "USB Bulk 传输错误",
    -38: "相机连接已断开",
    -45: "无权限访问相机",
}


class CameraDevInfo(ctypes.Structure):
    """``tSdkCameraDevInfo``。"""

    _fields_ = [
        ("acProductSeries", ctypes.c_char * 32),
        ("acProductName", ctypes.c_char * 32),
        ("acFriendlyName", ctypes.c_char * 32),
        ("acLinkName", ctypes.c_char * 32),
        ("acDriverVersion", ctypes.c_char * 32),
        ("acSensorType", ctypes.c_char * 32),
        ("acPortType", ctypes.c_char * 32),
        ("acSn", ctypes.c_char * 32),
        ("uInstance", ctypes.c_uint32),
    ]


class SdkResolutionRange(ctypes.Structure):
    """``tSdkResolutionRange``。"""

    _fields_ = [
        ("iHeightMax", ctypes.c_int),
        ("iHeightMin", ctypes.c_int),
        ("iWidthMax", ctypes.c_int),
        ("iWidthMin", ctypes.c_int),
        ("uSkipModeMask", ctypes.c_uint),
        ("uBinSumModeMask", ctypes.c_uint),
        ("uBinAverageModeMask", ctypes.c_uint),
        ("uResampleMask", ctypes.c_uint),
    ]


class SdkImageResolution(ctypes.Structure):
    """``tSdkImageResolution``。"""

    _fields_ = [
        ("iIndex", ctypes.c_int),
        ("acDescription", ctypes.c_char * 32),
        ("uBinSumMode", ctypes.c_uint),
        ("uBinAverageMode", ctypes.c_uint),
        ("uSkipMode", ctypes.c_uint),
        ("uResampleMask", ctypes.c_uint),
        ("iHOffsetFOV", ctypes.c_int),
        ("iVOffsetFOV", ctypes.c_int),
        ("iWidthFOV", ctypes.c_int),
        ("iHeightFOV", ctypes.c_int),
        ("iWidth", ctypes.c_int),
        ("iHeight", ctypes.c_int),
        ("iWidthZoomHd", ctypes.c_int),
        ("iHeightZoomHd", ctypes.c_int),
        ("iWidthZoomSw", ctypes.c_int),
        ("iHeightZoomSw", ctypes.c_int),
    ]


class SdkExpose(ctypes.Structure):
    """``tSdkExpose``。"""

    _fields_ = [
        ("uiTargetMin", ctypes.c_uint),
        ("uiTargetMax", ctypes.c_uint),
        ("uiAnalogGainMin", ctypes.c_uint),
        ("uiAnalogGainMax", ctypes.c_uint),
        ("fAnalogGainStep", ctypes.c_float),
        ("uiExposeTimeMin", ctypes.c_uint),
        ("uiExposeTimeMax", ctypes.c_uint),
    ]


class SdkRgbGainRange(ctypes.Structure):
    """``tRgbGainRange``。"""

    _fields_ = [
        ("iRGainMin", ctypes.c_int),
        ("iRGainMax", ctypes.c_int),
        ("iGGainMin", ctypes.c_int),
        ("iGGainMax", ctypes.c_int),
        ("iBGainMin", ctypes.c_int),
        ("iBGainMax", ctypes.c_int),
    ]


class SdkMinMax(ctypes.Structure):
    """``tSaturationRange`` / ``tGammaRange`` 等 iMin/iMax 结构。"""

    _fields_ = [
        ("iMin", ctypes.c_int),
        ("iMax", ctypes.c_int),
    ]


class SdkIspCapacity(ctypes.Structure):
    """``tSdkIspCapacity``。"""

    _fields_ = [
        ("bMonoSensor", ctypes.c_int),
        ("bWbOnce", ctypes.c_int),
        ("bAutoWb", ctypes.c_int),
        ("bAutoExposure", ctypes.c_int),
        ("bManualExposure", ctypes.c_int),
        ("bAntiFlick", ctypes.c_int),
        ("bDeviceIsp", ctypes.c_int),
        ("bForceUseDeviceIsp", ctypes.c_int),
        ("bZoomHD", ctypes.c_int),
    ]


class SdkCameraCapability(ctypes.Structure):
    """``tSdkCameraCapbility``。"""

    _fields_ = [
        ("pTriggerDesc", ctypes.c_void_p),
        ("iTriggerDesc", ctypes.c_int),
        ("pImageSizeDesc", ctypes.c_void_p),
        ("iImageSizeDesc", ctypes.c_int),
        ("pClrTempDesc", ctypes.c_void_p),
        ("iClrTempDesc", ctypes.c_int),
        ("pMediaTypeDesc", ctypes.c_void_p),
        ("iMediaTypdeDesc", ctypes.c_int),
        ("pFrameSpeedDesc", ctypes.c_void_p),
        ("iFrameSpeedDesc", ctypes.c_int),
        ("pPackLenDesc", ctypes.c_void_p),
        ("iPackLenDesc", ctypes.c_int),
        ("iOutputIoCounts", ctypes.c_int),
        ("iInputIoCounts", ctypes.c_int),
        ("pPresetLutDesc", ctypes.c_void_p),
        ("iPresetLut", ctypes.c_int),
        ("iUserDataMaxLen", ctypes.c_int),
        ("bParamInDevice", ctypes.c_int),
        ("pAeAlmSwDesc", ctypes.c_void_p),
        ("iAeAlmSwDesc", ctypes.c_int),
        ("pAeAlmHdDesc", ctypes.c_void_p),
        ("iAeAlmHdDesc", ctypes.c_int),
        ("pBayerDecAlmSwDesc", ctypes.c_void_p),
        ("iBayerDecAlmSwDesc", ctypes.c_int),
        ("pBayerDecAlmHdDesc", ctypes.c_void_p),
        ("iBayerDecAlmHdDesc", ctypes.c_int),
        ("sExposeDesc", SdkExpose),
        ("sResolutionRange", SdkResolutionRange),
        ("sRgbGainRange", SdkRgbGainRange),
        ("sSaturationRange", SdkMinMax),
        ("sGammaRange", SdkMinMax),
        ("sContrastRange", SdkMinMax),
        ("sSharpnessRange", SdkMinMax),
        ("sIspCapacity", SdkIspCapacity),
    ]


class FrameHead(ctypes.Structure):
    """``tSdkFrameHead``。"""

    _fields_ = [
        ("uiMediaType", ctypes.c_uint),
        ("uBytes", ctypes.c_uint),
        ("iWidth", ctypes.c_int32),
        ("iHeight", ctypes.c_int32),
        ("iWidthZoomSw", ctypes.c_int32),
        ("iHeightZoomSw", ctypes.c_int32),
        ("bIsTrigger", ctypes.c_int32),
        ("uiTimeStamp", ctypes.c_uint32),
        ("uiExpTime", ctypes.c_uint32),
        ("fAnalogGain", ctypes.c_float),
        ("iGamma", ctypes.c_int32),
        ("iContrast", ctypes.c_int32),
        ("iSaturation", ctypes.c_int32),
        ("fRgain", ctypes.c_float),
        ("fGgain", ctypes.c_float),
        ("fBgain", ctypes.c_float),
    ]


if ctypes.sizeof(CameraDevInfo) != 260:
    raise RuntimeError(
        f"CameraDevInfo ABI 不匹配：{ctypes.sizeof(CameraDevInfo)} != 260"
    )
if ctypes.sizeof(SdkCameraCapability) != 344:
    raise RuntimeError(
        "SdkCameraCapability ABI 不匹配："
        f"{ctypes.sizeof(SdkCameraCapability)} != 344"
    )
if ctypes.sizeof(SdkImageResolution) != 92:
    raise RuntimeError(
        "SdkImageResolution ABI 不匹配："
        f"{ctypes.sizeof(SdkImageResolution)} != 92"
    )
if ctypes.sizeof(FrameHead) != 64:
    raise RuntimeError(
        f"FrameHead ABI 不匹配：{ctypes.sizeof(FrameHead)} != 64"
    )


def _status_text(status: int) -> str:
    return STATUS_TEXT.get(int(status), "未知 SDK 错误")


def _check_status(status: int, operation: str) -> None:
    if int(status) != CAMERA_STATUS_SUCCESS:
        raise MindVisionCtypesError(
            f"{operation} 失败：{int(status)}（{_status_text(status)}）"
        )


def _decode_c_string(value: bytes) -> str:
    return value.split(b"\0", 1)[0].decode("utf-8", errors="replace").strip()


def _pointer_value(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, ctypes.c_void_p):
        return int(value.value or 0)
    if isinstance(value, int):
        return value
    extracted = getattr(value, "value", None)
    if isinstance(extracted, int):
        return extracted
    return int(ctypes.cast(value, ctypes.c_void_p).value or 0)


class MindVisionDeviceInfo:
    """``CameraDevInfo`` 的 Python 包装，提供与官方 ``mvsdk`` 相同方法。"""

    def __init__(self, index: int, raw: CameraDevInfo) -> None:
        self.index = int(index)
        self.raw = raw

    @property
    def product(self) -> str:
        return _decode_c_string(self.raw.acProductName)

    @property
    def serial(self) -> str:
        return _decode_c_string(self.raw.acSn)

    def GetProductSeries(self) -> str:
        return _decode_c_string(self.raw.acProductSeries)

    def GetProductName(self) -> str:
        return _decode_c_string(self.raw.acProductName)

    def GetFriendlyName(self) -> str:
        return _decode_c_string(self.raw.acFriendlyName)

    def GetLinkName(self) -> str:
        return _decode_c_string(self.raw.acLinkName)

    def GetDriverVersion(self) -> str:
        return _decode_c_string(self.raw.acDriverVersion)

    def GetSensorType(self) -> str:
        return _decode_c_string(self.raw.acSensorType)

    def GetPortType(self) -> str:
        return _decode_c_string(self.raw.acPortType)

    def GetSn(self) -> str:
        return self.serial

    def __repr__(self) -> str:
        return (
            f"MindVisionDeviceInfo(index={self.index}, product={self.product!r}, "
            f"serial={self.serial!r})"
        )


def _read_env_file() -> dict[str, str]:
    env_file = os.environ.get("MINDVISION_ENV_FILE")
    if env_file:
        candidates = [Path(env_file).expanduser()]
    else:
        config_home = Path(
            os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")
        )
        candidates = [config_home / "shark-radar" / "mindvision.env"]
    result: dict[str, str] = {}
    for path in candidates:
        try:
            if not path.is_file():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                text = line.strip()
                if not text or text.startswith("#"):
                    continue
                if text.startswith("export "):
                    text = text[len("export ") :].strip()
                if "=" not in text:
                    continue
                key, value = text.split("=", 1)
                value = value.strip().strip('"').strip("'")
                result[key.strip()] = value
        except OSError:
            continue
    return result


def _candidate_library_paths() -> list[Path]:
    env_values = _read_env_file()
    explicit = os.environ.get("MVSDK_LIBRARY") or env_values.get("MVSDK_LIBRARY")
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    sdk_root = os.environ.get("MINDVISION_SDK_ROOT") or env_values.get(
        "MINDVISION_SDK_ROOT"
    )
    if sdk_root:
        root = Path(sdk_root).expanduser()
        candidates.extend(
            [
                root / "lib" / "x64" / "libMVSDK.so",
                root / "lib" / "libMVSDK.so",
                root / "libMVSDK.so",
            ]
        )
        if root.is_dir():
            for pattern in ("libMVSDK.so", "libMVSDK.so.*", "libmvsdk.so*"):
                try:
                    candidates.extend(sorted(root.rglob(pattern)))
                except OSError:
                    pass
    project_root = Path(__file__).resolve().parents[1]
    candidates.extend(
        [
            project_root / "vendor" / "mvsdk" / "lib" / "x64" / "libMVSDK.so",
            project_root / "libMVSDK.so",
            Path("/opt/MindVision/lib/libMVSDK.so"),
            Path("/opt/MindVision/lib/64/libMVSDK.so"),
            Path("/opt/MVS/lib/64/libMVSDK.so"),
            Path("/usr/local/lib/libMVSDK.so"),
            Path("/usr/lib/libMVSDK.so"),
            Path("/usr/lib/x86_64-linux-gnu/libMVSDK.so"),
        ]
    )
    return candidates


def locate_library() -> Path | str:
    """按环境、项目 vendor 目录和系统常见路径查找 ``libMVSDK.so``。"""
    seen: set[str] = set()
    for candidate in _candidate_library_paths():
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        try:
            if candidate.is_file():
                return candidate.resolve()
        except OSError:
            continue
    found = ctypes.util.find_library("MVSDK")
    if found:
        return found
    raise MindVisionCtypesError(
        "未找到 MindVision 运行库 libMVSDK.so。请设置 MINDVISION_SDK_ROOT "
        "或 MVSDK_LIBRARY，并在 ~/.config/shark-radar/mindvision.env 中登记 SDK 路径。"
    )


class CtypesMindVisionSDK:
    """官方 ``mvsdk`` 模块的同步 ctypes 兼容实现。"""

    CAMERA_MEDIA_TYPE_MONO8 = CAMERA_MEDIA_TYPE_MONO8
    CAMERA_MEDIA_TYPE_RGB8 = CAMERA_MEDIA_TYPE_RGB8
    CAMERA_MEDIA_TYPE_BGR8 = CAMERA_MEDIA_TYPE_BGR8
    c_ubyte = ctypes.c_ubyte

    def __init__(self, library: Path | str | None = None) -> None:
        library_path = locate_library() if library is None else library
        try:
            self.lib = ctypes.CDLL(str(library_path))
        except OSError as error:
            raise MindVisionCtypesError(
                f"无法加载 MindVision 库 {library_path}：{error}"
            ) from error
        self.library = str(library_path)
        self._bind_functions()
        if hasattr(self.lib, "CameraSdkInit"):
            status = self.lib.CameraSdkInit(1)
            _check_status(status, "CameraSdkInit")

    def _bind(self, name: str, argtypes: list[Any], restype: Any) -> None:
        function = getattr(self.lib, name)
        function.argtypes = argtypes
        function.restype = restype

    def _bind_functions(self) -> None:
        handle = ctypes.c_int
        byte_ptr = ctypes.c_void_p
        frame_head_ptr = ctypes.POINTER(FrameHead)
        dev_ptr = ctypes.POINTER(CameraDevInfo)
        handle_ptr = ctypes.POINTER(handle)
        required = (
            "CameraEnumerateDevice",
            "CameraInit",
            "CameraUnInit",
            "CameraStop",
            "CameraPlay",
            "CameraSetTriggerMode",
            "CameraSetAeState",
            "CameraSetExposureTime",
            "CameraSetIspOutFormat",
            "CameraGetCapability",
            "CameraAlignMalloc",
            "CameraAlignFree",
            "CameraGetImageBuffer",
            "CameraImageProcess",
            "CameraReleaseImageBuffer",
        )
        bindings: dict[str, tuple[list[Any], Any]] = {
            "CameraSdkInit": ([ctypes.c_int], ctypes.c_int),
            "CameraEnumerateDevice": (
                [dev_ptr, ctypes.POINTER(ctypes.c_int)],
                ctypes.c_int,
            ),
            "CameraInit": (
                [dev_ptr, ctypes.c_int, ctypes.c_int, handle_ptr],
                ctypes.c_int,
            ),
            "CameraUnInit": ([handle], ctypes.c_int),
            "CameraStop": ([handle], ctypes.c_int),
            "CameraPlay": ([handle], ctypes.c_int),
            "CameraSetTriggerMode": ([handle, ctypes.c_int], ctypes.c_int),
            "CameraSetAeState": ([handle, ctypes.c_int], ctypes.c_int),
            "CameraSetExposureTime": ([handle, ctypes.c_double], ctypes.c_int),
            "CameraSetIspOutFormat": ([handle, ctypes.c_uint], ctypes.c_int),
            "CameraGetCapability": (
                [handle, ctypes.POINTER(SdkCameraCapability)],
                ctypes.c_int,
            ),
            "CameraGetImageResolution": (
                [handle, ctypes.POINTER(SdkImageResolution)],
                ctypes.c_int,
            ),
            "CameraGetExposureTime": (
                [handle, ctypes.POINTER(ctypes.c_double)],
                ctypes.c_int,
            ),
            "CameraGetAnalogGain": (
                [handle, ctypes.POINTER(ctypes.c_int)],
                ctypes.c_int,
            ),
            "CameraAlignMalloc": ([ctypes.c_int, ctypes.c_int], byte_ptr),
            "CameraAlignFree": ([byte_ptr], None),
            "CameraGetImageBuffer": (
                [handle, frame_head_ptr, ctypes.POINTER(byte_ptr), ctypes.c_uint],
                ctypes.c_int,
            ),
            "CameraImageProcess": (
                [handle, byte_ptr, byte_ptr, frame_head_ptr],
                ctypes.c_int,
            ),
            "CameraReleaseImageBuffer": ([handle, byte_ptr], ctypes.c_int),
            "CameraSdkGetVersionString": ([ctypes.c_char_p], ctypes.c_int),
        }
        for name, (argtypes, restype) in bindings.items():
            if name in required and not hasattr(self.lib, name):
                raise MindVisionCtypesError(f"SDK 库缺少函数 {name}")
            if hasattr(self.lib, name):
                self._bind(name, argtypes, restype)

    def CameraEnumerateDevice(self, capacity: int = 16) -> list[MindVisionDeviceInfo]:
        capacity = max(1, int(capacity))
        devices = (CameraDevInfo * capacity)()
        count = ctypes.c_int(capacity)
        status = int(self.lib.CameraEnumerateDevice(devices, ctypes.byref(count)))
        if status == CAMERA_STATUS_NO_DEVICE_FOUND:
            return []
        if status != CAMERA_STATUS_SUCCESS:
            raise MindVisionCtypesError(
                f"CameraEnumerateDevice 失败：{status}（{_status_text(status)}）"
            )
        actual = max(0, int(count.value))
        if actual > capacity:
            devices = (CameraDevInfo * actual)()
            count = ctypes.c_int(actual)
            _check_status(
                self.lib.CameraEnumerateDevice(devices, ctypes.byref(count)),
                "CameraEnumerateDevice",
            )
        actual = min(actual, int(count.value), len(devices))
        return [MindVisionDeviceInfo(index, devices[index]) for index in range(actual)]

    def CameraInit(
        self,
        device: MindVisionDeviceInfo | CameraDevInfo,
        param_load_mode: int = -1,
        team: int = -1,
    ) -> int:
        raw = device.raw if isinstance(device, MindVisionDeviceInfo) else device
        if not isinstance(raw, CameraDevInfo):
            raise TypeError("CameraInit 需要 MindVisionDeviceInfo 或 CameraDevInfo")
        handle = ctypes.c_int()
        status = int(
            self.lib.CameraInit(
                ctypes.byref(raw),
                int(param_load_mode),
                int(team),
                ctypes.byref(handle),
            )
        )
        if status != CAMERA_STATUS_SUCCESS:
            raise MindVisionCtypesError(
                f"CameraInit 失败：{status}（{_status_text(status)}）"
            )
        return int(handle.value)

    def CameraUnInit(self, handle: int) -> int:
        return int(self.lib.CameraUnInit(int(handle)))

    def CameraStop(self, handle: int) -> int:
        return int(self.lib.CameraStop(int(handle)))

    def CameraPlay(self, handle: int) -> int:
        return int(self.lib.CameraPlay(int(handle)))

    def CameraSetTriggerMode(self, handle: int, mode: int) -> int:
        return int(self.lib.CameraSetTriggerMode(int(handle), int(mode)))

    def CameraSetAeState(self, handle: int, enabled: int | bool) -> int:
        return int(self.lib.CameraSetAeState(int(handle), int(bool(enabled))))

    def CameraSetExposureTime(self, handle: int, exposure_us: float) -> int:
        return int(self.lib.CameraSetExposureTime(int(handle), float(exposure_us)))

    def CameraGetExposureTime(self, handle: int) -> float | None:
        value = ctypes.c_double()
        status = int(
            self.lib.CameraGetExposureTime(int(handle), ctypes.byref(value))
        )
        return float(value.value) if status == CAMERA_STATUS_SUCCESS else None

    def CameraGetAnalogGain(self, handle: int) -> int | None:
        value = ctypes.c_int()
        status = int(
            self.lib.CameraGetAnalogGain(int(handle), ctypes.byref(value))
        )
        return int(value.value) if status == CAMERA_STATUS_SUCCESS else None

    def CameraSetIspOutFormat(self, handle: int, media_type: int) -> int:
        return int(self.lib.CameraSetIspOutFormat(int(handle), int(media_type)))

    def CameraGetCapability(self, handle: int) -> SdkCameraCapability:
        capability = SdkCameraCapability()
        _check_status(
            self.lib.CameraGetCapability(int(handle), ctypes.byref(capability)),
            "CameraGetCapability",
        )
        return capability

    def CameraGetImageResolution(self, handle: int) -> SdkImageResolution | None:
        resolution = SdkImageResolution()
        status = int(
            self.lib.CameraGetImageResolution(int(handle), ctypes.byref(resolution))
        )
        return resolution if status == CAMERA_STATUS_SUCCESS else None

    def CameraAlignMalloc(self, size: int, align: int) -> ctypes.c_void_p:
        address = self.lib.CameraAlignMalloc(int(size), int(align))
        value = _pointer_value(address)
        if value == 0:
            raise MindVisionCtypesError("CameraAlignMalloc 返回空指针")
        return ctypes.c_void_p(value)

    def CameraAlignFree(self, buffer: Any) -> None:
        address = _pointer_value(buffer)
        if address:
            self.lib.CameraAlignFree(ctypes.c_void_p(address))

    def CameraGetImageBuffer(
        self,
        handle: int,
        timeout_ms: int,
    ) -> tuple[ctypes.c_void_p, FrameHead]:
        frame_head = FrameHead()
        raw_buffer = ctypes.c_void_p()
        status = int(
            self.lib.CameraGetImageBuffer(
                int(handle),
                ctypes.byref(frame_head),
                ctypes.byref(raw_buffer),
                ctypes.c_uint(max(0, int(timeout_ms))),
            )
        )
        if status != CAMERA_STATUS_SUCCESS:
            raise MindVisionCtypesError(
                f"CameraGetImageBuffer 失败：{status}（{_status_text(status)}）"
            )
        return raw_buffer, frame_head

    def CameraImageProcess(
        self,
        handle: int,
        raw_data: Any,
        output_buffer: Any,
        frame_head: FrameHead,
    ) -> int:
        if not isinstance(frame_head, FrameHead):
            raise TypeError("frame_head 必须是 FrameHead")
        status = int(
            self.lib.CameraImageProcess(
                int(handle),
                ctypes.c_void_p(_pointer_value(raw_data)),
                ctypes.c_void_p(_pointer_value(output_buffer)),
                ctypes.byref(frame_head),
            )
        )
        return status

    def CameraReleaseImageBuffer(self, handle: int, raw_data: Any) -> int:
        return int(
            self.lib.CameraReleaseImageBuffer(
                int(handle), ctypes.c_void_p(_pointer_value(raw_data))
            )
        )

    def CameraSdkGetVersionString(self) -> str | None:
        if not hasattr(self.lib, "CameraSdkGetVersionString"):
            return None
        buffer = ctypes.create_string_buffer(128)
        status = int(self.lib.CameraSdkGetVersionString(buffer))
        if status != CAMERA_STATUS_SUCCESS:
            return None
        return _decode_c_string(buffer.value)


def create_sdk() -> CtypesMindVisionSDK:
    """定位库并返回 ctypes SDK 实例。"""
    return CtypesMindVisionSDK()


__all__ = [
    "CAMERA_MEDIA_TYPE_BGR8",
    "CAMERA_MEDIA_TYPE_MONO8",
    "CAMERA_MEDIA_TYPE_RGB8",
    "CtypesMindVisionSDK",
    "MindVisionCtypesError",
    "MindVisionDeviceInfo",
    "create_sdk",
    "locate_library",
]
