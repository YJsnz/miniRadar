"""相机驱动统一接口。所有实现返回 BGR uint8 图像。"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class CameraError(RuntimeError):
    """相机初始化、取流或设备访问失败。"""


class Camera(ABC):
    """所有相机输入适配器都需要实现的接口。"""

    @abstractmethod
    def open(self) -> None:
        """连接设备并开始采集。"""

    @abstractmethod
    def read(self, timeout_s: float = 1.0) -> np.ndarray:
        """读取一帧 BGR 图像；失败时抛出 CameraError。"""

    @abstractmethod
    def close(self) -> None:
        """停止采集并释放设备资源。"""

    @abstractmethod
    def get_metadata(self) -> dict[str, Any]:
        """返回设备身份、当前图像规格及可读取的相机参数。"""
