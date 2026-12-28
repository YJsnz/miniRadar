"""全图相机去畸变。

映射表在构造时由 ``K, D, K_new, image_size`` 一次性生成，每帧只执行
``cv2.remap``。运行帧的分辨率必须与标定档案完全一致，不做隐式裁剪或缩放。
"""

from __future__ import annotations

import cv2
import numpy as np

from core.config import IntrinsicsConfig

from .calibration import (
    CalibrationError,
    GeometryMismatchError,
    IntrinsicsCalibration,
)


class Undistorter:
    """绑定一份有效内参的全图去畸变器。"""

    def __init__(
        self,
        calibration: IntrinsicsCalibration | IntrinsicsConfig,
    ) -> None:
        if isinstance(calibration, IntrinsicsConfig):
            calibration = IntrinsicsCalibration.from_config(calibration)
        if not isinstance(calibration, IntrinsicsCalibration):
            raise TypeError("calibration 必须是 IntrinsicsCalibration 或 IntrinsicsConfig")
        self.calibration = calibration
        self.image_size = calibration.image_size
        self.geometry_id = calibration.geometry_id
        try:
            map_x, map_y = cv2.initUndistortRectifyMap(
                calibration.K,
                calibration.D,
                None,
                calibration.K_new,
                calibration.image_size,
                cv2.CV_16SC2,
            )
        except cv2.error as error:
            raise CalibrationError(f"初始化去畸变映射失败：{error}") from error
        if (
            map_x.shape[:2] != (self.image_size[1], self.image_size[0])
            or map_y.shape[:2] != (self.image_size[1], self.image_size[0])
        ):
            raise CalibrationError("OpenCV 返回的去畸变映射尺寸与内参 image_size 不一致")
        self._maps = (map_x, map_y)

    @property
    def maps(self) -> tuple[np.ndarray, np.ndarray]:
        """返回 ``(map_x, map_y)``；调用方不得修改映射数组。"""

        return self._maps

    def require_frame_size(self, frame: np.ndarray) -> None:
        if not isinstance(frame, np.ndarray):
            raise TypeError("图像必须是 NumPy ndarray")
        if frame.ndim not in (2, 3) or frame.shape[0] <= 0 or frame.shape[1] <= 0:
            raise CalibrationError("图像必须是 H×W 或 H×W×C 的非空数组")
        if frame.ndim == 3 and frame.shape[2] not in (1, 3, 4):
            raise CalibrationError("彩色图像通道数必须是 1、3 或 4")
        actual_size = (int(frame.shape[1]), int(frame.shape[0]))
        if actual_size != self.image_size:
            raise GeometryMismatchError(
                f"运行图像尺寸 {actual_size[0]}×{actual_size[1]} 与内参尺寸 "
                f"{self.image_size[0]}×{self.image_size[1]} 不一致"
            )

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """对完整图像应用预计算去畸变映射。"""

        self.require_frame_size(frame)
        try:
            return cv2.remap(
                frame,
                self._maps[0],
                self._maps[1],
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
        except cv2.error as error:
            raise CalibrationError(f"去畸变 remap 失败：{error}") from error

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        return self.apply(frame)

    def undistort(self, frame: np.ndarray) -> np.ndarray:
        """``apply`` 的语义化别名。"""

        return self.apply(frame)


def create_undistort_maps(
    calibration: IntrinsicsCalibration | IntrinsicsConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """创建并返回 OpenCV 的 ``CV_16SC2`` 去畸变映射表。"""

    return Undistorter(calibration).maps


def undistort_image(
    frame: np.ndarray,
    calibration: IntrinsicsCalibration | IntrinsicsConfig,
) -> np.ndarray:
    """单次图像去畸变便捷函数；批量帧应复用 ``Undistorter``。"""

    return Undistorter(calibration).apply(frame)
