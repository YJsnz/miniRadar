"""相机畸变矫正映射与逐帧重映射。"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .calibration import (
    CameraCalibrationError,
    CameraIntrinsics,
)


class UndistortError(CameraCalibrationError):
    """畸变矫正参数、尺寸或图像不合法。"""


class Undistorter:
    """预计算 ``initUndistortRectifyMap`` 映射表并执行去畸变。"""

    def __init__(
        self,
        K: np.ndarray,
        D: np.ndarray,
        K_new: np.ndarray,
        image_size: tuple[int, int],
        *,
        geometry_id: str | None = None,
        simulated: bool = False,
    ) -> None:
        matrix = np.asarray(K, dtype=np.float64)
        distortion = np.asarray(D, dtype=np.float64).reshape(-1, 1)
        new_matrix = np.asarray(K_new, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise UndistortError("K 必须是有限 3×3 矩阵")
        if new_matrix.shape != (3, 3) or not np.isfinite(new_matrix).all():
            raise UndistortError("K_new 必须是有限 3×3 矩阵")
        if distortion.size != 5 or not np.isfinite(distortion).all():
            raise UndistortError(
                "D 必须是有限的五参数 [k1, k2, p1, p2, k3]"
            )
        if (
            not isinstance(image_size, (tuple, list))
            or len(image_size) != 2
            or any(
                isinstance(item, bool) or not isinstance(item, int) or item <= 0
                for item in image_size
            )
        ):
            raise UndistortError("image_size 必须是 [宽, 高] 两个正整数")

        self.K = matrix.copy()
        self.D = distortion.reshape(-1).copy()
        self.K_new = new_matrix.copy()
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.geometry_id = geometry_id
        self.simulated = bool(simulated)
        try:
            self.map1, self.map2 = cv2.initUndistortRectifyMap(
                self.K,
                self.D.reshape(-1, 1),
                None,
                self.K_new,
                self.image_size,
                cv2.CV_16SC2,
            )
        except cv2.error as error:
            raise UndistortError(f"无法初始化去畸变映射表：{error}") from error

    @classmethod
    def from_intrinsics(cls, intrinsics: CameraIntrinsics) -> "Undistorter":
        if not intrinsics.valid:
            raise UndistortError("内参未通过校验，不能创建去畸变器")
        if (
            intrinsics.K is None
            or intrinsics.D is None
            or intrinsics.K_new is None
            or intrinsics.image_size is None
        ):
            raise UndistortError("内参缺少 K、D、K_new 或 image_size")
        return cls(
            intrinsics.K,
            intrinsics.D,
            intrinsics.K_new,
            intrinsics.image_size,
            geometry_id=intrinsics.geometry_id,
            simulated=intrinsics.simulated,
        )

    def apply(self, image: np.ndarray) -> np.ndarray:
        """对一帧图像执行去畸变，尺寸必须与标定完全一致。"""
        if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
            raise UndistortError("输入图像必须是二维或三维 numpy 数组")
        actual = (image.shape[1], image.shape[0])
        if actual != self.image_size:
            raise UndistortError(
                f"帧尺寸 {actual[0]}×{actual[1]} 与内参尺寸 "
                f"{self.image_size[0]}×{self.image_size[1]} 不一致"
            )
        try:
            return cv2.remap(
                image,
                self.map1,
                self.map2,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0) if image.ndim == 3 else 0,
            )
        except cv2.error as error:
            raise UndistortError(f"去畸变重映射失败：{error}") from error


def undistort_image(image: np.ndarray, intrinsics: CameraIntrinsics) -> np.ndarray:
    """便捷函数：按给定内参对单帧执行去畸变。"""
    return Undistorter.from_intrinsics(intrinsics).apply(image)


__all__ = ["Undistorter", "UndistortError", "undistort_image"]
