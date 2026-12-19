"""相机内参加载、校验与几何档案 ID。"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from core.config import load_yaml_mapping


class CameraCalibrationError(ValueError):
    """相机内参配置无效或几何档案不一致。"""


@dataclass
class CameraIntrinsics:
    """已经校验的相机内参模型。"""

    valid: bool
    image_size: tuple[int, int] | None = None
    K: np.ndarray | None = None
    D: np.ndarray | None = None
    K_new: np.ndarray | None = None
    geometry_id: str | None = None
    physical_validation_confirmed: bool = False
    distortion_model: str = "opencv_pinhole_5"
    simulated: bool = False
    rms_px: float | None = None
    source_path: str | None = None

    @property
    def width(self) -> int:
        if self.image_size is None:
            raise CameraCalibrationError("内参未提供 image_size")
        return self.image_size[0]

    @property
    def height(self) -> int:
        if self.image_size is None:
            raise CameraCalibrationError("内参未提供 image_size")
        return self.image_size[1]


def compute_geometry_id(profile: Mapping[str, Any]) -> str:
    """对几何参数规范化 JSON 后计算稳定 SHA-256。"""
    payload = json.dumps(
        dict(profile),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_matrix(value: Any, name: str) -> np.ndarray:
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise CameraCalibrationError(f"{name} 必须是数值矩阵") from error
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise CameraCalibrationError(f"{name} 必须是有限 3×3 矩阵")
    return matrix.copy()


def _validate_distortion(value: Any) -> np.ndarray:
    try:
        distortion = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as error:
        raise CameraCalibrationError("D 必须是数值列表") from error
    if distortion.size != 5 or not np.isfinite(distortion).all():
        raise CameraCalibrationError(
            "D 必须是有限的 OpenCV 五参数 [k1, k2, p1, p2, k3]"
        )
    return distortion.copy()


def _validate_image_size(value: Any) -> tuple[int, int]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(
            isinstance(item, bool) or not isinstance(item, int) or item <= 0
            for item in value
        )
    ):
        raise CameraCalibrationError("image_size 必须是 [宽, 高] 两个正整数")
    return int(value[0]), int(value[1])


def parse_intrinsics_mapping(
    values: Mapping[str, Any],
    *,
    require_valid: bool = True,
    source_path: str | Path | None = None,
) -> CameraIntrinsics:
    """解析并校验 ``camera_intrinsics.yaml`` 映射。"""
    if not isinstance(values, Mapping):
        raise CameraCalibrationError("内参配置顶层必须是映射")
    valid = values.get("valid") is True
    image_size_raw = values.get("image_size")
    image_size: tuple[int, int] | None = None
    if image_size_raw is not None:
        image_size = _validate_image_size(image_size_raw)

    distortion_model = str(values.get("distortion_model") or "opencv_pinhole_5")
    simulated = bool(values.get("simulated", False))
    physical = bool(values.get("physical_validation_confirmed", False))
    geometry_id = values.get("geometry_id")
    if geometry_id is not None:
        geometry_id = str(geometry_id)
        if not geometry_id.strip():
            geometry_id = None
    rms_raw = values.get("rms_px")
    rms_px = None
    if rms_raw is not None:
        try:
            rms_px = float(rms_raw)
        except (TypeError, ValueError) as error:
            raise CameraCalibrationError("rms_px 必须是数值或空") from error
        if not math.isfinite(rms_px) or rms_px < 0.0:
            raise CameraCalibrationError("rms_px 必须是非负有限数")

    if not valid:
        if require_valid:
            raise CameraCalibrationError("内参文件 valid 未设为 true，请先完成标定")
        return CameraIntrinsics(
            valid=False,
            image_size=image_size,
            geometry_id=geometry_id,
            physical_validation_confirmed=physical,
            distortion_model=distortion_model,
            simulated=simulated,
            rms_px=rms_px,
            source_path=None if source_path is None else str(source_path),
        )

    if distortion_model != "opencv_pinhole_5":
        raise CameraCalibrationError(
            f"不支持的畸变模型：{distortion_model}；当前仅支持 opencv_pinhole_5"
        )
    if image_size is None:
        raise CameraCalibrationError("有效的内参必须提供 image_size")
    if not geometry_id:
        raise CameraCalibrationError("有效的内参必须提供 geometry_id")
    matrix = _validate_matrix(values.get("K"), "K")
    distortion = _validate_distortion(values.get("D"))
    new_matrix = _validate_matrix(
        values.get("K_new") if values.get("K_new") is not None else values.get("K"),
        "K_new",
    )
    return CameraIntrinsics(
        valid=True,
        image_size=image_size,
        K=matrix,
        D=distortion,
        K_new=new_matrix,
        geometry_id=geometry_id,
        physical_validation_confirmed=physical,
        distortion_model=distortion_model,
        simulated=simulated,
        rms_px=rms_px,
        source_path=None if source_path is None else str(source_path),
    )


def load_intrinsics(
    path: str | Path,
    *,
    root: str | Path | None = None,
    require_valid: bool = True,
) -> CameraIntrinsics:
    values, resolved = load_yaml_mapping(path, root=root, label="相机内参")
    return parse_intrinsics_mapping(
        values,
        require_valid=require_valid,
        source_path=resolved,
    )


__all__ = [
    "CameraCalibrationError",
    "CameraIntrinsics",
    "compute_geometry_id",
    "load_intrinsics",
    "parse_intrinsics_mapping",
]
