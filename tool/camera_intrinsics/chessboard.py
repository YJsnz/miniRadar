"""棋盘格角点提取和内参解算。"""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import math

import cv2
import numpy as np


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def detect_corners(image: np.ndarray, columns: int, rows: int) -> np.ndarray | None:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, (columns, rows), flags)
    if not found and hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(
            gray, (columns, rows), cv2.CALIB_CB_NORMALIZE_IMAGE
        )
    if not found:
        return None
    return cv2.cornerSubPix(
        gray, corners, (5, 5), (-1, -1),
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001),
    ).astype(np.float32)


def calibrate_images(
    image_paths: list[Path], columns: int, rows: int, square_size_mm: float
) -> dict:
    if columns < 3 or rows < 3 or square_size_mm <= 0:
        raise ValueError("棋盘格内角点至少为 3×3，方格边长必须大于 0")
    if len(image_paths) < 3:
        raise ValueError("至少需要 3 张成功检测到棋盘格的图片；建议采集 20 张以上")

    object_grid = np.zeros((rows * columns, 3), np.float32)
    object_grid[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * square_size_mm
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    accepted: list[Path] = []
    rejected: list[dict[str, str]] = []
    image_size: tuple[int, int] | None = None
    for path in image_paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            rejected.append({"file": str(path), "reason": "图片无法读取"})
            continue
        current_size = (image.shape[1], image.shape[0])
        if image_size is None:
            image_size = current_size
        if current_size != image_size:
            rejected.append({"file": str(path), "reason": "图片分辨率不一致"})
            continue
        corners = detect_corners(image, columns, rows)
        if corners is None:
            rejected.append({"file": str(path), "reason": "未检测到完整棋盘格"})
            continue
        object_points.append(object_grid.copy())
        image_points.append(corners)
        accepted.append(path)

    if len(accepted) < 3 or image_size is None:
        raise ValueError(f"可用于标定的图片只有 {len(accepted)} 张；至少需要 3 张")
    rms, matrix, distortion, rotations, translations = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None
    )
    if not math.isfinite(float(rms)) or not np.isfinite(matrix).all() or not np.isfinite(distortion).all():
        raise ValueError("OpenCV 返回了无效的内参结果")

    per_image = []
    squared_error_sum = 0.0
    point_count = 0
    for path, obj, measured, rotation, translation in zip(
        accepted, object_points, image_points, rotations, translations
    ):
        projected, _ = cv2.projectPoints(obj, rotation, translation, matrix, distortion)
        delta = projected.reshape(-1, 2) - measured.reshape(-1, 2)
        view_rms = float(np.sqrt(np.mean(np.sum(delta * delta, axis=1))))
        squared_error_sum += float(np.sum(delta * delta))
        point_count += len(delta)
        per_image.append({"file": path.name, "rms_px": view_rms, "corners": len(delta)})

    payload = {
        "schema": "miniradar.camera_intrinsics.v1",
        "valid": True,
        "physical_validation_confirmed": False,
        "distortion_model": "opencv_pinhole_5",
        "image_size": list(image_size),
        "board": {
            "inner_corners": [columns, rows],
            "square_size_mm": float(square_size_mm),
        },
        "K": matrix.tolist(),
        "D": distortion.reshape(-1).tolist(),
        "K_new": matrix.tolist(),
        "rms_px": float(rms),
        "reprojection_rms_px": float(np.sqrt(squared_error_sum / point_count)),
        "accepted_images": per_image,
        "rejected_images": rejected,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    payload["geometry_id"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


def collect_images(directory: str | Path) -> list[Path]:
    path = Path(directory).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"图片目录不存在：{path}")
    return sorted(item for item in path.iterdir() if item.suffix.lower() in IMAGE_SUFFIXES)
