from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from camera import (
    SYNTHETIC_GEOMETRY_ID,
    SyntheticCamera,
    SyntheticVehicle,
)
from camera.base import CameraError
from core.config import load_synthetic_config


def _digest(image: np.ndarray) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()


def test_synthetic_camera_is_bitwise_deterministic() -> None:
    first = SyntheticCamera()
    second = SyntheticCamera()
    with first, second:
        first_images = [first.read() for _ in range(6)]
        second_images = [second.read() for _ in range(6)]

    assert all(image.shape == (720, 1280, 3) for image in first_images)
    assert all(image.dtype == np.uint8 for image in first_images)
    assert [_digest(image) for image in first_images] == [
        _digest(image) for image in second_images
    ]
    assert _digest(first_images[0]) != _digest(first_images[1])
    assert first_images[0].flags.writeable


def test_synthetic_camera_metadata_and_sequential_timestamps() -> None:
    camera = SyntheticCamera(width=640, height=360, fps=20.0, seed=7)
    with pytest.raises(CameraError, match="尚未打开"):
        camera.read()

    with camera:
        frame0 = camera.read()
        assert camera.last_timestamp_s == 0.0
        frame1 = camera.read()
        assert camera.last_timestamp_s == pytest.approx(0.05)
        metadata = camera.get_metadata()

    assert frame0.shape == (360, 640, 3)
    assert frame1.shape == frame0.shape
    assert metadata["simulated"] is True
    assert metadata["image_size"] == [640, 360]
    assert metadata["seed"] == 7
    assert metadata["geometry_id"] == camera.geometry_id
    assert metadata["geometry_id"] != SYNTHETIC_GEOMETRY_ID


def test_default_geometry_id_matches_synthetic_config() -> None:
    config = load_synthetic_config()
    camera = SyntheticCamera(
        width=config.camera.width,
        height=config.camera.height,
        fps=config.camera.fps,
        seed=config.camera.seed,
        vehicles=[
            SyntheticVehicle(
                target.ground_truth_id,
                target.robot_id,
                target.start_xy_m,
                target.velocity_mps,
            )
            for target in config.detection.targets
        ],
    )
    assert camera.geometry_id == config.intrinsics.geometry_id
    assert json.loads(json.dumps(camera.get_metadata()))["simulated"] is True
