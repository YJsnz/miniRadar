from __future__ import annotations

import numpy as np
import pytest

from core.types import (
    ArmorDetection,
    FramePacket,
    TargetState,
    TrackState,
    VehicleDetection,
    WorldMeasurement,
)


def test_frame_packet_validates_bgr_uint8_shape() -> None:
    image = np.zeros((12, 20, 3), dtype=np.uint8)
    packet = FramePacket(0, 0.0, image, "synthetic", "geometry-1")
    assert packet.image_size == (20, 12)

    with pytest.raises(ValueError, match="H×W×3"):
        FramePacket(0, 0.0, np.zeros((12, 20), dtype=np.uint8), "src", "g")
    with pytest.raises(ValueError, match="uint8"):
        FramePacket(0, 0.0, np.zeros((12, 20, 3), dtype=np.float32), "src", "g")
    with pytest.raises(ValueError, match="frame_id"):
        FramePacket(-1, 0.0, image, "src", "g")
    with pytest.raises(ValueError, match="timestamp"):
        FramePacket(0, -1.0, image, "src", "g")


def test_detection_types_keep_track_and_robot_identity_separate() -> None:
    armor = ArmorDetection((20, 20, 40, 40), "R3", 0.91)
    vehicle = VehicleDetection((10, 10, 60, 80), 0.95, [armor])
    track = TrackState(7, vehicle.bbox_xyxy, armor.robot_id, True, 4, 0.0)

    assert track.track_id == 7
    assert track.robot_id == "R3"
    with pytest.raises(ValueError, match="x2 > x1"):
        VehicleDetection((50, 10, 50, 80), 0.9)
    with pytest.raises(ValueError, match="confidence"):
        ArmorDetection((1, 2, 3, 4), "R3", 1.1)


def test_world_measurement_rejects_valid_without_coordinate() -> None:
    missing = WorldMeasurement(1, 0.2, (100.0, 200.0), None, False, "outside")
    assert missing.xy_m is None
    valid = WorldMeasurement(1, 0.2, (100.0, 200.0), (1.5, 2.5), True)
    assert valid.xy_m == (1.5, 2.5)
    with pytest.raises(ValueError, match="xy_m"):
        WorldMeasurement(1, 0.2, (100.0, 200.0), None, True)


def test_target_state_validates_covariance_and_nullable_raw_measurement() -> None:
    covariance = np.eye(4, dtype=np.float64)
    target = TargetState(
        track_id=1,
        robot_id=None,
        bbox_xyxy=(1, 2, 10, 20),
        raw_xy_m=None,
        xy_m=(2.0, 3.0),
        velocity_mps=(0.5, 0.0),
        covariance=covariance,
        timestamp_s=0.1,
        is_predicted=True,
        lifecycle="confirmed",
    )
    assert target.raw_xy_m is None
    assert target.covariance is not covariance
    assert target.covariance.shape == (4, 4)

    with pytest.raises(ValueError, match="4×4"):
        TargetState(
            1, None, (1, 2, 3, 4), None, None, None, np.eye(2),
            0.0, False, "tentative",
        )
    with pytest.raises(ValueError, match="lifecycle"):
        TargetState(
            1, None, (1, 2, 3, 4), None, None, None, None,
            0.0, False, "unknown",
        )
