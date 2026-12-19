from __future__ import annotations

import unittest

import numpy as np

from core.config import (
    CameraConfig,
    ConfigError,
    MapConfig,
    SystemConfig,
    load_config_bundle,
)
from core.types import (
    ArmorDetection,
    FramePacket,
    TargetState,
    TrackState,
    VehicleDetection,
    WorldMeasurement,
)
from localization.calibration import compute_geometry_id


class ConfigAndTypesTests(unittest.TestCase):
    def test_config_bundle_loads_and_has_version(self) -> None:
        bundle = load_config_bundle()
        self.assertEqual(bundle.system.source, "synthetic")
        self.assertEqual(bundle.map.width_m, 8.0)
        self.assertEqual(bundle.map.height_m, 8.0)
        self.assertIsNotNone(bundle.simulation_camera_intrinsics_path)
        self.assertIsNotNone(bundle.simulation_homography_path)
        self.assertEqual(len(bundle.config_version), 64)

    def test_unknown_system_field_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            SystemConfig.from_mapping(
                {
                    "source": "synthetic",
                    "configs": {
                        "camera": "c",
                        "detector": "d",
                        "map": "m",
                        "camera_intrinsics": "i",
                        "homography": "h",
                        "tracker": "t",
                        "kalman": "k",
                    },
                    "unknown_field": 1,
                }
            )

    def test_invalid_camera_exposure_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            CameraConfig.from_mapping(
                {
                    "source": "mindvision",
                    "mindvision": {"exposure_us": 1},
                }
            )

    def test_map_config_axes_and_schema(self) -> None:
        config = MapConfig.from_mapping(
            {
                "image": "assets/maps/field.png",
                "width_m": 8.0,
                "height_m": 8.0,
                "pixels_per_meter": 100,
                "origin": "bottom_left",
                "x_axis": "right",
                "y_axis": "up",
            }
        )
        self.assertEqual(config.grid_cells, (8, 8))
        with self.assertRaises(ConfigError):
            MapConfig.from_mapping(
                {
                    "width_m": 8.0,
                    "height_m": 8.0,
                    "origin": "top_left",
                }
            )

    def test_geometry_id_is_order_independent(self) -> None:
        first = {"K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "lens": "a"}
        second = {"lens": "a", "K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
        changed = {"lens": "b", "K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
        self.assertEqual(compute_geometry_id(first), compute_geometry_id(second))
        self.assertNotEqual(compute_geometry_id(first), compute_geometry_id(changed))

    def test_dataclass_validation(self) -> None:
        image = np.zeros((10, 12, 3), dtype=np.uint8)
        packet = FramePacket(0, 0.0, image, "test", "gid")
        self.assertEqual(packet.image.shape, (10, 12, 3))
        with self.assertRaises(ValueError):
            FramePacket(-1, 0.0, image, "test")
        with self.assertRaises(ValueError):
            VehicleDetection(bbox_xyxy=(10, 0, 5, 5), confidence=0.9)

        armor = ArmorDetection(bbox_xyxy=(1, 1, 2, 2), confidence=0.8, robot_id="R3")
        vehicle = VehicleDetection(
            bbox_xyxy=(0, 0, 10, 10),
            confidence=0.9,
            armor_candidates=[armor],
        )
        self.assertEqual(vehicle.ground_point_uv, (5.0, 10.0))
        track = TrackState(
            track_id=1,
            bbox_xyxy=vehicle.bbox_xyxy,
            robot_id="R3",
            matched_this_frame=True,
            age=1,
            missed_time_s=0.0,
        )
        self.assertTrue(track.matched_this_frame)
        measurement = WorldMeasurement(
            track_id=1,
            timestamp_s=0.0,
            ground_uv=(5.0, 10.0),
            xy_m=(1.0, 2.0),
            valid=True,
        )
        self.assertTrue(measurement.valid)
        target = TargetState(
            track_id=1,
            robot_id="R3",
            bbox_xyxy=(0, 0, 10, 10),
            raw_xy_m=(1.0, 2.0),
            xy_m=(1.0, 2.0),
            velocity_mps=(0.0, 0.0),
            covariance=np.eye(4),
            timestamp_s=0.0,
            is_predicted=False,
            lifecycle="confirmed",
        )
        self.assertEqual(target.xy_m, (1.0, 2.0))


if __name__ == "__main__":
    unittest.main()
