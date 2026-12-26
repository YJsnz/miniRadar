from __future__ import annotations

import unittest

import numpy as np

from detector.roi import clip_bbox, make_vehicle_roi
from localization.calibration import (
    CameraCalibrationError,
    load_intrinsics,
    parse_intrinsics_mapping,
)
from localization.coordinate import (
    MapCoordinateTransformer,
    map_pixel_to_world,
    world_to_map_pixel,
)
from localization.ground_point import GroundPointError, extract_ground_point
from localization.perspective import (
    FOUR_POINT_CALIBRATION_METHOD,
    Homography,
    HomographyError,
    build_field_four_point_homography,
    fit_homography,
    inverse_homography,
    project_points,
    project_world_to_image,
    validate_homography_matrix,
)
from localization.undistort import Undistorter, UndistortError


class LocalizationTests(unittest.TestCase):
    def test_roi_letterbox_round_trip(self) -> None:
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        roi = make_vehicle_roi(image, (100, 200, 300, 400), (640, 640))
        local_box = (64, 96, 192, 224)
        restored = roi.restore_box(local_box)
        np.testing.assert_allclose(restored, (120, 230, 160, 270), atol=1e-6)

    def test_roi_boundary_clipping(self) -> None:
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        clipped = clip_bbox((-20, 10, 30, 120), 100, 100)
        self.assertEqual(clipped, (0.0, 10.0, 30.0, 100.0))
        with self.assertRaises(ValueError):
            clip_bbox((120, 10, 130, 30), 100, 100)
        roi = make_vehicle_roi(image, (-20, 10, 30, 120), (64, 64))
        restored = roi.restore_box((-10, -10, 1000, 1000))
        self.assertGreaterEqual(restored[0], 0.0)
        self.assertLessEqual(restored[2], 100.0)

    def test_intrinsics_parse_and_undistort_map_sizes(self) -> None:
        intrinsics = load_intrinsics(
            "config/synthetic_camera_intrinsics.yaml", require_valid=True
        )
        self.assertTrue(intrinsics.valid)
        self.assertTrue(intrinsics.simulated)
        self.assertEqual(intrinsics.image_size, (1280, 720))
        undistorter = Undistorter.from_intrinsics(intrinsics)
        self.assertEqual(undistorter.map1.shape, (720, 1280, 2))
        self.assertEqual(undistorter.map2.shape, (720, 1280))
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        corrected = undistorter.apply(image)
        self.assertEqual(corrected.shape, image.shape)
        with self.assertRaises(UndistortError):
            undistorter.apply(np.zeros((100, 100, 3), dtype=np.uint8))

    def test_invalid_intrinsics_rejected(self) -> None:
        with self.assertRaises(CameraCalibrationError):
            parse_intrinsics_mapping({"valid": False}, require_valid=True)
        with self.assertRaises(CameraCalibrationError):
            parse_intrinsics_mapping(
                {
                    "valid": True,
                    "image_size": [10, 10],
                    "geometry_id": "x",
                    "K": [[1, 0], [0, 1]],
                    "D": [0, 0, 0, 0, 0],
                    "K_new": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                }
            )

    def test_homography_forward_inverse_roundtrip(self) -> None:
        matrix = np.array(
            [[2.0, 0.1, 1.0], [0.0, 2.0, 3.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        image_points = [[0.0, 0.0], [100.0, 20.0], [50.0, 80.0]]
        world = project_points(matrix, image_points)
        back = project_world_to_image(matrix, world)
        np.testing.assert_allclose(back, image_points, atol=1e-8)
        np.testing.assert_allclose(
            inverse_homography(inverse_homography(matrix)),
            matrix,
            rtol=1e-10,
            atol=1e-10,
        )

    def test_fit_homography_and_degenerate_points(self) -> None:
        matrix = np.array(
            [[3.0, 0.0, 4.0], [0.0, -2.0, 4.0], [0.0, 0.0, 1.0]]
        )
        image_points = np.array(
            [[0.0, 0.0], [100.0, 0.0], [0.0, 100.0], [100.0, 100.0]]
        )
        world_points = project_points(matrix, image_points)
        correspondences = [
            {"image_px": image_points[i].tolist(), "world_xy_m": world_points[i].tolist()}
            for i in range(4)
        ]
        fitted, inliers = fit_homography(correspondences)
        self.assertEqual(len(inliers), 4)
        projected = project_points(fitted, image_points)
        np.testing.assert_allclose(projected, world_points, atol=1e-7)

        collinear = [[0, 0], [10, 10], [20, 20], [30, 30]]
        with self.assertRaises(HomographyError):
            fit_homography(
                [
                    {"image_px": p, "world_xy_m": [p[0] / 10, p[1] / 10]}
                    for p in collinear
                ]
            )
        with self.assertRaises(HomographyError):
            validate_homography_matrix(np.array([[1, 0, 0], [2, 0, 0], [0, 0, 1]]))
        with self.assertRaises(HomographyError):
            fit_homography(correspondences[:3])

    def test_homography_zero_denominator_rejected(self) -> None:
        matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
        with self.assertRaises(HomographyError):
            project_points(matrix, [[1.0, 0.0]])

    def test_homography_geometry_mismatch_rejected(self) -> None:
        intrinsics = load_intrinsics("config/synthetic_camera_intrinsics.yaml")
        homography = Homography.from_mapping(
            {
                "valid": True,
                "validation_confirmed": True,
                "simulated": True,
                "geometry_id": "different-id",
                "image_size": [1280, 720],
                "map_size": [8.0, 8.0],
                "H": np.eye(3).tolist(),
            }
        )
        with self.assertRaises(HomographyError):
            homography.check_intrinsics(intrinsics)

    def test_field_four_point_homography_is_explicit_and_usable(self) -> None:
        intrinsics = load_intrinsics("config/camera_intrinsics.yaml")
        correspondences = [
            {"image_px": [100.0, 100.0], "world_xy_m": [0.5, 0.5]},
            {"image_px": [1180.0, 100.0], "world_xy_m": [7.5, 0.5]},
            {"image_px": [1180.0, 900.0], "world_xy_m": [7.5, 7.5]},
            {"image_px": [100.0, 900.0], "world_xy_m": [0.5, 7.5]},
        ]
        homography, mapping = build_field_four_point_homography(
            correspondences,
            geometry_id=intrinsics.geometry_id or "",
            image_size=intrinsics.image_size or (1280, 1024),
            map_size=(8.0, 8.0),
        )
        self.assertTrue(homography.valid)
        self.assertFalse(homography.validation_confirmed)
        self.assertEqual(
            homography.calibration_method,
            FOUR_POINT_CALIBRATION_METHOD,
        )
        homography.check_intrinsics(intrinsics)
        self.assertEqual(len(mapping["correspondences"]), 4)
        self.assertLess(mapping["fit_residual_max_m"], 1e-6)
        world_x, world_y = homography.project_image_to_world((640.0, 500.0))
        self.assertTrue(0.0 < world_x < 8.0)
        self.assertTrue(0.0 < world_y < 8.0)

        with self.assertRaises(HomographyError):
            Homography.from_mapping(
                {
                    "valid": True,
                    "validation_confirmed": False,
                    "geometry_id": intrinsics.geometry_id,
                    "image_size": [1280, 1024],
                    "map_size": [8.0, 8.0],
                    "H": homography.matrix.tolist(),
                },
                require_valid=True,
            )

    def test_field_four_point_homography_rejects_degenerate_or_out_of_bounds(self) -> None:
        intrinsics = load_intrinsics("config/camera_intrinsics.yaml")
        args = {
            "geometry_id": intrinsics.geometry_id or "",
            "image_size": (1280, 1024),
            "map_size": (8.0, 8.0),
        }
        collinear = [
            {"image_px": [100.0, 100.0], "world_xy_m": [1.0, 1.0]},
            {"image_px": [400.0, 100.0], "world_xy_m": [2.0, 2.0]},
            {"image_px": [700.0, 100.0], "world_xy_m": [3.0, 3.0]},
            {"image_px": [900.0, 500.0], "world_xy_m": [5.0, 5.0]},
        ]
        with self.assertRaises(HomographyError):
            build_field_four_point_homography(collinear, **args)
        with self.assertRaises(HomographyError):
            build_field_four_point_homography(collinear[:3], **args)
        outside = [
            {"image_px": [100.0, 100.0], "world_xy_m": [-0.1, 0.5]},
            {"image_px": [1180.0, 100.0], "world_xy_m": [7.5, 0.5]},
            {"image_px": [1180.0, 900.0], "world_xy_m": [7.5, 7.5]},
            {"image_px": [100.0, 900.0], "world_xy_m": [0.5, 7.5]},
        ]
        with self.assertRaises(HomographyError):
            build_field_four_point_homography(outside, **args)

    def test_synthetic_homography_mapping_and_validation(self) -> None:
        intrinsics = load_intrinsics("config/synthetic_camera_intrinsics.yaml")
        from pathlib import Path
        from localization.perspective import load_homography

        homography = load_homography("config/synthetic_homography.yaml")
        homography.check_intrinsics(intrinsics)
        self.assertEqual(homography.project_image_to_world((0, 0)), (0.0, 8.0))
        self.assertEqual(homography.project_image_to_world((1280, 720)), (8.0, 0.0))
        self.assertAlmostEqual(
            homography.project_image_to_world((640, 360))[0], 4.0, places=8
        )
        self.assertAlmostEqual(
            homography.project_image_to_world((640, 360))[1], 4.0, places=8
        )
        results = homography.validate_points(homography.validation_points)
        self.assertTrue(all(item["error_m"] < 1e-8 for item in results))
        self.assertTrue(all(item["inside_map"] for item in results))

    def test_ground_point_default_and_offset(self) -> None:
        self.assertEqual(extract_ground_point((10, 20, 30, 40)), (20.0, 40.0))
        self.assertEqual(
            extract_ground_point((10, 20, 30, 40), offset_px=(1.5, -2.0)),
            (21.5, 38.0),
        )
        with self.assertRaises(GroundPointError):
            extract_ground_point((30, 40, 10, 20))

    def test_map_axes_and_roundtrip(self) -> None:
        width_px, height_px = 801, 801
        self.assertEqual(
            world_to_map_pixel((0.0, 0.0), width_px, height_px, 8.0, 8.0),
            (0.0, 800.0),
        )
        self.assertEqual(
            world_to_map_pixel((8.0, 8.0), width_px, height_px, 8.0, 8.0),
            (800.0, 0.0),
        )
        transformer = MapCoordinateTransformer(8.0, 8.0, width_px, height_px)
        for point in ((0.0, 0.0), (1.25, 7.5), (8.0, 0.5), (4.0, 4.0)):
            pixel = transformer.world_to_pixel(point)
            back = transformer.pixel_to_world(pixel)
            np.testing.assert_allclose(back, point, atol=1e-9)
        self.assertTrue(transformer.in_field((0.0, 8.0)))
        self.assertFalse(transformer.in_field((8.1, 8.0)))
        self.assertEqual(
            map_pixel_to_world((0, 800), width_px, height_px, 8.0, 8.0),
            (0.0, 0.0),
        )


if __name__ == "__main__":
    unittest.main()
