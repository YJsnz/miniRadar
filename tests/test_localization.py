from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from core.config import load_application_config, load_synthetic_config
from localization import (
    CalibrationBundle,
    CalibrationError,
    GeometryMismatchError,
    HomographyCalibration,
    HomographyError,
    IntrinsicsCalibration,
    OutOfBoundsError,
    ProjectionError,
    Undistorter,
    WorldBounds,
    WorldLocator,
    bottom_center,
    fit_homography,
    map_pixel_to_world,
    pixel_to_world,
    pixels_to_world,
    validate_homography_matrix,
    validate_mapping,
    validation_statistics,
    world_to_map_pixel,
    world_to_pixel,
)


def _synthetic() -> tuple[CalibrationBundle, WorldLocator]:
    synthetic = load_synthetic_config()
    app = load_application_config()
    bundle = CalibrationBundle.from_configs(
        synthetic.intrinsics,
        synthetic.homography,
        expected_image_size=(1280, 720),
        expected_map_size=(8.0, 8.0),
    )
    locator = WorldLocator.from_configs(
        synthetic.homography,
        app.map,
        expected_image_size=(1280, 720),
    )
    return bundle, locator


def test_calibration_bundle_rejects_geometry_and_resolution_mismatch() -> None:
    synthetic = load_synthetic_config()
    bundle = CalibrationBundle.from_configs(
        synthetic.intrinsics,
        synthetic.homography,
        expected_image_size=(1280, 720),
    )
    assert bundle.intrinsics.geometry_id == bundle.homography.geometry_id
    assert not bundle.intrinsics.K.flags.writeable
    assert not bundle.homography.H.flags.writeable

    mismatched = dataclasses.replace(
        synthetic.homography, geometry_id="wrong-geometry"
    )
    with pytest.raises(GeometryMismatchError, match="geometry_id"):
        CalibrationBundle.from_configs(synthetic.intrinsics, mismatched)
    with pytest.raises(GeometryMismatchError, match="图像尺寸"):
        CalibrationBundle.from_configs(
            synthetic.intrinsics,
            synthetic.homography,
            expected_image_size=(640, 480),
        )


def test_undistorter_checks_resolution_and_builds_full_image_maps() -> None:
    bundle, _ = _synthetic()
    processor = Undistorter(bundle.intrinsics)
    assert processor.maps[0].shape[:2] == (720, 1280)
    assert processor.maps[1].shape[:2] == (720, 1280)

    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    image[:, :, 1] = 17
    corrected = processor.apply(image)
    assert corrected.shape == image.shape
    assert corrected.dtype == np.uint8
    assert np.array_equal(corrected, image)  # synthetic D 全为 0

    with pytest.raises(GeometryMismatchError, match="运行图像尺寸"):
        processor.apply(np.zeros((480, 640, 3), dtype=np.uint8))

    real_default = load_application_config().intrinsics
    with pytest.raises(CalibrationError, match="valid=true"):
        IntrinsicsCalibration.from_config(real_default)


def test_known_homography_forward_inverse_and_validation() -> None:
    synthetic = load_synthetic_config()
    homography = synthetic.homography.H
    corners = [[300.0, 650.0], [980.0, 650.0], [850.0, 100.0], [430.0, 100.0]]
    expected = np.asarray([[0, 0], [8, 0], [8, 8], [0, 8]], dtype=np.float64)

    world = pixels_to_world(homography, corners)
    assert np.allclose(world, expected, atol=1e-10)
    assert np.allclose(
        pixels_to_world(np.asarray(homography) * 1e-12, corners),
        world,
        atol=1e-10,
    )
    pixels = np.asarray(
        [world_to_pixel(homography, row) for row in expected],
        dtype=np.float64,
    )
    assert np.allclose(pixels, corners, atol=1e-8)

    points = [
        {"image_px": [403.314917, 546.685083], "world_xy_m": [1.0, 1.0]},
        {"image_px": [860.824742, 457.216495], "world_xy_m": [7.0, 2.0]},
    ]
    results = validate_mapping(homography, points, map_size=(8.0, 8.0))
    mean_error, max_error = validation_statistics(results)
    assert mean_error is not None and mean_error < 1e-5
    assert max_error is not None and max_error < 1e-5
    assert all(item["inside_map"] for item in results)


def test_invalid_h_degenerate_correspondences_and_zero_denominator() -> None:
    with pytest.raises(HomographyError, match="3×3"):
        validate_homography_matrix(np.eye(2))
    singular = np.ones((3, 3), dtype=np.float64)
    with pytest.raises(HomographyError, match="秩"):
        validate_homography_matrix(singular)
    with pytest.raises(HomographyError, match="NaN"):
        validate_homography_matrix(np.eye(3) * np.nan)

    collinear = [
        {"image_px": [0, 0], "world_xy_m": [0, 0]},
        {"image_px": [10, 10], "world_xy_m": [1, 1]},
        {"image_px": [20, 20], "world_xy_m": [2, 2]},
        {"image_px": [30, 30], "world_xy_m": [3, 3]},
    ]
    with pytest.raises(HomographyError, match="共线"):
        fit_homography(collinear)
    duplicate = [
        {"image_px": [0, 0], "world_xy_m": [0, 0]},
        {"image_px": [0, 0], "world_xy_m": [1, 1]},
        {"image_px": [100, 0], "world_xy_m": [2, 0]},
        {"image_px": [0, 100], "world_xy_m": [0, 2]},
    ]
    with pytest.raises(HomographyError, match="互不相同"):
        fit_homography(duplicate)

    near_zero_denominator = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1e-14]],
        dtype=np.float64,
    )
    with pytest.raises(ProjectionError, match="分母接近零"):
        pixel_to_world(near_zero_denominator, (0.0, 0.0))
    with pytest.raises(ProjectionError, match="有限数值"):
        pixel_to_world(np.eye(3), (float("nan"), 0.0))


def test_fit_homography_with_ransac_rejects_outlier() -> None:
    synthetic = load_synthetic_config()
    true_h = synthetic.homography.H
    world = np.asarray(
        [[0, 0], [8, 0], [8, 8], [0, 8], [2, 2], [6, 2], [6, 6], [2, 6], [4, 4]],
        dtype=np.float64,
    )
    pixels = np.asarray(
        [world_to_pixel(true_h, row) for row in world],
        dtype=np.float64,
    )
    correspondences = [
        {"image_px": pixel.tolist(), "world_xy_m": point.tolist()}
        for pixel, point in zip(pixels, world)
    ]
    correspondences[0]["world_xy_m"] = [0.8, 0.8]  # 一个明显异常测量

    fitted, inliers = fit_homography(correspondences, ransac_threshold_m=0.02)
    assert len(inliers) == 8
    assert np.allclose(
        pixels_to_world(fitted, pixels[1:]),
        world[1:],
        atol=1e-6,
    )


def test_ground_point_bottom_center_offset_and_validation() -> None:
    assert bottom_center((100, 200, 300, 400)) == (200.0, 400.0)
    assert bottom_center([10, 20, 30, 60], offset_px=(2.5, -1.0)) == (
        22.5,
        59.0,
    )
    with pytest.raises(CalibrationError, match="x2 > x1"):
        bottom_center((10, 20, 10, 60))
    with pytest.raises(CalibrationError, match="有限数值"):
        bottom_center((0, 0, float("inf"), 10))


def test_world_bounds_and_map_axes() -> None:
    bounds = WorldBounds(8.0, 8.0)
    assert bounds.contains((0.0, 0.0))
    assert bounds.contains((8.0, 8.0))
    assert bounds.contains((-1e-12, 8.0 + 1e-12))
    assert not bounds.contains((-1e-6, 2.0))
    assert bounds.contains((0.1, 7.9), margin_m=0.1)
    with pytest.raises(OutOfBoundsError):
        bounds.require((8.01, 4.0))

    image_width, image_height = 801, 801
    assert world_to_map_pixel((0, 0), image_width, image_height, 8, 8) == (
        0.0,
        800.0,
    )
    assert world_to_map_pixel((8, 8), image_width, image_height, 8, 8) == (
        800.0,
        0.0,
    )
    world = map_pixel_to_world(
        world_to_map_pixel((3.25, 6.5), image_width, image_height, 8, 8),
        image_width,
        image_height,
        8,
        8,
    )
    assert world == pytest.approx((3.25, 6.5))


def test_world_locator_bbox_measurement_and_rejection() -> None:
    _, locator = _synthetic()
    bbox = (260.0, 600.0, 340.0, 650.0)  # 底边中心为 (300, 650) px
    located = locator.locate_bbox(bbox)
    assert located.valid is True
    assert located.ground_uv == (300.0, 650.0)
    assert located.xy_m == pytest.approx((0.0, 0.0), abs=1e-10)

    measurement = locator.to_world_measurement(
        track_id=7, timestamp_s=1.25, bbox_xyxy=bbox
    )
    assert measurement.valid is True
    assert measurement.track_id == 7
    assert measurement.xy_m == pytest.approx((0.0, 0.0), abs=1e-10)

    outside = locator.locate_ground_point((1279.0, 719.0))
    assert outside.valid is False
    assert outside.reject_reason is not None and "超出 X=" in outside.reject_reason
    with pytest.raises(OutOfBoundsError):
        locator.pixel_to_world((1279.0, 719.0))
    assert locator.pixel_to_world((1279.0, 719.0), check_bounds=False) == (
        pytest.approx(11.173546971475227),
        pytest.approx(-0.5915191100678678),
    )

    near_singular = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1e-14]],
        dtype=np.float64,
    )
    invalid_locator = WorldLocator(
        HomographyCalibration(
            H=near_singular,
            image_size=(10, 10),
            geometry_id="singular-at-origin",
            map_size=(8.0, 8.0),
        ),
        WorldBounds(8.0, 8.0),
    )
    rejected = invalid_locator.locate_ground_point((0.0, 0.0))
    assert rejected.valid is False
    assert rejected.xy_m is None
    assert "分母接近零" in (rejected.reject_reason or "")


def test_tools_reexport_localization_algorithms() -> None:
    from localization.coordinate import world_to_map_pixel as core_map_transform
    from localization.perspective import (
        fit_homography as core_fit_homography,
        pixels_to_world as core_pixels_to_world,
    )
    from tool.homography_test import main as homography_tool
    from tool.map_point_selector import map_canvas

    assert homography_tool.fit_matrix is core_fit_homography
    assert homography_tool.project is core_pixels_to_world
    assert map_canvas.world_to_map_pixel is core_map_transform
