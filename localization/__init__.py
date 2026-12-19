"""MiniRadar 相机与地图定位模块。"""

from .calibration import (
    CameraCalibrationError,
    CameraIntrinsics,
    compute_geometry_id,
    load_intrinsics,
    parse_intrinsics_mapping,
)
from .coordinate import (
    MapCoordinateError,
    MapCoordinateTransformer,
    map_pixel_to_world,
    world_to_map_pixel,
)
from .ground_point import (
    GroundPointConfig,
    GroundPointError,
    extract_ground_point,
    extract_ground_point_from_bbox,
)
from .perspective import (
    Homography,
    HomographyError,
    fit_homography,
    inverse_homography,
    load_homography,
    project_points,
    project_world_to_image,
    validate_homography_matrix,
    validate_validation_points,
)
from .undistort import Undistorter, UndistortError, undistort_image

__all__ = [
    "CameraCalibrationError",
    "CameraIntrinsics",
    "GroundPointConfig",
    "GroundPointError",
    "Homography",
    "HomographyError",
    "MapCoordinateError",
    "MapCoordinateTransformer",
    "Undistorter",
    "UndistortError",
    "compute_geometry_id",
    "extract_ground_point",
    "extract_ground_point_from_bbox",
    "fit_homography",
    "inverse_homography",
    "load_homography",
    "load_intrinsics",
    "map_pixel_to_world",
    "parse_intrinsics_mapping",
    "project_points",
    "project_world_to_image",
    "undistort_image",
    "validate_homography_matrix",
    "validate_validation_points",
    "world_to_map_pixel",
]
