"""MiniRadar 多目标跟踪模块。"""

from .association import (
    AssociationConfig,
    AssociationError,
    AssociationResult,
    Match,
    associate_tracks,
    build_cost_matrix,
    iou_matrix,
)
from .box_kalman import (
    BoxKalman,
    BoxKalmanConfig,
    BoxKalmanError,
    BoxKalmanFilter,
    bbox_to_measurement,
    measurement_to_bbox,
)
from .hungarian import HungarianError, solve_assignment
from .identity import IdentityConfig, IdentityManager
from .tracker import (
    MatchedDetection,
    MultiObjectTracker,
    Tracker,
    TrackerConfig,
    TrackerError,
    TrackerResult,
)

__all__ = [
    "AssociationConfig",
    "AssociationError",
    "AssociationResult",
    "BoxKalman",
    "BoxKalmanConfig",
    "BoxKalmanError",
    "BoxKalmanFilter",
    "HungarianError",
    "IdentityConfig",
    "IdentityManager",
    "Match",
    "MatchedDetection",
    "MultiObjectTracker",
    "Tracker",
    "TrackerConfig",
    "TrackerError",
    "TrackerResult",
    "associate_tracks",
    "bbox_to_measurement",
    "build_cost_matrix",
    "iou_matrix",
    "measurement_to_bbox",
    "solve_assignment",
]
