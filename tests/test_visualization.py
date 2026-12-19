from __future__ import annotations

import unittest

import cv2
import numpy as np

from core.config import MapConfig
from core.types import ArmorDetection, TargetState, TrackState
from visualization.camera_view import CameraViewRenderer
from visualization.dashboard import DashboardStats, MiniRadarWindow, compose_dashboard
from visualization.map_view import MapViewRenderer
from visualization.trajectory import TrajectoryHistory


class VisualizationTests(unittest.TestCase):
    def test_camera_view_draws_boxes_armor_and_predicted_state(self) -> None:
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        armor = ArmorDetection((100, 100, 120, 110), 0.9, "R3")
        track = TrackState(
            track_id=1,
            bbox_xyxy=(80, 80, 160, 140),
            robot_id="R3",
            matched_this_frame=True,
            age=3,
            missed_time_s=0.0,
            lifecycle="confirmed",
            armor_candidates=[armor],
        )
        target = TargetState(
            track_id=1,
            robot_id="R3",
            bbox_xyxy=track.bbox_xyxy,
            raw_xy_m=(2.0, 2.0),
            xy_m=(2.0, 2.0),
            velocity_mps=(1.0, 0.0),
            covariance=np.eye(4),
            timestamp_s=0.0,
            is_predicted=True,
            lifecycle="confirmed",
        )
        rendered = CameraViewRenderer().render(frame, [track], [target])
        self.assertEqual(rendered.shape, frame.shape)
        self.assertGreater(int(rendered.sum()), 0)

    def test_map_view_histories_velocity_and_dashboard(self) -> None:
        map_config = MapConfig.from_mapping(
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
        background = np.full((401, 401, 3), 235, dtype=np.uint8)
        renderer = MapViewRenderer(
            map_config,
            map_image=background,
            output_size=(400, 400),
        )
        target = TargetState(
            track_id=2,
            robot_id="B2",
            bbox_xyxy=(100, 100, 200, 200),
            raw_xy_m=(4.1, 4.0),
            xy_m=(4.0, 4.0),
            velocity_mps=(1.0, -0.5),
            covariance=np.eye(4),
            timestamp_s=0.1,
            is_predicted=True,
            lifecycle="confirmed",
        )
        history = TrajectoryHistory(max_points=5)
        history.update([target])
        map_image = renderer.render(
            [target],
            {2: [(3.5, 4.0), (4.0, 4.0)]},
            simulated=True,
        )
        self.assertEqual(map_image.shape, (400, 400, 3))
        self.assertGreater(int(map_image.sum()), 0)

        camera = np.zeros((180, 320, 3), dtype=np.uint8)
        stats = DashboardStats(
            frame_id=3,
            timestamp_s=0.1,
            source="synthetic",
            capture_fps=30.0,
            processing_fps=25.0,
            target_count=1,
            dropped_frames=0,
            calibration_status="simulated-valid",
            simulated=True,
            stage_ms={"detect": 1.0, "track": 2.0, "total": 4.0},
        )
        dashboard = compose_dashboard(
            camera,
            map_image,
            stats,
            camera_size=(320, 180),
            map_size=(300, 300),
        )
        self.assertEqual(dashboard.shape, (60 + 300 + 24, 620, 3))
        window = MiniRadarWindow(headless=True)
        self.assertFalse(window.show(dashboard))
        window.close()

    def test_trajectory_history_is_bounded_and_prunable(self) -> None:
        history = TrajectoryHistory(max_points=3)
        for x in range(6):
            target = TargetState(
                track_id=1,
                robot_id="R3",
                bbox_xyxy=(0, 0, 10, 10),
                raw_xy_m=None,
                xy_m=(float(x), 0.0),
                velocity_mps=None,
                covariance=None,
                timestamp_s=float(x),
                is_predicted=False,
                lifecycle="confirmed",
            )
            history.update([target])
        self.assertEqual(history.get(1), [(3.0, 0.0), (4.0, 0.0), (5.0, 0.0)])
        history.prune([])
        self.assertEqual(history.get(1), [])

    def test_map_point_selector_fit_preview_is_headless_safe(self) -> None:
        from tool.map_point_selector.gui import PointSelector

        camera_image = np.zeros((720, 1280, 3), dtype=np.uint8)
        map_image = np.full((401, 401, 3), 235, dtype=np.uint8)
        selector = PointSelector(camera_image, map_image, 8.0, 8.0)
        pairs = [
            ((100, 100), (0.625, 6.888888889)),
            ((1180, 100), (7.375, 6.888888889)),
            ((1180, 620), (7.375, 1.111111111)),
            ((100, 620), (0.625, 1.111111111)),
        ]
        for image_point, world_point in pairs:
            selector.points.select_image(image_point)
            selector.points.select_world(world_point)
        canvas = selector.render()
        self.assertEqual(canvas.shape, (700, 1600, 3))


if __name__ == "__main__":
    unittest.main()
