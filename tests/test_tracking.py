from __future__ import annotations

import unittest

import numpy as np

from core.types import ArmorDetection, VehicleDetection
from tracking.association import (
    AssociationConfig,
    associate_tracks,
    iou_matrix,
)
from tracking.hungarian import HungarianError, solve_assignment
from tracking.identity import IdentityConfig, IdentityManager
from tracking.tracker import Tracker, TrackerConfig, TrackerError


def _detection(
    bbox: tuple[float, float, float, float],
    robot_id: str | None = "R3",
    confidence: float = 0.9,
) -> VehicleDetection:
    armors = []
    if robot_id is not None:
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        armors.append(
            ArmorDetection(
                bbox_xyxy=(cx - 10, cy - 5, cx + 10, cy + 5),
                confidence=confidence,
                robot_id=robot_id,
            )
        )
    return VehicleDetection(
        bbox_xyxy=bbox,
        confidence=confidence,
        armor_candidates=armors,
    )


class HungarianAndAssociationTests(unittest.TestCase):
    def test_hungarian_empty_and_rectangular(self) -> None:
        for shape in ((0, 0), (0, 3), (3, 0)):
            rows, cols = solve_assignment(np.empty(shape))
            self.assertEqual(rows, [])
            self.assertEqual(cols, [])
        rows, cols = solve_assignment(
            np.array([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0]])
        )
        self.assertEqual(set(rows), {0, 1})
        self.assertEqual(len(cols), 2)
        with self.assertRaises(HungarianError):
            solve_assignment(np.array([[np.nan]]))

    def test_iou_and_gating(self) -> None:
        ious = iou_matrix(
            [(0, 0, 10, 10), (20, 20, 30, 30)],
            [(0, 0, 10, 10), (25, 25, 35, 35)],
        )
        self.assertEqual(ious.shape, (2, 2))
        self.assertAlmostEqual(ious[0, 0], 1.0)
        self.assertAlmostEqual(ious[1, 1], 25.0 / 175.0, places=8)

        config = AssociationConfig(
            iou_gate=0.2,
            max_cost=0.85,
        )
        result = associate_tracks(
            [(0, 0, 10, 10), (100, 100, 110, 110)],
            [(0, 0, 10, 10), (105, 100, 115, 110)],
            config,
        )
        self.assertEqual(len(result.matches), 2)
        mapping = {
            match.track_index: match.detection_index for match in result.matches
        }
        self.assertEqual(mapping, {0: 0, 1: 1})
        self.assertEqual(result.unmatched_tracks, ())
        self.assertEqual(result.unmatched_detections, ())

        failed = associate_tracks(
            [(0, 0, 10, 10)],
            [(100, 100, 110, 110)],
            config,
        )
        self.assertEqual(failed.matches, ())
        self.assertEqual(failed.unmatched_tracks, (0,))
        self.assertEqual(failed.unmatched_detections, (0,))
        self.assertGreaterEqual(failed.gated_cost_matrix[0, 0], 1.0e6)

        empty_tracks = associate_tracks([], [(0, 0, 10, 10)], config)
        self.assertEqual(empty_tracks.matches, ())
        self.assertEqual(empty_tracks.unmatched_detections, (0,))
        empty_detections = associate_tracks([(0, 0, 10, 10)], [], config)
        self.assertEqual(empty_detections.matches, ())
        self.assertEqual(empty_detections.unmatched_tracks, (0,))


class IdentityTests(unittest.TestCase):
    def test_confirmation_and_conflict_switching(self) -> None:
        manager = IdentityManager(
            IdentityConfig(
                confirmation_hits=3,
                switching_margin=0.15,
                history_size=30,
            )
        )
        self.assertIsNone(manager.update(1, [("R3", 0.9)]))
        self.assertIsNone(manager.update(1, [("R3", 0.9)]))
        self.assertEqual(manager.update(1, [("R3", 0.9)]), "R3")

        # 单帧误识别不能立刻导致身份跳变。
        self.assertEqual(manager.update(1, [("B2", 0.99)]), "R3")
        for _ in range(2):
            self.assertEqual(manager.update(1, [("B2", 0.95)]), "R3")
        # 第 4 帧竞争证据使累计置信度差超过 0.15 后才切换。
        self.assertEqual(manager.update(1, [("B2", 0.95)]), "B2")
        with self.assertRaises(ValueError):
            IdentityConfig.from_mapping(
                {"identity": {"confirmation_hits": 0}}
            )
        manager.remove(1)
        self.assertIsNone(manager.identity_for(1))


class TrackerTests(unittest.TestCase):
    def _config(
        self,
        *,
        min_hits: int = 2,
        max_lost_s: float = 0.15,
        max_tracks: int = 8,
    ) -> TrackerConfig:
        return TrackerConfig.from_mapping(
            {
                "min_hits": min_hits,
                "max_lost_s": max_lost_s,
                "min_iou": 0.1,
                "max_tracks": max_tracks,
                "tentative_max_age_s": 0.15,
                "confirmed_max_age_s": max_lost_s,
                "association": {
                    "metric": "iou",
                    "iou_gate": 0.1,
                    "max_cost": 0.9,
                    "allow_unmatched_detections": True,
                    "allow_unmatched_tracks": True,
                },
                "box_kalman": {
                    "sigma_accel_px_s2": 80.0,
                    "measurement_std_px": 3.0,
                    "initial_velocity_std_px_s": 80.0,
                    "min_width_px": 2.0,
                    "min_height_px": 2.0,
                },
                "identity": {
                    "confirmation_hits": 2,
                    "switching_margin": 0.15,
                    "history_size": 30,
                },
            }
        )

    def test_confirmation_occlusion_recovery_and_cleanup(self) -> None:
        tracker = Tracker(self._config())
        result = tracker.update(0.0, [_detection((100, 100, 200, 200), "R3")])
        self.assertEqual(len(result.tracks), 1)
        track_id = result.tracks[0].track_id
        self.assertEqual(result.tracks[0].lifecycle, "tentative")
        self.assertIsNone(result.tracks[0].robot_id)
        self.assertEqual(result.matched[0].track_id, track_id)

        result = tracker.update(0.05, [_detection((105, 100, 205, 200), "R3")])
        self.assertEqual(result.tracks[0].track_id, track_id)
        self.assertEqual(result.tracks[0].lifecycle, "confirmed")
        self.assertEqual(result.tracks[0].robot_id, "R3")
        self.assertEqual(result.tracks[0].matched_this_frame, True)

        result = tracker.update(0.10, [])
        self.assertEqual(result.tracks[0].track_id, track_id)
        self.assertEqual(result.tracks[0].lifecycle, "lost")
        self.assertFalse(result.tracks[0].matched_this_frame)
        self.assertAlmostEqual(result.tracks[0].missed_time_s, 0.05, places=6)
        self.assertEqual(result.cost_matrix.shape, (1, 0))

        result = tracker.update(0.15, [_detection((115, 100, 215, 200), "R3")])
        self.assertEqual(result.tracks[0].track_id, track_id)
        self.assertEqual(result.tracks[0].lifecycle, "confirmed")
        self.assertEqual(result.tracks[0].missed_time_s, 0.0)
        self.assertEqual(result.matched[0].track_id, track_id)

        result = tracker.update(0.35, [])
        self.assertEqual(result.tracks, ())
        self.assertIn(track_id, result.deleted_track_ids)
        self.assertIsNone(tracker.identity.identity_for(track_id))

    def test_crossing_preserves_identity_and_velocity_order(self) -> None:
        tracker = Tracker(
            TrackerConfig.from_mapping(
                {
                    "min_hits": 1,
                    "max_lost_s": 0.5,
                    "min_iou": 0.05,
                    "max_tracks": 8,
                    "tentative_max_age_s": 0.5,
                    "confirmed_max_age_s": 0.5,
                    "association": {
                        "metric": "iou",
                        "iou_gate": 0.05,
                        "max_cost": 0.95,
                    },
                    "identity": {
                        "confirmation_hits": 1,
                        "switching_margin": 0.15,
                        "history_size": 20,
                    },
                }
            )
        )
        for index in range(31):
            t = index * 0.05
            left_x = 220.0 + 12.0 * index
            right_x = 620.0 - 12.0 * index
            detections = [
                _detection((left_x - 50, 200, left_x + 50, 260), "R3"),
                _detection((right_x - 50, 205, right_x + 50, 265), "B2"),
            ]
            result = tracker.update(t, detections)
        self.assertEqual(len(result.tracks), 2)
        by_robot = {track.robot_id: track for track in result.tracks}
        self.assertEqual(set(by_robot), {"R3", "B2"})
        # R3 从左向右穿过，B2 从右向左；交叉后 track_id/robot_id 不应互换。
        self.assertGreater(
            by_robot["R3"].bbox_xyxy[0],
            by_robot["B2"].bbox_xyxy[0],
        )
        self.assertNotEqual(
            by_robot["R3"].track_id,
            by_robot["B2"].track_id,
        )
        for track in result.tracks:
            self.assertEqual(track.lifecycle, "confirmed")
            self.assertTrue(track.matched_this_frame)
            self.assertIsNotNone(track.association_cost)

    def test_empty_frames_max_tracks_and_duplicate_timestamp(self) -> None:
        tracker = Tracker(self._config(min_hits=1, max_tracks=1))
        empty = tracker.update(0.0, [])
        self.assertEqual(empty.tracks, ())
        self.assertEqual(empty.cost_matrix.shape, (0, 0))

        result = tracker.update(
            0.05,
            [
                _detection((0, 0, 50, 50), "R3", confidence=0.9),
                _detection((500, 500, 550, 550), "B2", confidence=0.8),
            ],
        )
        self.assertEqual(len(result.tracks), 1)
        self.assertEqual(len(result.unmatched_detection_indices), 1)
        self.assertIsNone(result.tracks[0].robot_id)
        self.assertEqual(result.tracks[0].armor_candidates[0].robot_id, "R3")
        self.assertEqual(len(result.matched), 1)
        with self.assertRaises(TrackerError):
            tracker.update(0.05, [])

    def test_unmatched_detection_creates_localized_track(self) -> None:
        tracker = Tracker(self._config(min_hits=2))
        result = tracker.update(0.0, [_detection((10, 10, 90, 90), "R3")])
        self.assertEqual(len(result.tracks), 1)
        self.assertEqual(len(result.matched), 1)
        self.assertEqual(result.matched[0].detection_index, 0)
        self.assertIsNone(result.matched[0].association_cost)
        self.assertEqual(result.tracks[0].armor_candidates[0].robot_id, "R3")


if __name__ == "__main__":
    unittest.main()
