from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.types import TargetState, TrackState, WorldMeasurement
from evaluation.benchmark import (
    evaluate_trajectory_file,
    latency_summary,
)
from evaluation.metrics import compute_metrics, identity_metrics, load_rows
from evaluation.recorder import (
    TrajectoryRecorder,
    build_trajectory_row,
    write_metadata,
)


class EvaluationTests(unittest.TestCase):
    def test_recorder_roundtrip_with_replay_and_tracker_readers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.csv"
            track = TrackState(
                track_id=3,
                bbox_xyxy=(10, 20, 50, 60),
                robot_id="R3",
                matched_this_frame=False,
                age=5,
                missed_time_s=0.1,
                lifecycle="lost",
                association_cost=0.2,
            )
            target = TargetState(
                track_id=3,
                robot_id="R3",
                bbox_xyxy=(10, 20, 50, 60),
                raw_xy_m=None,
                xy_m=(2.0, 3.0),
                velocity_mps=(0.5, -0.25),
                covariance=np.eye(4),
                timestamp_s=0.5,
                is_predicted=True,
                lifecycle="lost",
                measurement_present=False,
                measurement_accepted=False,
                prediction_age_s=0.1,
            )
            row = build_trajectory_row(
                frame_id=10,
                timestamp_s=0.5,
                track=track,
                target=target,
                measurement=None,
                timings_ms={"total": 12.5, "detect": 4.0},
                runtime={"capture_fps": 30.0, "processing_fps": 25.0},
                source_id="synthetic:test",
                geometry_id="gid",
                config_version="v1",
                simulated=True,
            )
            with TrajectoryRecorder(path) as recorder:
                recorder.write_row(row)
            self.assertTrue(path.is_file())
            rows = load_rows(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["track_id"], "3")
            self.assertEqual(rows[0]["matched_this_frame"], "false")
            self.assertAlmostEqual(float(rows[0]["estimated_x_m"]), 2.0)

            from tool.tracker_test.main import load_records
            from tool.trajectory_replay.main import load_rows as replay_load_rows
            from tool.trajectory_replay.main import xy

            records = load_records(path)
            self.assertIn(10, records)
            self.assertEqual(records[10][0]["track_id"], "3")
            replay_rows = replay_load_rows(path)
            self.assertEqual(xy(replay_rows[0], "estimated"), (2.0, 3.0))
            self.assertIsNone(xy(replay_rows[0], "raw"))

            metadata_path = Path(directory) / "metadata.json"
            write_metadata(metadata_path, {"ok": True, "array": np.array([1, 2])})
            self.assertIn('"array": [', metadata_path.read_text(encoding="utf-8"))

    def test_metrics_with_reference_and_recovery(self) -> None:
        rows = [
            {
                "frame_id": 0,
                "timestamp_s": 0.0,
                "track_id": 1,
                "reference_id": "A",
                "estimated_x_m": 1.0,
                "estimated_y_m": 1.0,
                "reference_x_m": 1.0,
                "reference_y_m": 1.0,
                "velocity_x_mps": 1.0,
                "velocity_y_mps": 0.0,
                "reference_velocity_x_mps": 1.0,
                "reference_velocity_y_mps": 0.0,
                "measurement_present": "true",
                "measurement_accepted": "true",
                "frame_total_ms": 10.0,
                "capture_fps": 30.0,
                "processing_fps": 25.0,
            },
            {
                "frame_id": 1,
                "timestamp_s": 0.1,
                "track_id": 1,
                "reference_id": "A",
                "estimated_x_m": 1.12,
                "estimated_y_m": 1.0,
                "reference_x_m": 1.0,
                "reference_y_m": 1.0,
                "velocity_x_mps": 1.0,
                "velocity_y_mps": 0.0,
                "reference_velocity_x_mps": 1.0,
                "reference_velocity_y_mps": 0.0,
                "measurement_present": "false",
                "measurement_accepted": "false",
                "is_predicted": "true",
                "frame_total_ms": 20.0,
                "capture_fps": 30.0,
                "processing_fps": 20.0,
            },
            {
                "frame_id": 2,
                "timestamp_s": 0.2,
                "track_id": 1,
                "reference_id": "A",
                "estimated_x_m": 1.2,
                "estimated_y_m": 1.0,
                "reference_x_m": 1.0,
                "reference_y_m": 1.0,
                "velocity_x_mps": 1.0,
                "velocity_y_mps": 0.0,
                "reference_velocity_x_mps": 1.0,
                "reference_velocity_y_mps": 0.0,
                "measurement_present": "true",
                "measurement_accepted": "true",
                "frame_total_ms": 30.0,
                "capture_fps": 30.0,
                "processing_fps": 15.0,
            },
        ]
        metrics = compute_metrics(rows)
        self.assertTrue(metrics["has_reference"])
        position = metrics["position"]
        self.assertEqual(position["sample_count"], 3)
        self.assertAlmostEqual(position["mae_m"], (0 + 0.12 + 0.2) / 3, places=6)
        expected_rmse = np.sqrt((0.0**2 + 0.12**2 + 0.2**2) / 3)
        self.assertAlmostEqual(position["rmse_m"], expected_rmse, places=6)
        self.assertAlmostEqual(metrics["velocity"]["rmse_mps"], 0.0, places=6)
        recovery = metrics["recovery"]
        self.assertEqual(recovery["count"], 1)
        self.assertAlmostEqual(recovery["mean_s"], 0.2, places=6)
        self.assertEqual(metrics["identity"]["id_switch_count"], 0)
        self.assertEqual(metrics["performance"]["frame_count"], 3)
        self.assertAlmostEqual(metrics["performance"]["frame_latency"]["mean_ms"], 20.0)
        self.assertAlmostEqual(
            metrics["performance"]["processing_fps_median"], 20.0
        )

        switch_rows = [
            {"timestamp_s": 0.0, "track_id": 4, "reference_id": "A"},
            {"timestamp_s": 0.1, "track_id": 5, "reference_id": "A"},
            {"timestamp_s": 0.2, "track_id": 5, "reference_id": "A"},
        ]
        self.assertEqual(
            identity_metrics(switch_rows),
            {"has_identity_truth": True, "id_switch_count": 1},
        )

    def test_metrics_without_reference_do_not_invent_accuracy(self) -> None:
        rows = [
            {
                "frame_id": 0,
                "timestamp_s": 0.0,
                "track_id": 0,
                "estimated_x_m": 1.0,
                "estimated_y_m": 2.0,
                "frame_total_ms": 10.0,
            },
            {
                "frame_id": 1,
                "timestamp_s": 0.1,
                "track_id": 0,
                "estimated_x_m": 1.05,
                "estimated_y_m": 2.02,
                "frame_total_ms": 12.0,
            },
        ]
        metrics = compute_metrics(rows)
        self.assertFalse(metrics["has_reference"])
        self.assertIsNone(metrics["position"]["rmse_m"])
        self.assertIsNone(metrics["position"]["mae_m"])
        self.assertIsNone(metrics["position"]["p95_m"])
        self.assertIsNotNone(metrics["jitter"]["estimated_jitter_m"])
        self.assertAlmostEqual(
            metrics["performance"]["frame_latency"]["mean_ms"], 11.0
        )

    def test_trajectory_report_and_latency_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "trajectory.csv"
            csv_path.write_text(
                "frame_id,timestamp_s,track_id,estimated_x_m,estimated_y_m,"
                "reference_x_m,reference_y_m,frame_total_ms\n"
                "0,0,0,1.0,1.0,1.0,1.0,10\n"
                "1,0.1,0,1.1,1.0,1.0,1.0,20\n",
                encoding="utf-8",
            )
            report = evaluate_trajectory_file(csv_path)
            self.assertEqual(report["schema"], "miniradar.offline_evaluation.v1")
            self.assertTrue(report["metrics"]["has_reference"])
            self.assertAlmostEqual(
                report["metrics"]["position"]["mae_m"], 0.05, places=6
            )
        summary = latency_summary([10.0, 20.0, 30.0])
        self.assertEqual(summary["frame_count"], 3)
        self.assertAlmostEqual(summary["latency_ms_mean"], 20.0)
        self.assertAlmostEqual(summary["latency_ms_p50"], 20.0)


if __name__ == "__main__":
    unittest.main()
