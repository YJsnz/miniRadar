from __future__ import annotations

import ctypes
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from tool.benchmark.main import main as benchmark_main
from tool.camera_test.main import main as camera_test_main
from core.config import CameraConfig
from tool.homography_test.main import main as homography_main
from tool.kalman_debug.main import main as kalman_main
from tool.tracker_test.main import run_tracker_demo


class ToolIntegrationTests(unittest.TestCase):
    def test_kalman_debug_runs_real_world_kalman_and_saves_with_confirm(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "debug.csv"
            plot = root / "debug.png"
            code = kalman_main(
                [
                    "--simulate",
                    "--frames",
                    "40",
                    "--dt",
                    "0.05",
                    "--outlier-every",
                    "10",
                    "--occlusion-every",
                    "15",
                    "--output",
                    str(output),
                    "--plot",
                    str(plot),
                ]
            )
            self.assertEqual(code, 0)
            self.assertTrue(output.is_file())
            self.assertTrue(plot.is_file())
            header = output.read_text(encoding="utf-8").splitlines()[0]
            self.assertIn("estimated_x_m", header)
            self.assertIn("gain_x", header)
            self.assertIn("innovation_mahalanobis_sq", header)
            params = json.loads(
                output.with_suffix(".parameters.json").read_text(encoding="utf-8")
            )
            self.assertTrue(params["filter_applied"])
            self.assertGreater(params["filter_summary"]["accepted_updates"], 0)
            self.assertGreater(params["filter_summary"]["gated_outliers"], 0)

            config_path = root / "kalman.yaml"
            config_path.write_text("schema: miniradar.world_kalman.v1\nworld: {}\n", encoding="utf-8")
            refused = kalman_main(
                [
                    "--simulate",
                    "--frames",
                    "8",
                    "--output",
                    str(root / "small.csv"),
                    "--plot",
                    str(root / "small.png"),
                    "--save-config",
                    str(config_path),
                ]
            )
            self.assertEqual(refused, 2)
            saved = kalman_main(
                [
                    "--simulate",
                    "--frames",
                    "8",
                    "--q-sigma-accel",
                    "3.0",
                    "--r-sigma-measurement",
                    "0.2",
                    "--p0-sigma-position",
                    "0.3",
                    "--output",
                    str(root / "small.csv"),
                    "--plot",
                    str(root / "small.png"),
                    "--save-config",
                    str(config_path),
                    "--confirm",
                ]
            )
            self.assertEqual(saved, 0)
            document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            self.assertEqual(document["world"]["sigma_accel_mps2"], [3.0, 3.0])
            self.assertEqual(document["world"]["sigma_measurement_m"], [0.2, 0.2])
            self.assertEqual(document["world"]["initial_position_std_m"], 0.3)
            self.assertTrue(config_path.with_suffix(".yaml.bak").is_file())

    def test_camera_test_save_config_writes_valid_camera_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "camera.yaml"
            code = camera_test_main(
                [
                    "--source",
                    "synthetic",
                    "--frames",
                    "1",
                    "--headless",
                    "--save-config",
                    str(target),
                ]
            )
            self.assertEqual(code, 0)
            mapping = yaml.safe_load(target.read_text(encoding="utf-8"))
            parsed = CameraConfig.from_mapping(mapping)
            self.assertEqual(parsed.source, "synthetic")
            self.assertEqual(parsed.mindvision["exposure_us"], 11000)

    def test_benchmark_trajectory_without_truth_does_not_invent_rmse(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trajectory = root / "trajectory.csv"
            trajectory.write_text(
                "frame_id,timestamp_s,track_id,estimated_x_m,estimated_y_m,frame_total_ms\n"
                "0,0.0,1,1.0,2.0,10\n"
                "1,0.05,1,1.05,2.0,12\n",
                encoding="utf-8",
            )
            report_path = root / "evaluation.json"
            code = benchmark_main(
                [
                    "--trajectory",
                    str(trajectory),
                    "--output",
                    str(report_path),
                ]
            )
            self.assertEqual(code, 0)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            metrics = report["metrics"]
            self.assertFalse(metrics["has_reference"])
            self.assertIsNone(metrics["position"]["rmse_m"])
            self.assertIsNone(metrics["position"]["mae_m"])
            self.assertIsNotNone(metrics["performance"]["frame_latency"]["mean_ms"])

    def test_homography_tool_can_rerun_on_written_validation_results(self) -> None:
        H = np.array(
            [
                [0.00625, 0.0, 0.0],
                [0.0, -0.011111111111111112, 8.0],
                [0.0, 0.0, 1.0],
            ]
        )
        image_points = np.array(
            [
                [100, 100],
                [1180, 100],
                [100, 620],
                [1180, 620],
                [640, 360],
                [300, 500],
                [900, 250],
                [400, 200],
            ],
            dtype=np.float64,
        )
        homogeneous = np.column_stack((image_points, np.ones(len(image_points))))
        world = (homogeneous @ H.T)[:, :2] / (homogeneous @ H.T)[:, 2:3]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "correspondences.yaml"
            output = root / "homography.yaml"
            source.write_text(
                yaml.safe_dump(
                    {
                        "schema": "miniradar.homography.v1",
                        "valid": False,
                        "validation_confirmed": False,
                        "transform": "image_px_to_world_m",
                        "geometry_id": "simulated-geometry-1280x720-v1",
                        "image_size": [1280, 720],
                        "map_size": [8.0, 8.0],
                        "correspondences": [
                            {
                                "image_px": image_points[i].tolist(),
                                "world_xy_m": world[i].tolist(),
                            }
                            for i in range(len(image_points))
                        ],
                        "validation_points": [],
                    },
                    allow_unicode=True,
                ),
                encoding="utf-8",
            )
            args = [
                "--config",
                str(source),
                "--intrinsics",
                "config/synthetic_camera_intrinsics.yaml",
                "--point",
                "640",
                "360",
                "4.0",
                "4.0",
                "--max-error-m",
                "0.001",
                "--confirm",
                "--output",
                str(output),
                "--report",
                str(root / "report.json"),
            ]
            self.assertEqual(homography_main(args), 0)
            first = yaml.safe_load(output.read_text(encoding="utf-8"))
            self.assertTrue(first["valid"])
            self.assertTrue(first["validation_confirmed"])
            # 第二次以写回的结果配置为输入，应能正确读取 reference_xy_m。
            args[1] = str(output)
            self.assertEqual(homography_main(args), 0)

    def test_tracker_demo_uses_actual_tracker(self) -> None:
        records = run_tracker_demo(12, dropout_every=5, noise_px=0.0)
        self.assertEqual(len(records), 12)
        self.assertTrue(any(records[frame] for frame in records))
        self.assertTrue(
            any(
                item.get("association_cost") is not None
                for tracks in records.values()
                for item in tracks
            )
        )
        self.assertTrue(
            any(
                item.get("lifecycle") in {"tentative", "confirmed", "lost"}
                for tracks in records.values()
                for item in tracks
            )
        )

    def test_mindvision_ctypes_abi_and_library_discovery(self) -> None:
        from camera.mindvision_ctypes import (
            CameraDevInfo,
            FrameHead,
            MindVisionCtypesError,
            SdkCameraCapability,
            SdkImageResolution,
            locate_library,
        )

        self.assertEqual(ctypes.sizeof(CameraDevInfo), 260)
        self.assertEqual(ctypes.sizeof(SdkCameraCapability), 344)
        self.assertEqual(ctypes.sizeof(SdkImageResolution), 92)
        self.assertEqual(ctypes.sizeof(FrameHead), 64)
        try:
            library = locate_library()
        except MindVisionCtypesError:
            self.skipTest("本机未配置 MindVision SDK，仅验证了 ctypes ABI")
        else:
            if isinstance(library, Path):
                self.assertTrue(library.is_file())


if __name__ == "__main__":
    unittest.main()
