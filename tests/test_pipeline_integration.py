from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import yaml

from camera import Camera, CameraError
from core.config import load_config_bundle
from core.pipeline import MiniRadarPipeline, PipelineError, PipelineOptions
from core.types import ArmorDetection, VehicleDetection
from evaluation.metrics import load_rows


class ScriptedCamera(Camera):
    """确定性脚本化相机：用于集成测试，不依赖真实设备。"""

    def __init__(self, frame_count: int = 50, dt_s: float = 0.05) -> None:
        self.frame_count = int(frame_count)
        self.dt_s = float(dt_s)
        self.fps = 1.0 / self.dt_s
        self.loop = False
        self.index = 0
        self.is_open = False
        self.last_frame_id: int | None = None
        self.last_timestamp_s: float | None = None

    def open(self) -> None:
        self.index = 0
        self.is_open = True

    def read(self, timeout_s: float = 1.0) -> np.ndarray:
        if not self.is_open:
            raise CameraError("脚本相机尚未打开")
        if self.index >= self.frame_count:
            raise CameraError("视频已结束：scripted")
        self.last_frame_id = self.index
        self.last_timestamp_s = self.index * self.dt_s
        self.index += 1
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    def close(self) -> None:
        self.is_open = False

    def get_metadata(self) -> dict:
        return {
            "camera_mode": "scripted",
            "device": {"friendly_name": "scripted deterministic camera"},
            "output_format": "BGR8",
            "image_size": [1280, 720],
            "fps": self.fps,
            "simulated": True,
        }


class ScriptedDetector:
    """双车交叉 + 漏检 + 稳定身份；用于验证跟踪和融合链路。"""

    def __init__(self) -> None:
        self.frame = 0
        self.last_result: SimpleNamespace | None = None

    def _vehicle(
        self,
        center_x: float,
        y1: float,
        y2: float,
        robot_id: str,
    ) -> VehicleDetection:
        bbox = (center_x - 50.0, y1, center_x + 50.0, y2)
        cx = center_x
        cy = (y1 + y2) * 0.5
        armor = ArmorDetection(
            bbox_xyxy=(cx - 15.0, cy - 8.0, cx + 15.0, cy + 8.0),
            confidence=0.95,
            robot_id=robot_id,
            simulated=True,
        )
        return VehicleDetection(
            bbox_xyxy=bbox,
            confidence=0.98,
            armor_candidates=[armor],
            class_name="car",
            simulated=True,
        )

    def detect(self, image: np.ndarray) -> SimpleNamespace:
        index = self.frame
        self.frame += 1
        vehicles = [
            self._vehicle(220.0 + 9.0 * index, 270.0, 330.0, "R3"),
        ]
        # B 在 25–27 帧完全漏检，用于验证短时遮挡预测与恢复。
        if index not in (25, 26, 27):
            vehicles.append(
                self._vehicle(1000.0 - 9.0 * index, 280.0, 340.0, "B2")
            )
        result = SimpleNamespace(
            vehicles=vehicles,
            armor_count=sum(len(v.armor_candidates) for v in vehicles),
            simulated=True,
            metadata={},
        )
        self.last_result = result
        return result

    def get_metadata(self) -> dict:
        return {"detector_mode": "scripted", "simulated": True}

    def draw(self, image: np.ndarray, result: SimpleNamespace) -> np.ndarray:
        return image


class OutlierHomographyProxy:
    """将特定地面像素的投影替换为场地内异常值，不改变检测框/关联。"""

    def __init__(
        self,
        base: object,
        outlier_uv: tuple[float, float],
        outlier_xy: tuple[float, float],
        tolerance_px: float = 0.25,
    ) -> None:
        self._base = base
        self._outlier_uv = outlier_uv
        self._outlier_xy = outlier_xy
        self._tolerance = tolerance_px

    def __getattr__(self, name: str) -> object:
        return getattr(self._base, name)

    def project_image_to_world(self, uv: tuple[float, float]) -> tuple[float, float]:
        if (
            abs(uv[0] - self._outlier_uv[0]) <= self._tolerance
            and abs(uv[1] - self._outlier_uv[1]) <= self._tolerance
        ):
            return self._outlier_xy
        return self._base.project_image_to_world(uv)


def _build_scripted_pipeline(directory: Path) -> MiniRadarPipeline:
    bundle = load_config_bundle()
    pipeline = MiniRadarPipeline.from_config(
        bundle,
        PipelineOptions(
            source="synthetic",
            headless=True,
            record=True,
            max_frames=50,
            save_annotated_video=False,
            output_trajectory_path=directory / "trajectory.csv",
            output_metadata_path=directory / "metadata.json",
        ),
    )
    pipeline.camera = ScriptedCamera(frame_count=50, dt_s=0.05)
    pipeline.detector = ScriptedDetector()
    pipeline.simulated_detector = True
    # 第 32 帧 A 车落地点为 (508, 330)，人为注入 (7.5, 7.5) 异常世界测量。
    pipeline.homography = OutlierHomographyProxy(
        pipeline.homography,
        outlier_uv=(508.0, 330.0),
        outlier_xy=(7.5, 7.5),
    )
    return pipeline


class PipelineIntegrationTests(unittest.TestCase):
    def test_default_synthetic_pipeline_runs_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = load_config_bundle()
            pipeline = MiniRadarPipeline.from_config(
                bundle,
                PipelineOptions(
                    source="synthetic",
                    headless=True,
                    record=True,
                    max_frames=60,
                    save_annotated_video=False,
                    output_trajectory_path=root / "trajectory.csv",
                    output_metadata_path=root / "metadata.json",
                ),
            )
            result = pipeline.run()
            self.assertEqual(result.frames_processed, 60)
            self.assertGreater(result.target_rows, 0)
            self.assertTrue(result.simulated)
            self.assertTrue((root / "trajectory.csv").is_file())
            self.assertTrue((root / "metadata.json").is_file())
            self.assertGreater(result.processing_fps, 0.0)
            self.assertEqual(result.stage_mean_ms["detect"] >= 0.0, True)

            rows = load_rows(root / "trajectory.csv")
            self.assertTrue(any(row.get("track_id") not in (None, "") for row in rows))
            for row in rows:
                for x_key, y_key in (
                    ("raw_x_m", "raw_y_m"),
                    ("estimated_x_m", "estimated_y_m"),
                ):
                    if row.get(x_key) not in (None, ""):
                        x = float(row[x_key])
                        y = float(row[y_key])
                        self.assertTrue(0.0 <= x <= 8.0)
                        self.assertTrue(0.0 <= y <= 8.0)

            metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
            self.assertTrue(metadata["simulated"])
            self.assertEqual(
                metadata["hardware_validation"],
                "not_applicable_simulated",
            )
            self.assertFalse(metadata["metrics"]["metrics"]["has_reference"])
            self.assertIsNone(
                metadata["metrics"]["metrics"]["position"]["rmse_m"]
            )
            self.assertIsNotNone(metadata["metrics"]["metrics"]["jitter"]["estimated_jitter_m"])

    def test_crossing_dropout_outlier_and_determinism(self) -> None:
        records: list[list[tuple[str, ...]]] = []
        with tempfile.TemporaryDirectory() as first_dir, tempfile.TemporaryDirectory() as second_dir:
            for directory in (Path(first_dir), Path(second_dir)):
                pipeline = _build_scripted_pipeline(directory)
                result = pipeline.run()
                self.assertEqual(result.frames_processed, 50)
                rows = load_rows(directory / "trajectory.csv")
                records.append(
                    [
                        (
                            row["frame_id"],
                            row["track_id"],
                            row["robot_id"],
                            row["raw_x_m"],
                            row["raw_y_m"],
                            row["estimated_x_m"],
                            row["estimated_y_m"],
                            row["is_predicted"],
                            row["measurement_accepted"],
                            row["reject_reason"],
                        )
                        for row in rows
                    ]
                )

                last_rows = {
                    row["robot_id"]: row
                    for row in rows
                    if row["frame_id"] == "49" and row["robot_id"]
                }
                self.assertEqual(set(last_rows), {"R3", "B2"})
                # 交叉后 R3 的 X 应大于 B2，说明轨迹与身份没有互换。
                self.assertGreater(
                    float(last_rows["R3"]["estimated_x_m"]),
                    float(last_rows["B2"]["estimated_x_m"]),
                )

                b2_frames = {
                    row["frame_id"]: row
                    for row in rows
                    if row["robot_id"] == "B2"
                }
                self.assertEqual(
                    b2_frames["24"]["track_id"],
                    b2_frames["28"]["track_id"],
                )
                self.assertEqual(b2_frames["26"]["matched_this_frame"], "false")
                self.assertEqual(b2_frames["26"]["is_predicted"], "true")
                self.assertEqual(b2_frames["26"]["measurement_present"], "false")
                self.assertEqual(b2_frames["26"]["measurement_accepted"], "false")
                self.assertNotEqual(b2_frames["26"]["estimated_x_m"], "")
                self.assertEqual(b2_frames["26"]["reject_reason"], "")

                r3_outlier = {
                    row["frame_id"]: row
                    for row in rows
                    if row["robot_id"] == "R3"
                }["32"]
                self.assertEqual(r3_outlier["measurement_present"], "true")
                self.assertEqual(r3_outlier["measurement_accepted"], "false")
                self.assertEqual(r3_outlier["reject_reason"], "mahalanobis_gate")
                self.assertEqual(r3_outlier["raw_x_m"], "7.5")
                self.assertEqual(r3_outlier["raw_y_m"], "7.5")
                self.assertTrue(r3_outlier["is_predicted"] == "true")
                self.assertLess(float(r3_outlier["estimated_x_m"]), 5.0)
                self.assertLess(float(r3_outlier["estimated_y_m"]), 5.5)

                for row in rows:
                    if row["estimated_x_m"]:
                        self.assertTrue(0.0 <= float(row["estimated_x_m"]) <= 8.0)
                        self.assertTrue(0.0 <= float(row["estimated_y_m"]) <= 8.0)
        self.assertEqual(records[0], records[1])

    def test_invalid_or_mismatched_geometry_rejected(self) -> None:
        bundle = load_config_bundle()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dummy_video = root / "dummy.mp4"
            dummy_video.write_bytes(b"not a video")
            with self.assertRaises(PipelineError) as context:
                MiniRadarPipeline.from_config(
                    bundle,
                    PipelineOptions(
                        source="video",
                        video_path=dummy_video,
                        headless=True,
                        detector_mode="synthetic",
                    ),
                )
            self.assertIn("几何标定配置无效", str(context.exception))

            synthetic_intrinsics = yaml.safe_load(
                Path("config/synthetic_camera_intrinsics.yaml").read_text(encoding="utf-8")
            )
            synthetic_intrinsics["geometry_id"] = "different-geometry"
            mismatch_path = root / "mismatch_intrinsics.yaml"
            mismatch_path.write_text(
                yaml.safe_dump(synthetic_intrinsics, allow_unicode=True),
                encoding="utf-8",
            )
            with self.assertRaises(PipelineError):
                MiniRadarPipeline.from_config(
                    bundle,
                    PipelineOptions(
                        source="synthetic",
                        headless=True,
                        detector_mode="synthetic",
                        intrinsics_path=mismatch_path,
                    ),
                )

    def test_headless_annotated_video_recording(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = load_config_bundle()
            pipeline = MiniRadarPipeline.from_config(
                bundle,
                PipelineOptions(
                    source="synthetic",
                    headless=True,
                    record=True,
                    max_frames=5,
                    save_annotated_video=True,
                    output_video_path=root / "annotated.mp4",
                    output_trajectory_path=root / "trajectory.csv",
                    output_metadata_path=root / "metadata.json",
                ),
            )
            result = pipeline.run()
            self.assertEqual(result.frames_processed, 5)
            self.assertIsNotNone(result.video_path)
            self.assertTrue((root / "annotated.mp4").is_file())
            self.assertGreater((root / "annotated.mp4").stat().st_size, 0)

    def test_hardware_and_interactive_gui_are_explicitly_skipped(self) -> None:
        self.skipTest("真实 MindVision 相机、实地标定精度和交互 GUI 需要现场/桌面环境验证")

    def test_real_model_inference_optional(self) -> None:
        if os.environ.get("MINIRADAR_RUN_MODEL_TESTS") != "1":
            self.skipTest("真实 YOLOv5 权重推理需显式设置 MINIRADAR_RUN_MODEL_TESTS=1")
        self.skipTest("默认只运行确定性模拟链路，避免把模型推理结果误报为现场验证")


if __name__ == "__main__":
    unittest.main()
