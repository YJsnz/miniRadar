from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import yaml

from core.config import load_config_bundle
from detector.armor import ArmorDetection
from detector.detector import VehicleOnlyDetector
from detector.vehicle import VehicleDetection
from localization.perspective import HomographyError
from ui.live_engine import LiveOptions, RadarLiveEngine


class FakeCamera:
    """测试用真实相机替身：不做任何模拟检测，只返回固定尺寸帧。"""

    def __init__(self) -> None:
        self.is_open = False
        self.closed = False
        self.reads = 0
        self.last_frame_id: int | None = None
        self.last_timestamp_s: float | None = None
        self.fps = 30.0
        self.loop = False

    def open(self) -> None:
        self.is_open = True

    def read(self, timeout_s: float = 1.0) -> np.ndarray:
        if not self.is_open:
            raise RuntimeError("相机尚未打开")
        self.last_frame_id = self.reads
        self.last_timestamp_s = self.reads / 30.0
        self.reads += 1
        return np.zeros((1024, 1280, 3), dtype=np.uint8)

    def close(self) -> None:
        self.is_open = False
        self.closed = True

    def get_metadata(self) -> dict:
        return {
            "camera_mode": "mindvision",
            "device": {
                "friendly_name": "Fake MindVision Camera",
                "serial": "048170110020",
            },
            "output_format": "BGR8",
            "image_size": [1280, 1024],
            "fps": 30.0,
        }


class FakeDetector:
    """测试用双层检测替身，输出单个红色机器人目标。"""

    def detect(self, image: np.ndarray) -> SimpleNamespace:
        armor = ArmorDetection(
            bbox_xyxy=(140.0, 120.0, 160.0, 140.0),
            confidence=0.95,
            robot_id="R3",
            class_name="R3",
            simulated=False,
        )
        vehicle = VehicleDetection(
            bbox_xyxy=(100.0, 100.0, 200.0, 200.0),
            confidence=0.99,
            armor_candidates=[armor],
            class_name="car",
            simulated=False,
        )
        return SimpleNamespace(vehicles=[vehicle], simulated=False)


class FakeVehicleModel:
    """不加载 PyTorch 权重，用于验证前端只构建车辆模型。"""

    def __init__(
        self,
        weights,
        input_size,
        class_names,
        **kwargs,
    ) -> None:
        self.weights = Path(weights)
        self.input_size = tuple(input_size)
        self.class_names = list(class_names)
        self.kwargs = dict(kwargs)
        self.device_name = str(kwargs.get("device", "cpu"))

    def detect(self, image: np.ndarray) -> list[VehicleDetection]:
        del image
        return [
            VehicleDetection(
                bbox_xyxy=(100.0, 100.0, 200.0, 200.0),
                confidence=0.99,
                class_name="car",
            )
        ]


class RadarLiveEngineTests(unittest.TestCase):
    def test_real_camera_path_without_homography_does_not_invent_coordinates(
        self,
    ) -> None:
        camera = FakeCamera()
        engine = RadarLiveEngine(
            LiveOptions(source="mindvision"),
            camera_factory=lambda: camera,
            detector_factory=lambda: None,
        )
        try:
            engine.open()
            events = engine.startup_events
            self.assertTrue(
                any("真实相机已连接" in message for _, message in events)
            )
            self.assertTrue(
                any("单应性未就绪" in message for _, message in events)
            )
            frame = engine.step()
            self.assertFalse(frame.stats["simulated"])
            self.assertFalse(frame.stats["homography_valid"])
            self.assertFalse(frame.stats["detector_ready"])
            self.assertEqual(frame.stats["located_target_count"], 0)
            self.assertEqual(frame.camera_image.shape, (1024, 1280, 3))
            self.assertEqual(frame.targets, [])
            self.assertEqual(frame.histories, {})
        finally:
            engine.close()
        self.assertTrue(camera.closed)

    def test_real_camera_detection_tracking_and_world_localization(self) -> None:
        bundle = load_config_bundle()
        geometry_id = "88c1a0fd22b4b6045769d048c80bd49a6888683176d2a919e467bdb073b58c69"
        homography_mapping = {
            "schema": "miniradar.homography.v1",
            "valid": True,
            "simulated": False,
            "validation_confirmed": True,
            "geometry_id": geometry_id,
            "transform": "image_px_to_world_m",
            "image_size": [1280, 1024],
            "map_size": [8.0, 8.0],
            "H": [
                [8.0 / 1280.0, 0.0, 0.0],
                [0.0, -8.0 / 1024.0, 8.0],
                [0.0, 0.0, 1.0],
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            homography_path = Path(directory) / "homography.yaml"
            homography_path.write_text(
                yaml.safe_dump(homography_mapping, allow_unicode=True),
                encoding="utf-8",
            )
            camera = FakeCamera()
            engine = RadarLiveEngine(
                LiveOptions(
                    source="mindvision",
                    homography_path=homography_path,
                ),
                bundle=bundle,
                camera_factory=lambda: camera,
                detector_factory=lambda: FakeDetector(),
            )
            try:
                engine.open()
                frames = [engine.step() for _ in range(3)]
                last = frames[-1]
                self.assertTrue(last.stats["homography_valid"])
                self.assertTrue(last.stats["detector_ready"])
                self.assertEqual(last.stats["located_target_count"], 1)
                self.assertEqual(len(last.targets), 1)
                target = last.targets[0]
                self.assertEqual(target["robot_id"], "R3")
                self.assertEqual(target["lifecycle"], "confirmed")
                np.testing.assert_allclose(
                    target["xy_m"],
                    (0.9375, 6.4375),
                    atol=1e-6,
                )
                self.assertTrue(target["measurement_accepted"])
                self.assertTrue(last.histories)
                self.assertTrue(
                    any("发现目标" in message for frame in frames for _, message in frame.events)
                )
            finally:
                engine.close()
            self.assertTrue(camera.closed)

    def test_camera_open_failure_is_not_replaced_by_synthetic_source(self) -> None:
        def failing_camera() -> FakeCamera:
            raise RuntimeError("未发现 MindVision 相机")

        engine = RadarLiveEngine(
            LiveOptions(source="mindvision"),
            camera_factory=failing_camera,
            detector_factory=lambda: None,
        )
        with self.assertRaises(RuntimeError):
            engine.open()

    def test_vehicle_only_detector_skips_armor_model_and_filters_to_car(self) -> None:
        with (
            mock.patch("detector.detector.VehicleDetector", FakeVehicleModel),
            mock.patch(
                "detector.detector.ArmorDetector",
                side_effect=AssertionError("前端不应加载装甲板模型"),
            ),
        ):
            detector = VehicleOnlyDetector.from_config(
                "config/detector.yaml",
                device="cpu",
            )
            result = detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))
        self.assertEqual(detector.detector_mode, "vehicle_only")
        self.assertEqual(detector.device_name, "cpu")
        self.assertEqual(
            detector.vehicle_detector.weights.name,
            "car.pt",
        )
        self.assertEqual(
            detector.vehicle_detector.kwargs["target_classes"],
            ["car"],
        )
        self.assertEqual(len(result.vehicles), 1)
        self.assertEqual(result.vehicles[0].class_name, "car")
        self.assertEqual(result.armor_count, 0)
        self.assertEqual(result.metadata["mode"], "vehicle_only")

    def test_live_frontend_defaults_to_vehicle_only_detector(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            camera = FakeCamera()
            with (
                mock.patch("detector.detector.VehicleDetector", FakeVehicleModel),
                mock.patch(
                    "detector.detector.ArmorDetector",
                    side_effect=AssertionError("前端不应加载装甲板模型"),
                ),
            ):
                engine = RadarLiveEngine(
                    LiveOptions(
                        source="mindvision",
                        homography_path=Path(directory) / "missing.yaml",
                    ),
                    camera_factory=lambda: camera,
                )
                try:
                    engine.open()
                    self.assertIsInstance(
                        engine.detector,
                        VehicleOnlyDetector,
                    )
                    self.assertEqual(engine.detector_mode, "vehicle_only")
                    self.assertTrue(
                        any(
                            "仅识别车辆" in message
                            for _, message in engine.startup_events
                        )
                    )
                    frame = engine.step()
                    self.assertTrue(frame.stats["detector_ready"])
                    self.assertEqual(frame.stats["detector_mode"], "vehicle_only")
                    self.assertEqual(len(frame.targets), 1)
                    self.assertIsNone(frame.targets[0]["robot_id"])
                finally:
                    engine.close()
                self.assertTrue(camera.closed)

    def test_four_point_calibration_persists_and_hot_loads(self) -> None:
        correspondences = [
            {"image_px": [0.0, 0.0], "world_xy_m": [0.0, 8.0]},
            {"image_px": [1280.0, 0.0], "world_xy_m": [8.0, 8.0]},
            {"image_px": [1280.0, 1024.0], "world_xy_m": [8.0, 0.0]},
            {"image_px": [0.0, 1024.0], "world_xy_m": [0.0, 0.0]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            homography_path = Path(directory) / "homography.yaml"
            camera = FakeCamera()
            engine = RadarLiveEngine(
                LiveOptions(
                    source="mindvision",
                    homography_path=homography_path,
                ),
                camera_factory=lambda: camera,
                detector_factory=lambda: FakeDetector(),
            )
            try:
                engine.open()
                first = engine.step()
                self.assertFalse(first.stats["homography_valid"])
                homography, saved_path = engine.calibrate_homography(
                    correspondences
                )
                self.assertEqual(saved_path, homography_path)
                self.assertTrue(homography_path.is_file())
                self.assertTrue(homography.valid)
                self.assertFalse(homography.validation_confirmed)
                self.assertEqual(
                    homography.calibration_method,
                    "field_four_point",
                )
                document = yaml.safe_load(
                    homography_path.read_text(encoding="utf-8")
                )
                self.assertTrue(document["valid"])
                self.assertFalse(document["validation_confirmed"])
                self.assertEqual(document["calibration_method"], "field_four_point")
                self.assertEqual(len(document["correspondences"]), 4)

                second = engine.step()
                self.assertTrue(second.stats["homography_valid"])
                self.assertEqual(
                    second.stats["homography_method"],
                    "field_four_point",
                )
                self.assertEqual(second.stats["located_target_count"], 1)
                np.testing.assert_allclose(
                    second.targets[0]["xy_m"],
                    (0.9375, 6.4375),
                    atol=1e-6,
                )
                reloaded_engine = RadarLiveEngine(
                    LiveOptions(
                        source="mindvision",
                        homography_path=homography_path,
                    ),
                    camera_factory=lambda: FakeCamera(),
                    detector_factory=lambda: None,
                )
                try:
                    reloaded_engine.open()
                    self.assertIsNotNone(reloaded_engine.homography)
                    self.assertTrue(reloaded_engine.step().stats["homography_valid"])
                finally:
                    reloaded_engine.close()

                degenerate = [
                    {"image_px": [100.0, 100.0], "world_xy_m": [1.0, 1.0]},
                    {"image_px": [400.0, 100.0], "world_xy_m": [2.0, 2.0]},
                    {"image_px": [700.0, 100.0], "world_xy_m": [3.0, 5.0]},
                    {"image_px": [900.0, 500.0], "world_xy_m": [5.0, 7.0]},
                ]
                before = homography_path.read_bytes()
                with self.assertRaises(HomographyError):
                    engine.calibrate_homography(degenerate)
                self.assertEqual(homography_path.read_bytes(), before)
                self.assertTrue(engine.step().stats["homography_valid"])
            finally:
                engine.close()


if __name__ == "__main__":
    unittest.main()
