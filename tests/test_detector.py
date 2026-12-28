from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from camera import SyntheticCamera, SyntheticVehicle
from core.config import PROJECT_ROOT, load_detector_config, load_synthetic_config
from core.types import ArmorDetection, VehicleDetection
from detector import Detector, SyntheticDetector, YoloV5Detector
from detector.armor import ArmorDetector
from detector.roi import (
    LetterboxTransform,
    crop_roi,
    letterbox,
    map_roi_box_to_frame,
)
from detector.yolov5 import load_yolov5_checkpoint
from detector.vehicle import VehicleDetector


def test_letterbox_is_invertible_on_non_square_image() -> None:
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    padded, ratio, padding = letterbox(image, (640, 640), stride=32)
    assert padded.shape == (640, 640, 3)
    assert ratio == pytest.approx(1.0)
    assert padding == pytest.approx((0.0, 80.0))

    transform = LetterboxTransform(
        source_hw=(480, 640),
        target_hw=(640, 640),
        ratio=ratio,
        padding=padding,
    )
    boxes = np.asarray([[10.0, 20.0, 110.0, 220.0]])
    target = transform.boxes_to_target(boxes)
    assert target[0].tolist() == pytest.approx([10.0, 100.0, 110.0, 300.0])
    assert transform.boxes_to_source(target) == pytest.approx(boxes)


def test_roi_crop_empty_handling_clipping_and_global_mapping() -> None:
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    crop = crop_roi(frame, (-10.0, 20.0, 50.2, 90.8), margin_px=2)
    assert crop is not None
    assert (crop.x1, crop.y1, crop.x2, crop.y2) == (0, 18, 53, 93)
    assert crop.image.shape == (75, 53, 3)
    assert crop_roi(frame, (300.0, 300.0, 400.0, 400.0)) is None
    assert crop_roi(frame, (20.0, 30.0, 20.0, 40.0)) is None

    mapped = map_roi_box_to_frame((2.0, 3.0, 60.0, 80.0), crop, (200, 100))
    assert mapped == pytest.approx((2.0, 21.0, 53.0, 93.0))
    assert map_roi_box_to_frame((60.0, 3.0, 80.0, 80.0), crop, (200, 100)) is None


def test_yolov5_postprocess_applies_class_aware_nms_and_mapping() -> None:
    detector = object.__new__(YoloV5Detector)
    detector.class_names = ["car", "armor"]
    detector._target_ids = [0, 1]
    detector.confidence_threshold = 0.25
    detector.nms_iou_threshold = 0.45
    detector.max_detections = 20
    detector.input_size = (640, 640)
    detector.device = torch.device("cpu")

    # 两行同类别重叠框应被 NMS 抑制；不同类别同位置框应保留。
    rows = [
        [100.0, 100.0, 40.0, 40.0, 0.90, 0.90, 0.05],
        [101.0, 100.0, 40.0, 40.0, 0.80, 0.80, 0.05],
        [100.0, 100.0, 40.0, 40.0, 0.70, 0.05, 0.90],
        [300.0, 300.0, 30.0, 30.0, 0.10, 0.10, 0.10],
    ]
    prediction = torch.tensor(rows, dtype=torch.float32)
    identity = LetterboxTransform(
        source_hw=(640, 480),
        target_hw=(640, 480),
        ratio=1.0,
        padding=(0.0, 0.0),
    )
    result = detector._postprocess(
        prediction,
        transforms=[identity],
        source_size=(640, 480),
    )
    assert [item.class_name for item in result] == ["car", "armor"]
    assert [item.class_id for item in result] == [0, 1]
    assert result[0].confidence == pytest.approx(0.81)
    assert result[1].confidence == pytest.approx(0.63)
    assert result[0].bbox_xyxy == pytest.approx((80.0, 80.0, 120.0, 120.0))


def test_synthetic_detector_is_deterministic_and_weight_independent() -> None:
    config = load_synthetic_config()
    vehicles = [
        SyntheticVehicle(
            item.ground_truth_id,
            item.robot_id,
            item.start_xy_m,
            item.velocity_mps,
        )
        for item in config.detection.targets
    ]
    camera = SyntheticCamera(
        width=config.camera.width,
        height=config.camera.height,
        fps=config.camera.fps,
        seed=config.camera.seed,
        vehicles=vehicles,
    )
    image = camera.render_frame(12)
    first = SyntheticDetector(config)
    second = SyntheticDetector(config)
    result1 = first.detect(image, frame_id=12)
    result2 = second.detect(image, frame_id=12)

    assert first.simulated is True
    assert first.model_format == "analytic_ground_truth"
    assert first.weights is None
    assert first.model_paths == ()
    assert result1 == result2
    assert [item.robot_id for vehicle in result1 for item in vehicle.armor_candidates] == [
        "R3",
        "R4",
    ]
    expected = camera.ground_truth_boxes(12)
    assert [vehicle.bbox_xyxy for vehicle in result1] == [
        item.bbox_xyxy for item in expected
    ]
    for vehicle in result1:
        x1, y1, x2, y2 = vehicle.bbox_xyxy
        for armor in vehicle.armor_candidates:
            ax1, ay1, ax2, ay2 = armor.bbox_xyxy
            assert x1 <= ax1 < ax2 <= x2
            assert y1 <= ay1 < ay2 <= y2
    assert first.draw(image, result1).shape == image.shape
    with pytest.raises(ValueError, match="模拟帧尺寸"):
        first.detect(np.zeros((10, 10, 3), dtype=np.uint8), frame_id=0)


def test_two_stage_detector_maps_roi_armor_and_skips_empty_roi() -> None:
    class StubVehicle(VehicleDetector):
        def __init__(self) -> None:
            pass

        def detect(self, frame_bgr: np.ndarray) -> list[VehicleDetection]:
            return [
                VehicleDetection((10.0, 10.0, 100.0, 100.0), 0.9),
                VehicleDetection((300.0, 300.0, 400.0, 400.0), 0.8),
            ]

    class StubArmor(ArmorDetector):
        margin_ratio = 0.0

        def __init__(self) -> None:
            self.calls = 0

        def detect(self, roi_bgr: np.ndarray) -> list[ArmorDetection]:
            self.calls += 1
            return [ArmorDetection((5.0, 10.0, 25.0, 30.0), "R3", 0.8)]

    armor = StubArmor()
    detector = Detector(StubVehicle(), armor)
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    result = detector.detect(image)

    assert armor.calls == 1  # 第二个框与画面无交集，空 ROI 被跳过
    assert len(result) == 2
    assert result[0].armor_candidates == [
        ArmorDetection((15.0, 20.0, 35.0, 40.0), "R3", 0.8)
    ]
    assert result[1].armor_candidates == []


def test_real_yolov5_checkpoints_load_and_run_actual_inference() -> None:
    vehicle = PROJECT_ROOT / "assets/weights/vehicle/car.pt"
    armor = PROJECT_ROOT / "assets/weights/armor/armor.pt"
    if not vehicle.is_file() or not armor.is_file():
        pytest.skip("YOLOv5 权重文件未提供")

    vehicle_model = load_yolov5_checkpoint(vehicle)
    armor_model = load_yolov5_checkpoint(armor)
    assert vehicle_model.names == ["car", "armor", "ignore", "watcher", "base"]
    assert armor_model.names == [
        "B1", "B2", "B3", "B4", "B5", "B7",
        "R1", "R2", "R3", "R4", "R5", "R7",
    ]

    detector = Detector.from_files(
        vehicle,
        armor,
        load_detector_config(),
        device="cpu",
    )
    blank = np.full((480, 640, 3), 114, dtype=np.uint8)
    result = detector.detect(blank)
    assert isinstance(result, list)
    assert all(isinstance(item, VehicleDetection) for item in result)

    # 即使输入没有车辆，也实际执行第二层模型前向，验证独立 ROI 推理路径。
    armor_results = detector.armor_detector.detect(blank[100:300, 200:400])
    assert isinstance(armor_results, list)
