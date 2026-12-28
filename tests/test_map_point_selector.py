from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from camera import SyntheticCamera
from core.config import load_synthetic_config
from core.types import TrackState, VehicleDetection
from tool.map_generator.main import generate_map
from tool.map_point_selector.detection import DetectionPreview, LiveDetectionWorker
from tool.map_point_selector.gui import PointSelector


def _selector() -> PointSelector:
    config = load_synthetic_config()
    image = SyntheticCamera(
        width=1280,
        height=720,
        annotate=False,
    ).render_frame(0)
    map_image = generate_map(8.0, 8.0, 100, 1.0)
    return PointSelector(
        image,
        map_image,
        8.0,
        8.0,
        ransac_threshold_m=0.05,
        max_error_m=0.02,
    )


def _pair(selector: PointSelector, image_px, world_xy) -> None:
    selector.points.select_image(image_px)
    selector.points.select_world(world_xy)


def test_selector_fits_h_live_at_fourth_pair_and_keeps_validation_independent() -> None:
    selector = _selector()
    assert selector.points.pairs == []
    assert selector.H is None
    assert selector.left.image is selector.map_image  # 左侧地图
    assert selector.right.image is selector.image  # 右侧实际相机观测
    corners = [
        ((300.0, 650.0), (0.0, 0.0)),
        ((980.0, 650.0), (8.0, 0.0)),
        ((850.0, 100.0), (8.0, 8.0)),
        ((430.0, 100.0), (0.0, 8.0)),
    ]
    for index, (image_px, world_xy) in enumerate(corners):
        _pair(selector, image_px, world_xy)
        selector.fit()
        assert (selector.H is not None) is (index == 3)
    assert selector.H is not None
    assert selector.inliers == [0, 1, 2, 3]
    assert selector.fit_max_error_m is not None
    assert selector.fit_max_error_m < 1e-6
    refreshed = SyntheticCamera(
        width=1280,
        height=720,
        annotate=False,
    ).render_frame(1)
    selector.update_image(refreshed)
    assert selector.H is not None and selector.inliers == [0, 1, 2, 3]

    # 进入独立验证模式后，新增点不参与 H 重新拟合。
    fitted = selector.H.copy()
    validation_button = next(
        button
        for button in selector.button_layout()
        if button["key"] == "validation"
    )
    selector.on_mouse(
        cv2.EVENT_LBUTTONDOWN,
        (validation_button["x1"] + validation_button["x2"]) // 2,
        (validation_button["y1"] + validation_button["y2"]) // 2,
        0,
        None,
    )
    assert selector.points.mode == "validation"
    _pair(selector, (640.0, 193.902439), (4.0, 6.0))
    assert selector.update_validation() is True
    assert np.allclose(selector.H, fitted)
    confirm_button = next(
        button
        for button in selector.button_layout()
        if button["key"] == "confirm"
    )
    selector.on_mouse(
        cv2.EVENT_LBUTTONDOWN,
        (confirm_button["x1"] + confirm_button["x2"]) // 2,
        (confirm_button["y1"] + confirm_button["y2"]) // 2,
        0,
        None,
    )
    assert selector.confirmed is True
    assert selector.validation_max_error_m is not None
    assert selector.validation_max_error_m < 1e-5
    rendered = selector.render()
    assert rendered.shape == (828, 1600, 3)
    assert "已确认" in selector.message
    save_button = next(
        button
        for button in selector.button_layout()
        if button["key"] == "save"
    )
    selector.on_mouse(
        cv2.EVENT_LBUTTONDOWN,
        (save_button["x1"] + save_button["x2"]) // 2,
        (save_button["y1"] + save_button["y2"]) // 2,
        0,
        None,
    )
    assert selector.accepted is True
    assert selector.should_exit is True
    fit_button = selector.button_layout()[0]
    selector.on_mouse(
        cv2.EVENT_MOUSEMOVE,
        (fit_button["x1"] + fit_button["x2"]) // 2,
        (fit_button["y1"] + fit_button["y2"]) // 2,
        0,
        None,
    )
    assert "计算或更新 H" in selector.hover_description


def test_point_manager_undo_reset_and_validation_requires_four_fit_points() -> None:
    selector = _selector()
    _pair(selector, (300, 650), (0, 0))
    selector.points.toggle_mode()
    assert selector.points.mode == "calibration"
    _pair(selector, (980, 650), (8, 0))
    _pair(selector, (850, 100), (8, 8))
    _pair(selector, (430, 100), (0, 8))
    selector.points.toggle_mode()
    assert selector.points.mode == "validation"
    _pair(selector, (600, 300), (3, 3))
    assert len(selector.points.validation_pairs) == 1
    selector.points.undo()
    assert selector.points.validation_pairs == []
    selector.points.reset()
    assert selector.points.pairs == [] and selector.points.mode == "calibration"


def test_map_selector_main_writes_computed_h_even_before_validation(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    from core.config import PROJECT_ROOT
    from tool.map_point_selector import main as selector_main

    config = load_synthetic_config()
    image_path = tmp_path / "camera.png"
    image = SyntheticCamera(width=1280, height=720, annotate=False).render_frame(0)
    assert cv2.imwrite(str(image_path), image)
    corners = [
        {"image_px": [300.0, 650.0], "world_xy_m": [0.0, 0.0]},
        {"image_px": [980.0, 650.0], "world_xy_m": [8.0, 0.0]},
        {"image_px": [850.0, 100.0], "world_xy_m": [8.0, 8.0]},
        {"image_px": [430.0, 100.0], "world_xy_m": [0.0, 8.0]},
    ]

    class FakeSelector:
        def __init__(self, *args, **kwargs) -> None:
            self.accepted = True
            self.points = type(
                "Points",
                (),
                {"validation_pairs": []},
            )()

        def run(self) -> dict:
            return {
                "correspondences": corners,
                "validation_points": [],
                "H": np.asarray(config.homography.H),
                "inliers": [0, 1, 2, 3],
                "fit_mean_error_m": 1e-7,
                "fit_max_error_m": 1e-6,
                "validation_mean_error_m": None,
                "validation_max_error_m": None,
                "confirmed": False,
                "n_fit_points": 4,
                "n_validation_points": 0,
            }

    monkeypatch.setattr(selector_main, "PointSelector", FakeSelector)
    output = tmp_path / "homography.yaml"
    code = selector_main.main(
        [
            "--image",
            str(image_path),
            "--map",
            str(PROJECT_ROOT / "assets/maps/field.png"),
            "--output",
            str(output),
        ]
    )
    assert code == 0
    assert output.is_file()
    from core.config import load_homography_config

    loaded = load_homography_config(output)
    assert loaded.valid is False
    assert loaded.H is not None and np.allclose(loaded.H, config.homography.H)
    assert len(loaded.correspondences) == 4
    assert loaded.metadata["fit_statistics"]["fit_point_count"] == 4
    assert "H 已计算" in capsys.readouterr().out


def test_selector_run_refreshes_live_camera_frames(monkeypatch) -> None:
    selector = _selector()
    camera = SyntheticCamera(width=1280, height=720, annotate=False)
    calls = {"imshow": 0, "wait": 0}

    def fake_imshow(_window, _image):
        calls["imshow"] += 1
        if calls["imshow"] == 2:
            selector._last_periodic_log_at = time.monotonic() - 2.0
        if calls["imshow"] >= 3:
            selector.should_exit = True

    def fake_wait_key(_delay):
        calls["wait"] += 1
        return -1

    monkeypatch.setattr(cv2, "namedWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr(cv2, "resizeWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda *args, **kwargs: None)
    monkeypatch.setattr(cv2, "imshow", fake_imshow)
    monkeypatch.setattr(cv2, "waitKey", fake_wait_key)
    monkeypatch.setattr(cv2, "destroyWindow", lambda *args, **kwargs: None)

    frame_ids = iter(range(10))

    def provider():
        return camera.render_frame(next(frame_ids))

    selector.run(frame_provider=provider)
    assert calls["imshow"] == 3
    assert selector.live_mode is True
    assert selector.live_fps is not None
    assert np.array_equal(selector.image, camera.render_frame(2))
    assert any("实时：" in line for line in selector.logs)


def test_selector_overlays_vehicle_detection_on_live_map() -> None:
    selector = _selector()
    corners = [
        ((300.0, 650.0), (0.0, 0.0)),
        ((980.0, 650.0), (8.0, 0.0)),
        ((850.0, 100.0), (8.0, 8.0)),
        ((430.0, 100.0), (0.0, 8.0)),
    ]
    for image_px, world_xy in corners:
        _pair(selector, image_px, world_xy)
    assert selector.fit() is True

    vehicle = VehicleDetection(
        bbox_xyxy=(600.0, 150.0, 680.0, 193.902439),
        confidence=0.95,
    )
    track = TrackState(
        track_id=1,
        bbox_xyxy=vehicle.bbox_xyxy,
        robot_id="R3",
        matched_this_frame=True,
        age=3,
        missed_time_s=0.0,
        hits=3,
        lifecycle="confirmed",
    )
    selector.set_detection_preview(
        DetectionPreview(
            frame_id=1,
            timestamp_s=0.1,
            vehicles=(vehicle,),
            tracks=(track,),
            vehicle_for_track={1: 0},
            detection_fps=5.0,
            processing_ms=20.0,
        )
    )
    assert len(selector.detection_targets) == 1
    target = selector.detection_targets[0]
    assert target.track_id == 1 and target.robot_id == "R3"
    assert target.xy_m[0] == pytest.approx(4.0, abs=1e-2)
    assert target.xy_m[1] == pytest.approx(6.0, abs=1e-2)
    rendered = selector.render()
    assert rendered.shape == (828, 1600, 3)


def test_live_detection_worker_runs_in_background() -> None:
    class StubDetector:
        def detect(self, _image):
            return [
                VehicleDetection((10.0, 10.0, 90.0, 70.0), 0.9)
            ]

    class Targets:
        targets: dict = {}

    class StubTracker:
        def __init__(self) -> None:
            self.targets = Targets()
            self.last_association = None

        def update(self, detections, timestamp_s, frame_id=None):
            return [
                TrackState(
                    track_id=1,
                    bbox_xyxy=detections[0].bbox_xyxy,
                    robot_id=None,
                    matched_this_frame=True,
                    age=1,
                    missed_time_s=0.0,
                    hits=1,
                    lifecycle="tentative",
                )
            ]

    worker = LiveDetectionWorker(
        detector=StubDetector(),
        tracker=StubTracker(),
        queue_size=1,
    )
    worker.start()
    try:
        worker.submit(
            frame_id=3,
            timestamp_s=0.1,
            image_bgr=np.zeros((100, 120, 3), dtype=np.uint8),
        )
        deadline = time.monotonic() + 2.0
        preview = None
        while time.monotonic() < deadline:
            preview = worker.latest()
            if preview is not None:
                break
            time.sleep(0.01)
        assert preview is not None
        assert preview.frame_id == 3
        assert len(preview.vehicles) == 1
        assert preview.tracks[0].track_id == 1
    finally:
        worker.close()
