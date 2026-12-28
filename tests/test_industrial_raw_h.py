from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

import camera as camera_module
import detector as detector_module
import main as main_module
from core.config import PROJECT_ROOT, load_synthetic_config
from core.runtime import CapturedFrame, IndustrialRealtimeProcessor
from core.types import VehicleDetection


def _raw_h_config_dir(tmp_path: Path) -> Path:
    target = tmp_path / "config"
    shutil.copytree(PROJECT_ROOT / "config", target)
    synthetic = load_synthetic_config()
    homography = {
        "schema": "miniradar.homography.v1",
        "valid": False,
        "simulated": False,
        "H": synthetic.homography.H.tolist(),
        "geometry_id": "raw:1280x720",
        "image_size": [1280, 720],
        "map_size": [8.0, 8.0],
        "origin": "bottom_left",
        "correspondences": list(synthetic.homography.correspondences),
        "validation_points": [],
        "validation_confirmed": False,
    }
    (target / "homography.yaml").write_text(
        yaml.safe_dump(homography, sort_keys=False),
        encoding="utf-8",
    )
    return target


def test_industrial_raw_h_maps_real_detection_without_intrinsics(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config_dir = _raw_h_config_dir(tmp_path)

    class StubCamera:
        def __init__(self, *args, **kwargs) -> None:
            pass

    class StubDetector:
        @classmethod
        def from_files(cls, *args, **kwargs):
            return cls()

        def detect(self, _frame):
            # 底边中心 (640, 193.902) 经 synthetic H 映射到 (4, 6) m。
            return [
                VehicleDetection(
                    bbox_xyxy=(600.0, 150.0, 680.0, 193.902439),
                    confidence=0.95,
                    armor_candidates=[],
                )
            ]

    monkeypatch.setattr(camera_module, "MindVisionCamera", StubCamera)
    monkeypatch.setattr(detector_module, "Detector", StubDetector)

    processor = IndustrialRealtimeProcessor(
        config_dir=config_dir,
        record_path=None,
    )
    try:
        snapshot = processor.process(
            CapturedFrame(
                frame_id=0,
                timestamp_s=0.0,
                image_bgr=np.zeros((720, 1280, 3), dtype=np.uint8),
            )
        )
    finally:
        processor.close()

    assert snapshot.status.mode == "raw_homography_realtime"
    assert snapshot.status.calibration_status == "raw_homography_unconfirmed"
    assert len(snapshot.vehicles) == 1
    assert len(snapshot.tracks) == 1
    assert len(snapshot.measurements) == 1
    assert snapshot.measurements[0].valid is True
    assert snapshot.measurements[0].xy_m is not None
    assert snapshot.measurements[0].xy_m[0] == pytest.approx(4.0, abs=1e-3)
    assert snapshot.measurements[0].xy_m[1] == pytest.approx(6.0, abs=1e-3)
    assert len(snapshot.targets) == 1
    assert snapshot.targets[0].xy_m[0] == pytest.approx(4.0, abs=1e-2)
    assert snapshot.targets[0].xy_m[1] == pytest.approx(6.0, abs=1e-2)
    assert snapshot.status.target_count == 1


def test_main_allows_verified_raw_h_without_intrinsics(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config_dir = _raw_h_config_dir(tmp_path)
    called = {}

    def fake_dashboard(args, **kwargs):
        called["source"] = args.source
        called["frames"] = kwargs["frames"]
        return 0

    monkeypatch.setattr(main_module, "_run_dashboard", fake_dashboard)
    code = main_module.main(
        [
            "--source",
            "industrial",
            "--config-dir",
            str(config_dir),
            "--frames",
            "1",
        ]
    )
    assert code == 0
    assert called == {"source": "industrial", "frames": 1}
