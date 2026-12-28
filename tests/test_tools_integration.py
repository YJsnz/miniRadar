from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.config import PROJECT_ROOT


def test_tracker_test_demo_really_uses_subject_tracker(capsys) -> None:
    from tool.tracker_test.main import main, simulate_demo

    records, camera = simulate_demo(
        8,
        inject_miss_every=5,
        miss_length=2,
    )
    assert camera.image_size == (1280, 720)
    assert records[2][0]["lifecycle"] == "confirmed"
    assert records[5][1]["lifecycle"] == "lost"
    assert records[5][1]["matched_this_frame"] is False
    assert records[7][1]["lifecycle"] == "confirmed"
    assert any(
        item["association_cost"] is not None
        for frame in records.values()
        for item in frame
    )

    code = main(
        [
            "--demo",
            "--frames",
            "4",
            "--headless",
            "--inject-miss-every",
            "0",
        ]
    )
    assert code == 0
    output = capsys.readouterr().out
    assert "主体 MultiObjectTracker" in output
    assert "states=[" in output


def test_detector_test_runs_real_models_from_config(tmp_path: Path, capsys) -> None:
    pytest.importorskip("torch")
    vehicle = PROJECT_ROOT / "assets/weights/vehicle/car.pt"
    armor = PROJECT_ROOT / "assets/weights/armor/armor.pt"
    if not vehicle.is_file() or not armor.is_file():
        pytest.skip("YOLOv5 权重未提供")

    image_path = tmp_path / "blank.png"
    assert cv2.imwrite(
        str(image_path),
        np.full((120, 160, 3), 114, dtype=np.uint8),
    )
    from tool.detector_test.main import main

    code = main(
        [
            "--image",
            str(image_path),
            "--headless",
            "--device",
            "cpu",
            "--config",
            str(PROJECT_ROOT / "config/detector.yaml"),
        ]
    )
    assert code == 0
    output = capsys.readouterr().out
    assert "检测执行=是" in output
    assert "inference_ms=" in output


def test_trajectory_replay_reuses_evaluation_and_guards_no_truth(
    tmp_path: Path,
    capsys,
) -> None:
    source = tmp_path / "trace.jsonl"
    rows = [
        {
            "frame_id": index,
            "timestamp_s": index * 0.1,
            "track_id": 1,
            "estimated_x_m": 1.0 + index * 0.1,
            "estimated_y_m": 2.0,
            "raw_x_m": 1.0 + index * 0.1,
            "raw_y_m": 2.0,
            "truth_source": "none",
        }
        for index in range(5)
    ]
    source.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    report = tmp_path / "evaluation.json"
    from tool.trajectory_replay.main import main

    code = main([str(source), "--report", str(report)])
    assert code == 0
    output = capsys.readouterr().out
    assert "缺少可信参考真值" in output
    metrics = json.loads(report.read_text(encoding="utf-8"))
    assert metrics["absolute_position_metrics_available"] is False
    assert metrics["position_rmse_m"] is None


def test_benchmark_tool_evaluates_records_and_reports_no_truth(
    tmp_path: Path,
    capsys,
) -> None:
    source = tmp_path / "notruth.jsonl"
    row = {
        "frame_id": 0,
        "timestamp_s": 0.0,
        "track_id": 1,
        "estimated_x_m": 2.0,
        "estimated_y_m": 2.0,
        "truth_source": "none",
        "total_ms": 12.0,
    }
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    report = tmp_path / "benchmark.json"
    from tool.benchmark.main import main

    code = main(["--records", str(source), "--output", str(report)])
    assert code == 0
    output = capsys.readouterr().out
    assert "绝对定位误差不可用" in output
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["metrics"]["position_rmse_m"] is None


def test_kalman_debug_tool_uses_world_filter(tmp_path: Path, capsys) -> None:
    output = tmp_path / "kalman.csv"
    plot = tmp_path / "kalman.png"
    from tool.kalman_debug.main import main

    code = main(
        [
            "--simulate",
            "--frames",
            "16",
            "--outlier-every",
            "8",
            "--occlusion-every",
            "8",
            "--occlusion-length",
            "6",
            "--output",
            str(output),
            "--plot",
            str(plot),
        ]
    )
    assert code == 0
    assert output.is_file() and plot.is_file()
    parameter = output.with_suffix(".parameters.json")
    payload = json.loads(parameter.read_text(encoding="utf-8"))
    assert payload["filter_applied"] is True
    assert "WorldKalman 已应用" in capsys.readouterr().out
