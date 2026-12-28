from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from camera import SyntheticCamera
from core.pipeline import FoundationPipeline, PipelineError
from core.types import FramePacket


def _pipeline() -> FoundationPipeline:
    camera = SyntheticCamera(width=320, height=180, fps=10.0)
    return FoundationPipeline(
        source_id="synthetic",
        geometry_id=camera.geometry_id,
        simulated_input=True,
        expected_image_size=(320, 180),
    )


def test_headless_foundation_run_is_deterministic(tmp_path: Path) -> None:
    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"

    summary1 = _pipeline().run(
        SyntheticCamera(width=320, height=180, fps=10.0),
        frame_count=5,
        fps=10.0,
        deterministic_timestamps=True,
        record_path=first_path,
    )
    summary2 = _pipeline().run(
        SyntheticCamera(width=320, height=180, fps=10.0),
        frame_count=5,
        fps=10.0,
        deterministic_timestamps=True,
        record_path=second_path,
    )

    assert summary1.to_dict() == summary2.to_dict()
    assert summary1.frame_count == 5
    assert summary1.first_timestamp_s == 0.0
    assert summary1.last_timestamp_s == pytest.approx(0.4)
    assert first_path.read_bytes() == second_path.read_bytes()
    rows = [
        json.loads(line)
        for line in first_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["frame_id"] for row in rows] == list(range(5))
    assert all(row["algorithm_stage"] == "foundation_only" for row in rows)
    assert all(row["algorithm_results_available"] is False for row in rows)
    assert all(len(row["image_sha256"]) == 64 for row in rows)


def test_pipeline_rejects_non_monotonic_time_and_geometry_mismatch() -> None:
    pipeline = _pipeline()
    image = np.zeros((180, 320, 3), dtype=np.uint8)
    pipeline.process_frame(
        FramePacket(0, 0.0, image, "synthetic", pipeline.geometry_id)
    )
    with pytest.raises(PipelineError, match="timestamp_s"):
        pipeline.process_frame(
            FramePacket(1, 0.0, image, "synthetic", pipeline.geometry_id)
        )

    wrong_geometry = _pipeline()
    with pytest.raises(PipelineError, match="geometry_id"):
        wrong_geometry.process_frame(
            FramePacket(0, 0.0, image, "synthetic", "other")
        )

    wrong_size = _pipeline()
    with pytest.raises(PipelineError, match="帧尺寸"):
        wrong_size.process_frame(
            FramePacket(
                0,
                0.0,
                np.zeros((10, 10, 3), dtype=np.uint8),
                "synthetic",
                wrong_size.geometry_id,
            )
        )
