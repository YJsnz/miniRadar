from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from core.config import load_application_config
from core.pipeline import BoundedLatestQueue
from core.runtime import (
    AsyncPipelineRunner,
    CapturedFrame,
    SyntheticRealtimeProcessor,
)
from core.types import TargetState
from evaluation import evaluate_file
from visualization import (
    DashboardRenderer,
    DashboardWindow,
    DisplaySnapshot,
    MapView,
    ProcessingStatus,
    TrajectoryBuffer,
)


def test_bounded_latest_queue_drops_oldest_and_jumps_to_newest() -> None:
    queue: BoundedLatestQueue[int] = BoundedLatestQueue(maxsize=2)
    assert queue.put_latest(1) == 0
    assert queue.put_latest(2) == 0
    assert queue.put_latest(3) == 1
    assert queue.size == 2
    assert queue.dropped_count == 1
    assert queue.get_latest(timeout=0.0) == 3
    assert queue.dropped_count == 2
    assert queue.size == 0
    assert queue.get_latest(timeout=0.0) is None
    queue.close()
    with pytest.raises(RuntimeError, match="已关闭"):
        queue.put_latest(4)
    assert queue.get_latest(timeout=0.0) is None


def test_trajectory_buffer_is_bounded_and_excludes_predicted_history() -> None:
    buffer = TrajectoryBuffer(max_points=3)
    targets = [
        TargetState(
            track_id=1,
            robot_id="R3",
            bbox_xyxy=(0, 0, 10, 10),
            raw_xy_m=(float(i), 0.0),
            xy_m=(float(i), 0.0),
            velocity_mps=(1.0, 0.0),
            covariance=np.eye(4),
            timestamp_s=float(i),
            is_predicted=False,
            lifecycle="confirmed",
        )
        for i in range(5)
    ]
    buffer.update(targets)
    assert buffer.get(1) == [(2.0, 0.0), (3.0, 0.0), (4.0, 0.0)]

    predicted = TargetState(
        track_id=2,
        robot_id="R4",
        bbox_xyxy=(0, 0, 10, 10),
        raw_xy_m=None,
        xy_m=(9.0, 9.0),
        velocity_mps=(0.0, 0.0),
        covariance=np.eye(4),
        timestamp_s=6.0,
        is_predicted=True,
        lifecycle="lost",
    )
    buffer.update([predicted])
    assert buffer.get(2) == []
    assert 1 not in buffer.snapshot()  # prune_missing 清理旧轨迹


def test_map_view_draws_velocity_arrow_and_dashboard_shape() -> None:
    app = load_application_config()
    base = TargetState(
        track_id=1,
        robot_id="R3",
        bbox_xyxy=(10, 10, 80, 60),
        raw_xy_m=(3.0, 3.0),
        xy_m=(3.0, 3.0),
        velocity_mps=(1.5, 0.5),
        covariance=np.eye(4),
        timestamp_s=0.0,
        is_predicted=False,
        lifecycle="confirmed",
    )
    no_velocity = TargetState(
        track_id=1,
        robot_id="R3",
        bbox_xyxy=(10, 10, 80, 60),
        raw_xy_m=(3.0, 3.0),
        xy_m=(3.0, 3.0),
        velocity_mps=None,
        covariance=np.eye(4),
        timestamp_s=0.0,
        is_predicted=False,
        lifecycle="confirmed",
    )
    map_view = MapView(app.map, panel_size=(320, 320))
    with_arrow = map_view.render([base], trajectories={1: [(2.5, 2.8), (2.8, 2.9), (3.0, 3.0)]})
    without_arrow = map_view.render([no_velocity], trajectories={1: [(2.5, 2.8), (2.8, 2.9), (3.0, 3.0)]})
    assert with_arrow.shape == (320, 320, 3)
    assert not np.array_equal(with_arrow, without_arrow)

    renderer = DashboardRenderer(
        app.map,
        camera_panel_size=(320, 240),
        map_panel_size=(240, 240),
        status_height=96,
    )
    snapshot = DisplaySnapshot(
        frame_id=4,
        timestamp_s=0.4,
        frame_bgr=np.zeros((180, 320, 3), dtype=np.uint8),
        targets=[base],
        status=ProcessingStatus(
            source="test",
            mode="unit",
            capture_fps=30,
            processing_fps=25,
            end_to_end_ms=12,
            dropped_frames=2,
            target_count=1,
            geometry_id="gid",
        ),
    )
    image = renderer.render(snapshot)
    assert image.shape == (336, 560, 3)
    assert image.dtype == np.uint8
    assert image.mean() > 0


def test_dashboard_refreshes_only_from_latest_snapshot_queue() -> None:
    app = load_application_config()
    renderer = DashboardRenderer(
        app.map,
        camera_panel_size=(160, 120),
        map_panel_size=(120, 120),
        status_height=64,
    )
    queue: BoundedLatestQueue[DisplaySnapshot] = BoundedLatestQueue(1)
    window = DashboardWindow(queue, renderer)
    assert window.refresh_once(0.0) is None
    for frame_id in (1, 2):
        queue.put_latest(
            DisplaySnapshot(
                frame_id=frame_id,
                timestamp_s=float(frame_id),
                frame_bgr=np.zeros((60, 80, 3), dtype=np.uint8),
            )
        )
    image = window.refresh_once(0.0)
    assert image is not None and image.shape == (184, 280, 3)
    assert window.refresh_count == 1
    assert queue.dropped_count >= 1


def test_async_runner_latest_frame_policy_and_slow_gui_decoupling() -> None:
    stop_event = threading.Event()

    def source(_: threading.Event):
        for frame_id in range(20):
            time.sleep(0.002)
            yield CapturedFrame(
                frame_id=frame_id,
                timestamp_s=frame_id * 0.03,
                image_bgr=np.zeros((8, 8, 3), dtype=np.uint8),
            )

    class SlowProcessor:
        def __init__(self) -> None:
            self.closed = False

        def __call__(self, captured: CapturedFrame) -> DisplaySnapshot:
            time.sleep(0.02)
            return DisplaySnapshot(
                frame_id=captured.frame_id,
                timestamp_s=captured.timestamp_s,
                frame_bgr=captured.image_bgr,
                status=ProcessingStatus(processing_fps=50.0),
            )

        def close(self) -> None:
            self.closed = True

    processor = SlowProcessor()
    runner = AsyncPipelineRunner(
        source,
        processor,
        queue_size=1,
        stop_event=stop_event,
    )
    runner.start()
    runner.join(timeout=5.0)
    assert processor.closed is True
    assert runner.capture_queue.closed and runner.display_queue.closed
    assert runner.captured_count == 20
    assert 0 < runner.processed_count < runner.captured_count
    latest = runner.display_queue.get_latest(0.0)
    assert latest is not None
    assert latest.status.dropped_frames > 0
    assert runner.capture_queue.dropped_count > 0
    assert runner.display_queue.dropped_count > 0


def test_synthetic_full_pipeline_records_and_dashboard_runs_headless(tmp_path: Path) -> None:
    trace_path = tmp_path / "full-trace.jsonl"
    processor = SyntheticRealtimeProcessor(
        config_dir="config",
        record_path=trace_path,
    )
    renderer = DashboardRenderer(
        processor.app.map,
        camera_panel_size=(320, 240),
        map_panel_size=(240, 240),
        status_height=80,
    )
    for frame_id in range(8):
        snapshot = processor.process(
            CapturedFrame(
                frame_id=frame_id,
                timestamp_s=frame_id / 30.0,
                image_bgr=processor.camera.render_frame(frame_id),
            )
        )
        image = renderer.render(snapshot)
        assert image.shape == (320, 560, 3)
        assert len(snapshot.targets) <= 2
        assert len(snapshot.measurements) <= len(snapshot.tracks)
    processor.close()

    report = evaluate_file(trace_path)
    assert report["row_count"] >= 8
    assert report["truth_sources"] == ["synthetic_ground_truth"]
    assert report["absolute_position_metrics_available"] is True
    assert report["position_rmse_m"] is not None
    assert report["timing_ms"]["total_ms"]["count"] >= 1
