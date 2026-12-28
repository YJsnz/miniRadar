from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.types import TargetState, TrackState, WorldMeasurement
from evaluation import (
    FrameTimings,
    RecordingRow,
    TraceRecorder,
    benchmark_file,
    compute_config_version,
    evaluate_records,
    load_recording_rows,
)
from tool.kalman_debug.simulator import apply_world_filter, simulate


def _target(
    track_id: int = 1,
    *,
    raw: tuple[float, float] | None = (1.0, 1.0),
    xy: tuple[float, float] | None = (1.05, 1.02),
    predicted: bool = False,
    lifecycle: str = "confirmed",
) -> TargetState:
    return TargetState(
        track_id=track_id,
        robot_id="R3",
        bbox_xyxy=(100.0, 100.0, 180.0, 160.0),
        raw_xy_m=raw,
        xy_m=xy,
        velocity_mps=(0.5, 0.1) if xy is not None else None,
        covariance=np.eye(4) if xy is not None else None,
        timestamp_s=0.1,
        is_predicted=predicted,
        lifecycle=lifecycle,
    )


def test_trace_recorder_writes_required_fields_atomically(tmp_path: Path) -> None:
    version = compute_config_version("config")
    assert len(version) == 64
    path = tmp_path / "trace.jsonl"
    track = TrackState(
        track_id=1,
        bbox_xyxy=(100.0, 100.0, 180.0, 160.0),
        robot_id="R3",
        matched_this_frame=True,
        age=3,
        missed_time_s=0.0,
        hits=3,
        lifecycle="confirmed",
    )
    measurement = WorldMeasurement(1, 0.1, (140.0, 160.0), (1.0, 1.0), True)
    target = _target()
    with TraceRecorder(
        path,
        config_version=version,
        truth_source="unit_test_truth",
    ) as recorder:
        rows = recorder.record_frame(
            frame_id=10,
            timestamp_s=0.1,
            tracks=[track],
            targets=[target],
            measurements=[measurement],
            timings=FrameTimings(
                capture_ms=2.0,
                inference_ms=12.0,
                tracking_ms=1.0,
                localization_ms=0.5,
                estimation_ms=0.5,
                total_ms=16.0,
            ),
            truth_by_track={1: (1.0, 1.0)},
            truth_ids={1: "vehicle_a"},
            truth_occluded={1: False},
            truth_source="unit_test_truth",
        )
        assert len(rows) == 1
        assert recorder.rows_written == 1
    saved = load_recording_rows(path)
    row = saved[0]
    assert row["schema"] == "miniradar.trace.v1"
    assert row["frame_id"] == 10
    assert row["track_id"] == 1
    assert row["robot_id"] == "R3"
    assert row["raw_x_m"] == pytest.approx(1.0)
    assert row["estimated_y_m"] == pytest.approx(1.02)
    assert row["measurement_accepted"] is True
    assert row["is_predicted"] is False
    assert row["truth_source"] == "unit_test_truth"
    assert row["truth_id"] == "vehicle_a"
    assert row["config_version"] == version
    assert row["inference_ms"] == pytest.approx(12.0)
    assert row["total_ms"] == pytest.approx(16.0)

    # 空帧也保留耗时与配置版本，且不产生伪测量。
    empty_path = tmp_path / "empty.jsonl"
    with TraceRecorder(empty_path, config_version=version) as recorder:
        empty_rows = recorder.record_frame(
            frame_id=0,
            timestamp_s=0.0,
            timings=FrameTimings(total_ms=5.0),
        )
    assert len(empty_rows) == 1
    empty = load_recording_rows(empty_path)[0]
    assert empty["track_id"] is None
    assert empty["raw_x_m"] is None
    assert empty["truth_source"] == "none"


def test_position_metrics_static_jitter_and_no_truth_guard() -> None:
    estimates = [(2.1, 2.0), (2.0, 2.2), (1.9, 2.0)]
    rows = []
    for frame_id, estimate in enumerate(estimates):
        rows.append(
            {
                "frame_id": frame_id,
                "timestamp_s": frame_id * 0.1,
                "track_id": 1,
                "truth_id": "static_target",
                "truth_source": "unit_test",
                "truth_x_m": 2.0,
                "truth_y_m": 2.0,
                "estimated_x_m": estimate[0],
                "estimated_y_m": estimate[1],
                "truth_occluded": False,
                "total_ms": 10.0 + frame_id * 10.0,
            }
        )
    report = evaluate_records(rows)
    errors = np.asarray([0.1, 0.2, 0.1])
    assert report["absolute_position_metrics_available"] is True
    assert report["position_rmse_m"] == pytest.approx(
        float(np.sqrt(np.mean(errors**2)))
    )
    assert report["position_mae_m"] == pytest.approx(float(np.mean(errors)))
    assert report["position_p95_m"] == pytest.approx(float(np.percentile(errors, 95)))
    assert report["static_jitter_m"] == pytest.approx(0.1247219129, rel=1e-6)
    assert report["timing_ms"]["total_ms"]["mean"] == pytest.approx(20.0)
    assert report["timing_ms"]["total_ms"]["p95"] == pytest.approx(29.0)

    no_truth = evaluate_records(
        [
            {
                "frame_id": 0,
                "timestamp_s": 0.0,
                "track_id": 1,
                "estimated_x_m": 3.0,
                "estimated_y_m": 4.0,
                "truth_source": "none",
            }
        ]
    )
    assert no_truth["absolute_position_metrics_available"] is False
    assert no_truth["position_rmse_m"] is None
    assert no_truth["position_mae_m"] is None
    assert no_truth["position_p95_m"] is None
    assert no_truth["truth_sources"] == []
    assert no_truth["unavailable_reasons"]["position"] == "no_trusted_reference_truth"

    # 即使有参考列，但没有可信来源也不能输出绝对 RMSE。
    untrusted = evaluate_records(
        [
            {
                "estimated_x_m": 1.0,
                "estimated_y_m": 1.0,
                "reference_x_m": 2.0,
                "reference_y_m": 2.0,
                "truth_source": "unknown",
            }
        ]
    )
    assert untrusted["absolute_position_metrics_available"] is False
    assert untrusted["position_rmse_m"] is None
    assert (
        untrusted["unavailable_reasons"]["position"]
        == "truth_source_missing_or_untrusted"
    )


def test_id_switch_and_occlusion_recovery_metrics() -> None:
    rows = [
        {
            "frame_id": 0,
            "timestamp_s": 0.0,
            "truth_id": "vehicle_a",
            "track_id": 1,
            "truth_occluded": False,
            "estimated_x_m": 1.0,
            "estimated_y_m": 1.0,
        },
        {
            "frame_id": 1,
            "timestamp_s": 0.5,
            "truth_id": "vehicle_a",
            "track_id": 1,
            "truth_occluded": True,
        },
        {
            "frame_id": 2,
            "timestamp_s": 1.0,
            "truth_id": "vehicle_a",
            "track_id": 2,
            "truth_occluded": True,
        },
        {
            "frame_id": 3,
            "timestamp_s": 1.5,
            "truth_id": "vehicle_a",
            "track_id": 2,
            "truth_occluded": False,
        },
        {
            "frame_id": 4,
            "timestamp_s": 2.1,
            "truth_id": "vehicle_a",
            "track_id": 2,
            "truth_occluded": False,
            "estimated_x_m": 1.1,
            "estimated_y_m": 1.0,
        },
    ]
    report = evaluate_records(rows)
    assert report["id_switches"] == 1
    assert report["occlusion_recoveries_s"] == pytest.approx([1.6])
    assert report["occlusion_recovery_time_mean_s"] == pytest.approx(1.6)
    assert report["occlusion_recovery_time_max_s"] == pytest.approx(1.6)


def test_simulated_kalman_trace_is_evaluable_and_benchmark_file(tmp_path: Path) -> None:
    from core.config import WorldKalmanConfig
    from evaluation import write_report

    config = WorldKalmanConfig()
    rows = apply_world_filter(
        simulate(
            count=60,
            dt=0.05,
            noise_m=0.05,
            outlier_every=20,
            occlusion_every=20,
            seed=7,
            occlusion_length=4,
        ),
        config,
    )
    report = evaluate_records(rows)
    assert report["absolute_position_metrics_available"] is True
    assert report["truth_sources"] == ["simulated_reference"]
    assert report["position_rmse_m"] >= 0
    assert report["occlusion_recovery_time_mean_s"] is not None
    assert report["timing_ms"] == {}

    path = tmp_path / "trace.jsonl"
    with TraceRecorder(path, truth_source="simulated_reference") as recorder:
        for row in rows:
            recorder.write_rows(
                [RecordingRow(
                    frame_id=int(row["frame_id"]),
                    timestamp_s=float(row["timestamp_s"]),
                    track_id=1,
                    robot_id="R3",
                    bbox_xyxy=None,
                    raw_xy_m=(
                        (float(row["raw_x_m"]), float(row["raw_y_m"]))
                        if row["raw_x_m"] not in ("", None)
                        else None
                    ),
                    xy_m=(
                        (float(row["estimated_x_m"]), float(row["estimated_y_m"]))
                        if row["estimated_x_m"] not in ("", None)
                        else None
                    ),
                    velocity_mps=(
                        (float(row["velocity_x_mps"]), float(row["velocity_y_mps"]))
                        if row["velocity_x_mps"] not in ("", None)
                        else None
                    ),
                    covariance=None,
                    is_predicted=row["is_predicted"],
                    measurement_accepted=row["measurement_accepted"],
                    prediction_timed_out=row["prediction_timed_out"],
                    lifecycle=row["lifecycle"],
                    measurement_reject_reason=row["reject_reason"] or None,
                    truth_xy_m=(float(row["reference_x_m"]), float(row["reference_y_m"])),
                    truth_velocity_mps=(
                        float(row["truth_vx_mps"]),
                        float(row["truth_vy_mps"]),
                    ),
                    truth_id=row["truth_id"],
                    truth_source=row["truth_source"],
                    truth_occluded=row["truth_occluded"],
                    timings=FrameTimings(total_ms=10.0),
                    config_version="test",
                )]
            )
    benchmark = benchmark_file(path)
    assert benchmark["schema"] == "miniradar.benchmark.v1"
    assert benchmark["metrics"]["absolute_position_metrics_available"] is True
    output = write_report(benchmark, tmp_path / "report.json")
    assert output.is_file()
