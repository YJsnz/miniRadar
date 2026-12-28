"""生成带遮挡和异常点的确定性二维卡尔曼调试数据。"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from core.config import WorldKalmanConfig
from core.types import WorldMeasurement
from estimation import WorldTrackEstimator


def simulate(
    count: int,
    dt: float,
    noise_m: float,
    outlier_every: int,
    occlusion_every: int,
    seed: int,
    occlusion_length: int = 2,
) -> list[dict]:
    if (
        count < 2
        or dt <= 0
        or noise_m < 0
        or outlier_every < 0
        or occlusion_every < 0
        or occlusion_length < 1
    ):
        raise ValueError("帧数至少 2，dt 必须为正，噪声及注入间隔不能为负")
    rng = np.random.default_rng(seed)
    records = []
    for frame_id in range(count):
        timestamp = frame_id * dt
        truth_x = 1.0 + 0.8 * timestamp + 0.15 * np.sin(timestamp * 0.7)
        truth_y = 1.0 + 0.35 * timestamp + 0.25 * np.sin(timestamp * 0.45)
        truth_vx = 0.8 + 0.105 * np.cos(timestamp * 0.7)
        truth_vy = 0.35 + 0.1125 * np.cos(timestamp * 0.45)
        occluded = (
            occlusion_every > 0
            and frame_id >= occlusion_every
            and frame_id % occlusion_every < occlusion_length
        )
        if occluded:
            measured_x = measured_y = ""
        else:
            measured_x, measured_y = rng.normal((truth_x, truth_y), noise_m).tolist()
            if outlier_every > 0 and frame_id > 0 and frame_id % outlier_every == 0:
                measured_x += float(rng.choice((-1, 1)) * rng.uniform(1.0, 2.0))
                measured_y += float(rng.choice((-1, 1)) * rng.uniform(1.0, 2.0))
        records.append({
            "frame_id": frame_id,
            "timestamp_s": timestamp,
            "reference_x_m": truth_x,
            "reference_y_m": truth_y,
            "truth_vx_mps": truth_vx,
            "truth_vy_mps": truth_vy,
            "truth_id": "1",
            "truth_source": "simulated_reference",
            "truth_occluded": occluded,
            "raw_x_m": measured_x,
            "raw_y_m": measured_y,
            "is_occluded": occluded,
        })
    return records


def write_csv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _optional_float(value) -> float | None:
    if value in (None, ""):
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _csv_value(value) -> float | str:
    if value is None:
        return ""
    number = float(value)
    return number if np.isfinite(number) else ""


def apply_world_filter(
    records: list[dict],
    config: WorldKalmanConfig,
) -> list[dict]:
    """对调试记录逐帧调用真实 ``WorldTrackEstimator`` 并扩充诊断列。

    模拟记录没有图像，因此 ``ground_uv`` 使用占位值；滤波器只接收 CSV 中的
    当前帧原始世界测量，绝不从轨迹框或已估计位置反推测量。
    """

    if not records:
        raise ValueError("没有可滤波的调试记录")
    estimator = WorldTrackEstimator(track_id=1, config=config)
    filtered: list[dict] = []
    for index, row in enumerate(records):
        if "timestamp_s" not in row:
            raise ValueError(f"记录第 {index} 行缺少 timestamp_s")
        timestamp = float(row["timestamp_s"])
        raw_x = _optional_float(row.get("raw_x_m"))
        raw_y = _optional_float(row.get("raw_y_m"))
        if raw_x is not None and raw_y is not None:
            measurement = WorldMeasurement(
                track_id=1,
                timestamp_s=timestamp,
                ground_uv=(0.0, 0.0),
                xy_m=(raw_x, raw_y),
                valid=True,
            )
        else:
            measurement = WorldMeasurement(
                track_id=1,
                timestamp_s=timestamp,
                ground_uv=(0.0, 0.0),
                xy_m=None,
                valid=False,
                reject_reason="模拟遮挡或缺少原始测量",
            )

        estimate = estimator.step(measurement, timestamp)
        covariance = estimate.covariance
        gain = estimate.gain
        innovation = estimate.innovation_m
        output = dict(row)
        output.update(
            {
                "estimated_x_m": _csv_value(
                    estimate.xy_m[0] if estimate.xy_m is not None else None
                ),
                "estimated_y_m": _csv_value(
                    estimate.xy_m[1] if estimate.xy_m is not None else None
                ),
                "velocity_x_mps": _csv_value(
                    estimate.velocity_mps[0]
                    if estimate.velocity_mps is not None
                    else None
                ),
                "velocity_y_mps": _csv_value(
                    estimate.velocity_mps[1]
                    if estimate.velocity_mps is not None
                    else None
                ),
                "covariance_xx": _csv_value(
                    covariance[0, 0] if covariance is not None else None
                ),
                "covariance_yy": _csv_value(
                    covariance[1, 1] if covariance is not None else None
                ),
                "covariance_vx": _csv_value(
                    covariance[2, 2] if covariance is not None else None
                ),
                "covariance_vy": _csv_value(
                    covariance[3, 3] if covariance is not None else None
                ),
                "gain_x": _csv_value(gain[0, 0] if gain is not None else None),
                "gain_y": _csv_value(gain[1, 1] if gain is not None else None),
                "innovation_x_m": _csv_value(
                    innovation[0] if innovation is not None else None
                ),
                "innovation_y_m": _csv_value(
                    innovation[1] if innovation is not None else None
                ),
                "innovation_mahalanobis_sq": _csv_value(
                    estimate.mahalanobis_sq
                ),
                "measurement_accepted": estimate.measurement_accepted,
                "is_predicted": estimate.is_predicted,
                "gate_rejected": estimate.gate_rejected,
                "prediction_timed_out": estimate.prediction_timed_out,
                "reinitialized": estimate.reinitialized,
                "lifecycle": estimate.lifecycle,
                "missed_time_s": estimate.missed_time_s,
                "reject_reason": estimate.reject_reason or "",
            }
        )
        filtered.append(output)
    return filtered
