"""生成带遮挡和异常点的确定性二维卡尔曼调试数据。"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def simulate(
    count: int,
    dt: float,
    noise_m: float,
    outlier_every: int,
    occlusion_every: int,
    seed: int,
) -> list[dict]:
    if count < 2 or dt <= 0 or noise_m < 0 or outlier_every < 0 or occlusion_every < 0:
        raise ValueError("帧数至少 2，dt 必须为正，噪声及注入间隔不能为负")
    rng = np.random.default_rng(seed)
    records = []
    for frame_id in range(count):
        timestamp = frame_id * dt
        truth_x = 1.0 + 0.8 * timestamp + 0.15 * np.sin(timestamp * 0.7)
        truth_y = 1.0 + 0.35 * timestamp + 0.25 * np.sin(timestamp * 0.45)
        occluded = occlusion_every > 0 and frame_id > 0 and frame_id % occlusion_every in (0, 1)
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
