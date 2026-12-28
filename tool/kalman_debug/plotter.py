"""卡尔曼输入/估计轨迹和测量误差可视化。"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def render(records: list[dict], output: Path, q_sigma: float, r_sigma: float, p0_sigma: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (trajectory, error_plot, state_plot) = plt.subplots(1, 3, figsize=(17, 6))
    time_s = np.asarray([float(row["timestamp_s"]) for row in records])
    truth = np.asarray([[float(row["reference_x_m"]), float(row["reference_y_m"])] for row in records])
    raw = np.asarray([
        [float(row["raw_x_m"]) if row.get("raw_x_m") else np.nan,
         float(row["raw_y_m"]) if row.get("raw_y_m") else np.nan]
        for row in records
    ])
    trajectory.plot(truth[:, 0], truth[:, 1], "k--", label="reference")
    trajectory.plot(raw[:, 0], raw[:, 1], "o", alpha=0.55, label="raw measurement")
    estimate_keys = ("estimated_x_m", "estimated_y_m")
    if any(all(row.get(key) not in (None, "") for key in estimate_keys) for row in records):
        estimate = np.asarray([
            [float(row[key]) if row.get(key) not in (None, "") else np.nan for key in estimate_keys]
            for row in records
        ])
        trajectory.plot(estimate[:, 0], estimate[:, 1], label="WorldKalman output")
    trajectory.set(xlabel="X (m)", ylabel="Y (m)", title="2D track")
    trajectory.axis("equal")
    trajectory.grid(True, alpha=0.3)
    trajectory.legend()

    for index, label in enumerate(("X", "Y")):
        error_plot.plot(time_s, raw[:, index] - truth[:, index], ".", alpha=0.45, label=f"raw {label} error")
        if any(row.get("estimated_x_m" if index == 0 else "estimated_y_m") not in (None, "") for row in records):
            estimate_error = np.asarray([
                (
                    float(row["estimated_x_m" if index == 0 else "estimated_y_m"])
                    - truth[row_index, index]
                )
                if row.get("estimated_x_m" if index == 0 else "estimated_y_m") not in (None, "")
                else np.nan
                for row_index, row in enumerate(records)
            ])
            error_plot.plot(time_s, estimate_error, linewidth=1.5, label=f"estimated {label} error")
    error_plot.axhline(0, color="black", linewidth=0.8)
    error_plot.set(xlabel="Time (s)", ylabel="Error (m)", title="Measurement error")
    error_plot.grid(True, alpha=0.3)
    error_plot.legend()
    diagnostic_keys = (
        ("gain_x", "gain X"), ("gain_y", "gain Y"),
        ("covariance_xx", "P xx"), ("covariance_yy", "P yy"),
        ("innovation_mahalanobis_sq", "innovation d²"),
    )
    diagnostic_count = 0
    for key, label in diagnostic_keys:
        if any(row.get(key) not in (None, "") for row in records):
            values = [float(row[key]) if row.get(key) not in (None, "") else np.nan for row in records]
            state_plot.plot(time_s, values, label=label)
            diagnostic_count += 1
    state_plot.set(xlabel="Time (s)", title="Filter diagnostics")
    state_plot.grid(True, alpha=0.3)
    if diagnostic_count:
        state_plot.legend(fontsize="small")
    else:
        state_plot.text(0.5, 0.5, "No filter gain/covariance fields in CSV", ha="center", va="center",
                        transform=state_plot.transAxes)
    fig.suptitle(f"WorldKalman parameters (configured): Q σa={q_sigma:g}, R σz={r_sigma:g}, P0 σ={p0_sigma:g}")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
