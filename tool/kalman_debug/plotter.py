"""WorldKalman 调试轨迹、误差和诊断曲线绘制。"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _column(records: list[dict[str, Any]], x_key: str, y_key: str) -> np.ndarray:
    values: list[tuple[float, float]] = []
    for row in records:
        try:
            x = float(row.get(x_key))
            y = float(row.get(y_key))
        except (TypeError, ValueError):
            x = y = float("nan")
        values.append(
            (
                x if math.isfinite(x) else float("nan"),
                y if math.isfinite(y) else float("nan"),
            )
        )
    return np.asarray(values, dtype=np.float64)


def _has_finite(values: np.ndarray) -> bool:
    return values.size > 0 and bool(np.isfinite(values).any())


def render(
    records: list[dict[str, Any]],
    output: Path,
    q_sigma: float,
    r_sigma: float,
    p0_sigma: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (trajectory, error_plot, state_plot) = plt.subplots(1, 3, figsize=(17, 6))
    time_s = np.asarray(
        [
            float(row["timestamp_s"]) if row.get("timestamp_s") not in (None, "") else np.nan
            for row in records
        ],
        dtype=np.float64,
    )
    truth = _column(records, "reference_x_m", "reference_y_m")
    raw = _column(records, "raw_x_m", "raw_y_m")
    estimate = _column(records, "estimated_x_m", "estimated_y_m")

    if _has_finite(truth):
        trajectory.plot(truth[:, 0], truth[:, 1], "k--", label="reference")
    if _has_finite(raw):
        trajectory.plot(raw[:, 0], raw[:, 1], "o", alpha=0.55, label="raw measurement")
    if _has_finite(estimate):
        trajectory.plot(estimate[:, 0], estimate[:, 1], label="WorldKalman output")
    trajectory.set(xlabel="X (m)", ylabel="Y (m)", title="2D track")
    trajectory.axis("equal")
    trajectory.grid(True, alpha=0.3)
    if trajectory.lines:
        trajectory.legend()

    if _has_finite(truth) and _has_finite(raw):
        for index, label in enumerate(("X", "Y")):
            error_plot.plot(
                time_s,
                raw[:, index] - truth[:, index],
                ".",
                alpha=0.45,
                label=f"raw {label} error",
            )
        error_plot.axhline(0, color="black", linewidth=0.8)
        error_plot.set(
            xlabel="Time (s)",
            ylabel="Error (m)",
            title="Measurement error",
        )
        error_plot.legend()
    elif _has_finite(raw) and _has_finite(estimate):
        for index, label in enumerate(("X", "Y")):
            error_plot.plot(
                time_s,
                raw[:, index] - estimate[:, index],
                ".",
                alpha=0.45,
                label=f"raw-est {label}",
            )
        error_plot.axhline(0, color="black", linewidth=0.8)
        error_plot.set(
            xlabel="Time (s)",
            ylabel="Error (m)",
            title="Raw - estimated (no truth)",
        )
        error_plot.legend()
    else:
        error_plot.text(
            0.5,
            0.5,
            "No reference truth",
            ha="center",
            va="center",
            transform=error_plot.transAxes,
        )
        error_plot.set(xlabel="Time (s)", title="Measurement error")
    error_plot.grid(True, alpha=0.3)

    diagnostic_keys = (
        ("gain_x", "gain X"),
        ("gain_y", "gain Y"),
        ("covariance_xx", "P xx"),
        ("covariance_yy", "P yy"),
        ("innovation_mahalanobis_sq", "innovation d²"),
    )
    diagnostic_count = 0
    for key, label in diagnostic_keys:
        values = []
        for row in records:
            try:
                value = float(row.get(key))
            except (TypeError, ValueError):
                value = float("nan")
            values.append(value if math.isfinite(value) else np.nan)
        array = np.asarray(values, dtype=np.float64)
        if np.isfinite(array).any():
            state_plot.plot(time_s, array, label=label)
            diagnostic_count += 1
    state_plot.set(xlabel="Time (s)", title="Filter diagnostics")
    state_plot.grid(True, alpha=0.3)
    if diagnostic_count:
        state_plot.legend(fontsize="small")
    else:
        state_plot.text(
            0.5,
            0.5,
            "No filter gain/covariance fields in CSV",
            ha="center",
            va="center",
            transform=state_plot.transAxes,
        )
    fig.suptitle(
        "WorldKalman parameters (configured): "
        f"Q σa={q_sigma:g}, R σz={r_sigma:g}, P0 σ={p0_sigma:g}"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


__all__ = ["load_csv", "render"]
