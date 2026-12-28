"""轨迹回放：复用 evaluation 数据接口与 visualization 地图渲染。"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from core.config import MapConfig, PROJECT_ROOT
from core.types import TargetState
from evaluation import (
    estimate_xy,
    evaluate_records,
    load_recording_rows,
    raw_xy,
    truth_xy,
)
from tool.common.paths import project_path
from visualization import MapView, TrajectoryBuffer


load_rows = load_recording_rows


def xy(row: dict, kind: str) -> tuple[float, float] | None:
    if kind == "raw":
        return raw_xy(row)
    if kind == "estimated":
        return estimate_xy(row)
    if kind == "reference":
        return truth_xy(row)
    raise ValueError(f"未知坐标类型：{kind}")


def series(rows: list[dict], kind: str) -> dict[str, list[tuple[float, float]]]:
    output: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        point = xy(row, kind)
        if point is not None:
            output[str(row.get("track_id", "0"))].append(point)
    return output


def write_plot(rows: list[dict], path: Path, width_m: float, height_m: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 8))
    styles = (
        ("raw", "o", "Raw measurements"),
        ("estimated", "-", "Estimated"),
        ("reference", "--", "Reference"),
    )
    for kind, style, label in styles:
        grouped = series(rows, kind)
        for index, (track_id, points) in enumerate(sorted(grouped.items())):
            array = np.asarray(points)
            ax.plot(
                array[:, 0],
                array[:, 1],
                style,
                label=f"{label} · track {track_id}" if index == 0 else None,
                alpha=0.85,
                markersize=2,
            )
    ax.set(
        xlim=(0, width_m),
        ylim=(0, height_m),
        xlabel="X (m)",
        ylabel="Y (m)",
        title="MiniRadar trajectory replay",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize="small")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _velocity(row: dict) -> tuple[float, float] | None:
    try:
        vx = float(row.get("velocity_x_mps"))
        vy = float(row.get("velocity_y_mps"))
    except (TypeError, ValueError):
        return None
    return (vx, vy) if np.isfinite(vx) and np.isfinite(vy) else None


def _rows_to_targets(rows: list[dict]) -> list[TargetState]:
    targets: list[TargetState] = []
    for index, row in enumerate(rows):
        raw = xy(row, "raw")
        estimated = xy(row, "estimated")
        if raw is None and estimated is None:
            continue
        try:
            track_id = int(row.get("track_id", index + 1))
            timestamp = float(row.get("timestamp_s", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        targets.append(
            TargetState(
                track_id=track_id,
                robot_id=str(row.get("robot_id")) if row.get("robot_id") not in (None, "") else None,
                bbox_xyxy=(0.0, 0.0, 1.0, 1.0),
                raw_xy_m=raw,
                xy_m=estimated,
                velocity_mps=_velocity(row),
                covariance=None,
                timestamp_s=timestamp,
                is_predicted=_bool(row.get("is_predicted", False)),
                lifecycle=str(row.get("lifecycle") or "confirmed"),
            )
        )
    return targets


def play(rows: list[dict], width_m: float, height_m: float, speed: float) -> None:
    map_config = MapConfig(
        image=PROJECT_ROOT / "assets/maps/field.png",
        width_m=width_m,
        height_m=height_m,
    )
    map_view = MapView(map_config, panel_size=(800, 800))
    trajectories = TrajectoryBuffer(max_points=500)
    grouped: dict[tuple[int, float], list[dict]] = defaultdict(list)
    for index, row in enumerate(rows):
        try:
            frame_id = int(row.get("frame_id", index))
            timestamp = float(row.get("timestamp_s", index) or index)
        except (TypeError, ValueError):
            continue
        grouped[(frame_id, timestamp)].append(row)

    window = "MiniRadar Trajectory Replay"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    previous_time = None
    for (frame_id, timestamp), frame_rows in sorted(
        grouped.items(), key=lambda item: (item[0][1], item[0][0])
    ):
        targets = _rows_to_targets(frame_rows)
        trajectories.update(targets, prune_missing=False)
        image = map_view.render(
            targets,
            trajectories=trajectories.snapshot(),
        )
        cv2.putText(
            image,
            f"frame {frame_id}  t={timestamp:.3f}s",
            (16, 780),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (235, 240, 245),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(window, image)
        delay_ms = 1
        if previous_time is not None and timestamp > previous_time:
            delay_ms = max(
                1,
                min(2000, int((timestamp - previous_time) * 1000 / speed)),
            )
        previous_time = timestamp
        if cv2.waitKey(delay_ms) & 0xFF in (ord("q"), 27):
            break
    cv2.destroyWindow(window)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MiniRadar CSV/JSONL 轨迹回放")
    parser.add_argument("input", help="轨迹 CSV、JSON 或 JSONL")
    parser.add_argument("--width-m", type=float, default=8.0)
    parser.add_argument("--height-m", type=float, default=8.0)
    parser.add_argument("--plot", help="另存原始/估计/参考轨迹 PNG")
    parser.add_argument("--play", action="store_true", help="打开地图窗口逐帧回放")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--report", help="可选：输出 evaluation JSON 评估报告")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.width_m <= 0 or args.height_m <= 0 or args.speed <= 0:
            raise ValueError("场地尺寸和回放速度必须大于 0")
        path = project_path(args.input)
        rows = load_rows(path)
        if not rows:
            raise ValueError("轨迹文件没有记录")
        metrics = evaluate_records(rows)
        print(
            f"记录 {len(rows)} 行/{metrics['frame_count']} 帧；"
            f"有效估计点 {sum(xy(row, 'estimated') is not None for row in rows)}；"
            f"原始测量点 {sum(xy(row, 'raw') is not None for row in rows)}"
        )
        if metrics["absolute_position_metrics_available"]:
            print(
                f"位置 RMSE/MAE/P95: {metrics['position_rmse_m']:.4f}/"
                f"{metrics['position_mae_m']:.4f}/"
                f"{metrics['position_p95_m']:.4f} m"
            )
        else:
            print("绝对定位误差不可用：缺少可信参考真值，未输出 RMSE。")
        if metrics["id_switches"] is not None:
            print(f"ID 切换：{metrics['id_switches']} 次")
        recovery = metrics["occlusion_recovery_time_mean_s"]
        if recovery is not None:
            print(f"遮挡恢复时间均值：{recovery:.4f} s")
        if args.report:
            output = project_path(args.report)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
            print(f"评估报告：{output}")
        if args.plot:
            output = project_path(args.plot)
            write_plot(rows, output, args.width_m, args.height_m)
            print(f"轨迹图：{output}")
        if args.play:
            play(rows, args.width_m, args.height_m, args.speed)
        return 0
    except (OSError, ValueError, json.JSONDecodeError, cv2.error) as error:
        print(f"轨迹回放失败：{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
