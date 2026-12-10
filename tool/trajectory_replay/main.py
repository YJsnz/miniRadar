"""读取 CSV/JSONL 轨迹数据，输出摘要、静态图或交互回放。"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

from tool.common.paths import project_path


def load_rows(path: Path) -> list[dict]:
    if path.suffix.lower() in (".jsonl", ".ndjson"):
        with path.open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]
    if path.suffix.lower() == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, list) else value.get("rows", [])
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def xy(row: dict, kind: str) -> tuple[float, float] | None:
    candidates = {
        "raw": (("raw_xy_m",), ("raw_x_m", "raw_y_m")),
        "estimated": (("xy_m", "estimated_xy_m"),
                      ("x_m", "y_m"), ("estimated_x_m", "estimated_y_m")),
        "reference": (("reference_xy_m",), ("reference_x_m", "reference_y_m")),
    }
    array_keys, *xy_keys = candidates[kind]
    for array_key in array_keys:
        value = row.get(array_key)
        if value is not None and not isinstance(value, str):
            try:
                return float(value[0]), float(value[1])
            except (TypeError, ValueError, IndexError):
                pass
    for x_key, y_key in xy_keys:
        if row.get(x_key) in (None, "") or row.get(y_key) in (None, ""):
            continue
        try:
            return float(row[x_key]), float(row[y_key])
        except (TypeError, ValueError):
            continue
    return None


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
    styles = (("raw", "o", "Raw measurements"), ("estimated", "-", "Estimated"),
              ("reference", "--", "Reference"))
    for kind, style, label in styles:
        grouped = series(rows, kind)
        for index, (track_id, points) in enumerate(sorted(grouped.items())):
            array = np.asarray(points)
            ax.plot(array[:, 0], array[:, 1], style, label=f"{label} · track {track_id}" if index == 0 else None,
                    alpha=0.85, markersize=2)
    ax.set(xlim=(0, width_m), ylim=(0, height_m), xlabel="X (m)", ylabel="Y (m)",
           title="MiniRadar trajectory replay")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize="small")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def play(rows: list[dict], width_m: float, height_m: float, speed: float) -> None:
    canvas_w = canvas_h = 800
    previous_time = None
    trails: dict[str, list[tuple[int, int]]] = defaultdict(list)
    window = "MiniRadar Trajectory Replay"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    for row in rows:
        point = xy(row, "estimated") or xy(row, "raw")
        if point is None:
            continue
        track_id = str(row.get("track_id", "0"))
        px = int(np.clip(point[0] / width_m * (canvas_w - 1), 0, canvas_w - 1))
        py = int(np.clip((1 - point[1] / height_m) * (canvas_h - 1), 0, canvas_h - 1))
        trails[track_id].append((px, py))
        image = np.full((canvas_h, canvas_w, 3), (33, 39, 45), np.uint8)
        for x in range(0, canvas_w, 100):
            cv2.line(image, (x, 0), (x, canvas_h), (53, 60, 67), 1)
        for y in range(0, canvas_h, 100):
            cv2.line(image, (0, y), (canvas_w, y), (53, 60, 67), 1)
        for identity, history in trails.items():
            if len(history) > 1:
                cv2.polylines(image, [np.asarray(history, np.int32)], False, (90, 190, 245), 2)
            cv2.circle(image, history[-1], 7, (90, 190, 245), -1)
            cv2.putText(image, identity, (history[-1][0] + 9, history[-1][1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 235, 240), 1, cv2.LINE_AA)
        timestamp = float(row.get("timestamp_s", 0) or 0)
        cv2.putText(image, f"t={timestamp:.3f}s  track={track_id}", (16, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 235, 240), 1, cv2.LINE_AA)
        cv2.imshow(window, image)
        delay_ms = 1
        if previous_time is not None and timestamp > previous_time:
            delay_ms = max(1, min(2000, int((timestamp - previous_time) * 1000 / speed)))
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
        has_estimate = sum(xy(row, "estimated") is not None for row in rows)
        has_raw = sum(xy(row, "raw") is not None for row in rows)
        print(f"记录 {len(rows)} 行；有效估计点 {has_estimate}；原始测量点 {has_raw}")
        if args.plot:
            output = project_path(args.plot)
            write_plot(rows, output, args.width_m, args.height_m)
            print(f"轨迹图：{output}")
        if args.play:
            play(rows, args.width_m, args.height_m, args.speed)
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"轨迹回放失败：{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
