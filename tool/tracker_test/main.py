"""跟踪器调试：实际运行主体 MultiObjectTracker，或回放已有记录。"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from collections import defaultdict
import sys

import cv2
import numpy as np

from camera import SyntheticCamera, SyntheticVehicle
from core.config import load_application_config, load_synthetic_config
from detector import SyntheticDetector
from tracking import MultiObjectTracker
from tool.common.paths import project_path
from tool.tracker_test.gui import draw_tracks


def _bbox(row: dict):
    value = row.get("bbox_xyxy")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = None
    if value is not None:
        try:
            return [float(number) for number in value]
        except (TypeError, ValueError):
            return None
    keys = ("x1", "y1", "x2", "y2")
    if all(row.get(key) not in (None, "") for key in keys):
        return [float(row[key]) for key in keys]
    return None


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "none")
    return bool(value)


def load_records(path) -> dict[int, list[dict]]:
    if path.suffix.lower() in (".jsonl", ".ndjson"):
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif path.suffix.lower() == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        rows = value if isinstance(value, list) else value.get("frames", [])
    else:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
    frames: dict[int, list[dict]] = defaultdict(list)
    for index, row in enumerate(rows):
        frame_id = int(row.get("frame_id", index))
        items = row.get("tracks", row.get("detections"))
        if isinstance(items, list):
            frames[frame_id].extend(
                {**item, "bbox_xyxy": _bbox(item)}
                for item in items
                if _bbox(item) is not None
            )
        elif _bbox(row) is not None:
            frames[frame_id].append({**row, "bbox_xyxy": _bbox(row)})
    return dict(sorted(frames.items()))


def simulate_demo(
    count: int,
    *,
    width: int = 1280,
    height: int = 720,
    inject_miss_every: int = 25,
    miss_length: int = 2,
) -> tuple[dict[int, list[dict]], SyntheticCamera]:
    """用模拟检测器驱动主体 MultiObjectTracker，返回逐帧轨迹与对应相机。"""

    if count < 1 or inject_miss_every < 0 or miss_length < 1:
        raise ValueError("count 必须大于 0；miss 参数必须为非负/正整数")
    app = load_application_config()
    synthetic = load_synthetic_config()
    synthetic = replace(
        synthetic,
        camera=replace(
            synthetic.camera,
            width=width,
            height=height,
        ),
    )
    vehicles = [
        SyntheticVehicle(
            item.ground_truth_id,
            item.robot_id,
            item.start_xy_m,
            item.velocity_mps,
        )
        for item in synthetic.detection.targets
    ]
    camera = SyntheticCamera(
        width=width,
        height=height,
        fps=synthetic.camera.fps,
        seed=synthetic.camera.seed,
        vehicles=vehicles,
        annotate=False,
    )
    detector = SyntheticDetector(synthetic)
    tracker = MultiObjectTracker(
        app.tracker,
        box_config=app.kalman.box,
    )
    records: dict[int, list[dict]] = {}
    for frame_id in range(count):
        image = camera.render_frame(frame_id)
        detections = detector.detect(image, frame_id=frame_id)
        if (
            inject_miss_every > 0
            and frame_id >= inject_miss_every
            and frame_id % inject_miss_every < miss_length
            and detections
        ):
            detections = detections[:-1]
        states = tracker.update(
            detections,
            timestamp_s=frame_id / camera.fps,
            frame_id=frame_id,
        )
        records[frame_id] = [
            {
                "track_id": state.track_id,
                "robot_id": state.robot_id,
                "bbox_xyxy": list(state.bbox_xyxy),
                "matched_this_frame": state.matched_this_frame,
                "age": state.age,
                "missed_time_s": state.missed_time_s,
                "hits": state.hits,
                "lifecycle": state.lifecycle,
                "association_cost": state.association_cost,
                "occluded": state.occluded,
            }
            for state in states
        ]
    return records, camera


def demo_records(count: int) -> dict[int, list[dict]]:
    """兼容旧调用，返回主体跟踪器实际生成的结果。"""

    records, _ = simulate_demo(count)
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="运行主体多目标跟踪器并显示预测框、身份、代价和生命周期"
    )
    parser.add_argument("input", nargs="?", help="CSV/JSON/JSONL 跟踪记录")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="使用 SyntheticDetector 实际驱动 MultiObjectTracker",
    )
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--interval-ms", type=int, default=40)
    parser.add_argument("--inject-miss-every", type=int, default=25)
    parser.add_argument("--miss-length", type=int, default=2)
    parser.add_argument("--headless", action="store_true", help="只输出逐帧跟踪摘要")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    demo_camera = None
    try:
        if args.demo:
            records, demo_camera = simulate_demo(
                args.frames,
                width=args.width,
                height=args.height,
                inject_miss_every=args.inject_miss_every,
                miss_length=args.miss_length,
            )
            print(
                "DEMO：SyntheticDetector 实际驱动主体 MultiObjectTracker；"
                "框、代价、身份和生命周期均来自主体模块。"
            )
        elif args.input:
            records = load_records(project_path(args.input))
        else:
            raise ValueError("请提供跟踪记录文件，或使用 --demo 运行主体跟踪器")
        if not records:
            raise ValueError("记录中没有可显示的 bbox_xyxy")
        for frame_id, tracks in records.items():
            matched = sum(
                _as_bool(track.get("matched_this_frame", False))
                for track in tracks
            )
            lifecycle = ",".join(
                f"{track.get('track_id')}:{track.get('lifecycle', '?')}"
                for track in tracks
            )
            costs = [
                track.get("association_cost")
                for track in tracks
                if track.get("association_cost") is not None
            ]
            print(
                f"frame={frame_id} tracks={len(tracks)} matched={matched} "
                f"states=[{lifecycle}] costs={costs}"
            )
            if args.headless:
                continue
            if demo_camera is not None:
                image = demo_camera.render_frame(int(frame_id))
            else:
                image = np.zeros((args.height, args.width, 3), np.uint8)
            annotated = draw_tracks(image, tracks, int(frame_id))
            if demo_camera is None:
                cv2.putText(
                    annotated,
                    "No source image attached",
                    (20, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (150, 160, 170),
                    1,
                    cv2.LINE_AA,
                )
            cv2.imshow("MiniRadar Tracker Test", annotated)
            if cv2.waitKey(args.interval_ms) & 0xFF in (ord("q"), 27):
                break
        return 0
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError, cv2.error) as error:
        print(f"跟踪器测试失败：{error}", file=sys.stderr)
        return 2
    finally:
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
