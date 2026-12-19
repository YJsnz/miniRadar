"""显示跟踪器导出的框、身份、匹配状态和关联诊断字段。"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
import sys

import cv2
import numpy as np

from camera.synthetic import SyntheticCamera, synthetic_frame
from detector.synthetic import SyntheticDetector
from tracking.tracker import Tracker, TrackerConfig
from tool.common.paths import project_path
from tool.common.paths import load_yaml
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
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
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
                {**item, "bbox_xyxy": _bbox(item)} for item in items if _bbox(item) is not None
            )
        elif _bbox(row) is not None:
            frames[frame_id].append({**row, "bbox_xyxy": _bbox(row)})
    return dict(sorted(frames.items()))


def run_tracker_demo(
    count: int,
    width: int = 1280,
    height: int = 720,
    *,
    dropout_every: int = 0,
    noise_px: float = 0.0,
) -> dict[int, list[dict]]:
    """在确定性模拟检测上运行实际 Tracker，返回逐帧诊断记录。"""
    config_mapping = load_yaml("config/tracker.yaml")
    if not isinstance(config_mapping, dict):
        raise ValueError("config/tracker.yaml 顶层必须是映射")
    tracker = Tracker(TrackerConfig.from_mapping(config_mapping))
    camera = SyntheticCamera(
        width=width,
        height=height,
        fps=30.0,
        max_frames=count,
        realtime=False,
    )
    detector = SyntheticDetector(
        start_frame=0,
        dropout_every=dropout_every,
        noise_px=noise_px,
        max_vehicles=2,
    )
    records: dict[int, list[dict]] = {}
    camera.open()
    try:
        for index in range(count):
            frame = camera.read()
            detection_result = detector.detect(frame)
            timestamp = (
                camera.last_timestamp_s
                if camera.last_timestamp_s is not None
                else index / 30.0
            )
            result = tracker.update(timestamp, detection_result.vehicles)
            records[index] = [
                {
                    "track_id": track.track_id,
                    "robot_id": track.robot_id,
                    "bbox_xyxy": list(track.bbox_xyxy),
                    "matched_this_frame": track.matched_this_frame,
                    "age": track.age,
                    "missed_time_s": track.missed_time_s,
                    "association_cost": track.association_cost,
                    "lifecycle": track.lifecycle,
                    "association_cost_matrix_shape": list(result.cost_matrix.shape),
                    "gate_count": int(result.gate_mask.sum()),
                }
                for track in result.tracks
            ]
    finally:
        camera.close()
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="回放跟踪记录，或运行确定性 Tracker 演示")
    parser.add_argument("input", nargs="?", help="CSV/JSON/JSONL 跟踪记录")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="在确定性模拟检测上运行实际 Tracker（模拟，不代表实机结果）",
    )
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--interval-ms", type=int, default=40)
    parser.add_argument("--dropout-every", type=int, default=0, help="模拟检测器每 N 帧漏检一次")
    parser.add_argument("--noise-px", type=float, default=0.0, help="模拟检测框像素抖动")
    parser.add_argument("--output", help="将演示诊断记录写成 JSONL")
    parser.add_argument("--headless", action="store_true", help="只列出逐帧轨迹摘要")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.demo:
            if args.frames < 1:
                raise ValueError("--frames 必须大于 0")
            records = run_tracker_demo(
                args.frames,
                args.width,
                args.height,
                dropout_every=args.dropout_every,
                noise_px=args.noise_px,
            )
            print(
                "DEMO：已在确定性模拟检测上运行实际 Tracker"
                "（Box Kalman + 匈牙利关联 + 生命周期 + 身份管理）。"
            )
            if args.output:
                output_path = project_path(args.output)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                with output_path.open("w", encoding="utf-8") as stream:
                    for frame_id, tracks in records.items():
                        stream.write(
                            json.dumps(
                                {"frame_id": frame_id, "tracks": tracks},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                print(f"诊断记录：{output_path}")
        elif args.input:
            records = load_records(project_path(args.input))
        else:
            raise ValueError("请提供跟踪记录文件，或使用 --demo 检查工具显示")
        if not records:
            raise ValueError("记录中没有可显示的 bbox_xyxy")
        for frame_id, tracks in records.items():
            matched = sum(_as_bool(track.get("matched_this_frame", False)) for track in tracks)
            costs = [
                f"{track.get('track_id', '?')}:{float(track['association_cost']):.3f}"
                for track in tracks
                if track.get("association_cost") not in (None, "")
            ]
            cost_text = f" costs=[{', '.join(costs)}]" if costs else ""
            print(f"frame={frame_id} tracks={len(tracks)} matched={matched}{cost_text}")
            if args.headless:
                continue
            image = synthetic_frame(frame_id, args.width, args.height) if args.demo else np.zeros(
                (args.height, args.width, 3), np.uint8
            )
            annotated = draw_tracks(image, tracks, frame_id)
            if not args.demo:
                cv2.putText(annotated, "No source image attached", (20, 58), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (150, 160, 170), 1, cv2.LINE_AA)
            cv2.imshow("MiniRadar Tracker Test", annotated)
            if cv2.waitKey(args.interval_ms) & 0xFF in (ord("q"), 27):
                break
        return 0
    except (
        OSError,
        ValueError,
        RuntimeError,
        json.JSONDecodeError,
        cv2.error,
    ) as error:
        print(f"跟踪器回放失败：{error}", file=sys.stderr)
        return 2
    finally:
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
