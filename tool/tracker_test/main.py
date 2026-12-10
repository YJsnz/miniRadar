"""显示跟踪器导出的框、身份、匹配状态和关联诊断字段。"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
import sys

import cv2
import numpy as np

from tool.common.paths import project_path
from tool.tracker_test.gui import draw_tracks
from tool.common.media import synthetic_frame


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


def demo_records(count: int) -> dict[int, list[dict]]:
    return {
        index: [
            {"track_id": 1, "robot_id": 3, "bbox_xyxy": [120 + index * 3, 180, 220 + index * 3, 270],
             "matched_this_frame": index % 7 != 0, "age": index + 1, "missed_time_s": 0.0},
            {"track_id": 2, "robot_id": 4, "bbox_xyxy": [640 - index * 2, 300, 730 - index * 2, 390],
             "matched_this_frame": True, "age": index + 1, "missed_time_s": 0.0},
        ] for index in range(count)
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="回放 tracker 状态或输入显式可视化演示")
    parser.add_argument("input", nargs="?", help="CSV/JSON/JSONL 跟踪记录")
    parser.add_argument("--demo", action="store_true", help="使用标记为演示的固定框序列")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--interval-ms", type=int, default=40)
    parser.add_argument("--headless", action="store_true", help="只列出逐帧轨迹摘要")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.demo:
            records = demo_records(args.frames)
            print("DEMO：固定身份和边界框仅用于检查显示，不执行跟踪或身份关联。")
        elif args.input:
            records = load_records(project_path(args.input))
        else:
            raise ValueError("请提供跟踪记录文件，或使用 --demo 检查工具显示")
        if not records:
            raise ValueError("记录中没有可显示的 bbox_xyxy")
        for frame_id, tracks in records.items():
            matched = sum(_as_bool(track.get("matched_this_frame", False)) for track in tracks)
            print(f"frame={frame_id} tracks={len(tracks)} matched={matched}")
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
    except (OSError, ValueError, json.JSONDecodeError, cv2.error) as error:
        print(f"跟踪器回放失败：{error}", file=sys.stderr)
        return 2
    finally:
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
