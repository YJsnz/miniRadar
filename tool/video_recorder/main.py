"""录制原始视频帧，并为每帧保存主机时间戳和相机元数据。"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import sys
import time

import cv2

from camera import MindVisionCameraError
from tool.common.media import camera_source
from tool.common.paths import project_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MindVision 相机或显式模拟源录像工具")
    parser.add_argument("--source", choices=("mindvision", "synthetic"), default="mindvision")
    parser.add_argument("--serial")
    parser.add_argument("--exposure-us", type=int, default=11000)
    parser.add_argument("--gain", type=int, default=160, help="模拟增益，64～256")
    parser.add_argument("--output", help="视频路径；缺省写入 data/videos/时间戳.mp4")
    parser.add_argument("--fps", type=float, default=30.0, help="编码器标称帧率")
    parser.add_argument("--frames", type=int, default=0, help="录制帧数，0 表示按 q 或 Ctrl+C 结束")
    parser.add_argument("--headless", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.fps <= 0 or args.frames < 0:
        print("--fps 必须大于 0，--frames 不能小于 0", file=sys.stderr)
        return 2
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    video_path = project_path(args.output or f"data/videos/{stamp}.mp4")
    video_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = video_path.with_suffix(".csv")
    writer = None
    count = 0
    start = time.monotonic()
    try:
        with camera_source(
            args.source,
            args.exposure_us,
            args.serial,
            analog_gain=args.gain if args.source == "mindvision" else None,
        ) as camera:
            metadata = camera.get_metadata()
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                rows = csv.writer(stream)
                rows.writerow(("frame_id", "timestamp_s", "captured_at_utc", "width", "height", "metadata_json"))
                print(json.dumps(metadata, ensure_ascii=False, indent=2, default=str))
                while args.frames == 0 or count < args.frames:
                    frame_started = time.monotonic()
                    frame = camera.read()
                    if writer is None:
                        height, width = frame.shape[:2]
                        writer = cv2.VideoWriter(
                            str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width, height)
                        )
                        if not writer.isOpened():
                            raise OSError(f"无法创建视频文件：{video_path}")
                    timestamp = time.monotonic()
                    captured_at = datetime.now(timezone.utc).isoformat()
                    writer.write(frame)
                    rows.writerow((count, f"{timestamp:.9f}", captured_at, frame.shape[1], frame.shape[0],
                                   json.dumps(metadata, ensure_ascii=False, default=str)))
                    stream.flush()
                    count += 1
                    if not args.headless:
                        cv2.imshow("MiniRadar Video Recorder", frame)
                        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                            break
                    if count % 100 == 0:
                        print(f"已录制 {count} 帧")
                    if args.source == "synthetic":
                        time.sleep(max(0, 1 / args.fps - (time.monotonic() - frame_started)))
        elapsed = max(time.monotonic() - start, 1e-9)
        print(f"视频：{video_path}\n时间戳 sidecar：{csv_path}\n帧数：{count}，采集速率：{count / elapsed:.2f} FPS")
        return 0
    except KeyboardInterrupt:
        print("收到 Ctrl+C，已停止录制。")
        return 130
    except (OSError, RuntimeError, ValueError, MindVisionCameraError, cv2.error) as error:
        print(f"录制失败：{error}", file=sys.stderr)
        return 2
    finally:
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
