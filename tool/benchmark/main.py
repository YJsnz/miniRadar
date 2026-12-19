"""对视频解码、MindVision 采集或显式模拟输入做吞吐量基准。"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import sys
import time

import cv2
import numpy as np

from camera import MindVisionCameraError
from evaluation.benchmark import (
    evaluate_trajectory_file,
    latency_summary,
    write_report,
)
from tool.common.media import camera_source
from tool.common.paths import project_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="固定输入采集/解码性能基准，或离线轨迹指标评估"
    )
    parser.add_argument("--source", choices=("video", "mindvision", "synthetic"), default="video")
    parser.add_argument("--input", help="--source video 时的视频文件")
    parser.add_argument(
        "--trajectory",
        help="离线轨迹 CSV/JSON/JSONL；提供时评估定位/抖动/遮挡/性能统计",
    )
    parser.add_argument("--serial", help="MindVision 相机序列号")
    parser.add_argument("--exposure-us", type=int, default=11000)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--output", default="data/results/benchmark.json")
    parser.add_argument("--csv", help="可选的逐帧耗时 CSV 路径")
    return parser


def summarize(samples_ms: list[float], source: str, metadata: dict | None = None) -> dict:
    elapsed = sum(samples_ms) / 1000
    values = np.asarray(samples_ms, dtype=np.float64)
    latency = latency_summary(samples_ms)
    return {
        "schema": "miniradar.capture_benchmark.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "metadata": metadata,
        "frame_count": len(samples_ms),
        "elapsed_s": elapsed,
        "throughput_fps": len(samples_ms) / elapsed if elapsed > 0 else 0.0,
        "latency_ms_mean": latency["latency_ms_mean"] if len(values) else None,
        "latency_ms_p50": latency["latency_ms_p50"] if len(values) else None,
        "latency_ms_p95": latency["latency_ms_p95"] if len(values) else None,
        "latency_ms_max": latency["latency_ms_max"] if len(values) else None,
        "measurement_scope": "图像采集/视频解码；未包含检测、跟踪或定位算法",
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.trajectory:
        try:
            report = evaluate_trajectory_file(args.trajectory)
            output = write_report(args.output, report)
            metrics = report["metrics"]
            if metrics["has_reference"]:
                position = metrics["position"]
                print(
                    "离线轨迹评估：RMSE={:.4f} m, MAE={:.4f} m, P95={:.4f} m".format(
                        position["rmse_m"],
                        position["mae_m"],
                        position["p95_m"],
                    )
                )
            else:
                print("离线轨迹评估：无参考真值，不报告绝对定位 RMSE/MAE/P95。")
            print(f"报告：{output}")
            return 0
        except (OSError, ValueError, RuntimeError) as error:
            print(f"轨迹评估失败：{error}", file=sys.stderr)
            return 2
    if args.frames < 1:
        print("--frames 必须大于 0", file=sys.stderr)
        return 2
    if args.source == "video" and not args.input:
        print("--source video 需要 --input 视频路径", file=sys.stderr)
        return 2

    samples: list[float] = []
    metadata = None
    cap = None
    try:
        if args.source == "video":
            input_path = project_path(args.input)
            cap = cv2.VideoCapture(str(input_path))
            if not cap.isOpened():
                raise ValueError(f"无法打开视频：{input_path}")
            metadata = {
                "video": str(input_path),
                "fps": cap.get(cv2.CAP_PROP_FPS),
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            }
            while len(samples) < args.frames:
                started = time.perf_counter()
                ok, _ = cap.read()
                elapsed = (time.perf_counter() - started) * 1000
                if not ok:
                    break
                samples.append(elapsed)
        else:
            with camera_source(args.source, args.exposure_us, args.serial) as camera:
                metadata = camera.get_metadata()
                for _ in range(args.frames):
                    started = time.perf_counter()
                    camera.read()
                    samples.append((time.perf_counter() - started) * 1000)

        if not samples:
            raise ValueError("没有成功读取任何帧")
        report = summarize(samples, args.source, metadata)
        output = project_path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.csv:
            csv_path = project_path(args.csv)
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("frame_id", "latency_ms"))
                writer.writerows(enumerate(samples))
        print(f"读取 {len(samples)} 帧，吞吐 {report['throughput_fps']:.2f} FPS")
        print(f"读帧耗时 mean/p95/max: {report['latency_ms_mean']:.3f}/"
              f"{report['latency_ms_p95']:.3f}/{report['latency_ms_max']:.3f} ms")
        print(f"报告：{output}")
        return 0
    except (OSError, ValueError, MindVisionCameraError, cv2.error) as error:
        print(f"基准测试失败：{error}", file=sys.stderr)
        return 2
    finally:
        if cap is not None:
            cap.release()


if __name__ == "__main__":
    raise SystemExit(main())
