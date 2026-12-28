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
from evaluation import benchmark_file, write_report
from tool.common.media import camera_source
from tool.common.paths import project_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="固定输入采集/解码性能基准")
    parser.add_argument("--source", choices=("video", "mindvision", "synthetic"), default="video")
    parser.add_argument("--input", help="--source video 时的视频文件")
    parser.add_argument("--records", help="轨迹 CSV/JSON/JSONL，执行离线定位与耗时评估")
    parser.add_argument("--serial", help="MindVision 相机序列号")
    parser.add_argument("--exposure-us", type=int, default=11000)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--output", default="data/results/benchmark.json")
    parser.add_argument("--csv", help="可选的逐帧耗时 CSV 路径")
    return parser


def summarize(samples_ms: list[float], source: str, metadata: dict | None = None) -> dict:
    elapsed = sum(samples_ms) / 1000
    values = np.asarray(samples_ms, dtype=np.float64)
    return {
        "schema": "miniradar.capture_benchmark.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "metadata": metadata,
        "frame_count": len(samples_ms),
        "elapsed_s": elapsed,
        "throughput_fps": len(samples_ms) / elapsed if elapsed > 0 else 0.0,
        "latency_ms_mean": float(np.mean(values)) if len(values) else None,
        "latency_ms_p50": float(np.percentile(values, 50)) if len(values) else None,
        "latency_ms_p95": float(np.percentile(values, 95)) if len(values) else None,
        "latency_ms_max": float(np.max(values)) if len(values) else None,
        "measurement_scope": "图像采集/视频解码；未包含检测、跟踪或定位算法",
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.frames < 1:
        print("--frames 必须大于 0", file=sys.stderr)
        return 2
    if args.records:
        try:
            report = benchmark_file(project_path(args.records))
            output = write_report(report, project_path(args.output))
            metrics = report["metrics"]
            print(f"评估记录：{metrics['row_count']} 行/{metrics['frame_count']} 帧")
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
            mean_recovery = metrics["occlusion_recovery_time_mean_s"]
            if mean_recovery is not None:
                print(f"遮挡恢复时间均值：{mean_recovery:.4f} s")
            print(f"报告：{output}")
            return 0
        except (OSError, ValueError, json.JSONDecodeError) as error:
            print(f"离线评估失败：{error}", file=sys.stderr)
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
