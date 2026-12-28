"""MindVision 相机取流、设备信息和基本帧率检查。"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import sys
import time

import cv2
import numpy as np

from camera import MindVisionCamera, MindVisionCameraError, enumerate_mindvision_devices
from tool.common.media import camera_source
from tool.common.paths import project_path, write_yaml_atomic
from tool.camera_test.gui import show_frame


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="迈德威视相机取流与参数检查")
    parser.add_argument("--list", action="store_true", help="只枚举 MindVision 设备，不打开取流")
    parser.add_argument("--source", choices=("mindvision", "synthetic"), default="mindvision",
                        help="synthetic 仅用于离线演练，不会在相机失败时自动切换")
    parser.add_argument("--serial", help="MindVision 相机序列号；多台设备时必填")
    parser.add_argument("--exposure-us", type=int, default=11000, help="曝光时间，4～32400 μs")
    parser.add_argument("--gain", type=int, default=160, help="模拟增益，64～256")
    parser.add_argument("--frames", type=int, default=150, help="采集帧数；0 表示按 q 退出")
    parser.add_argument("--timeout-ms", type=int, default=1000)
    parser.add_argument("--headless", action="store_true", help="不打开预览窗口")
    parser.add_argument("--save-config", metavar="PATH", help="将当前相机设置原子写入 YAML")
    parser.add_argument(
        "--exposure-sweep",
        help="逗号分隔的曝光值（μs），逐档实测帧率和画面亮度",
    )
    parser.add_argument("--report", metavar="PATH", help="写入 JSON 实机验收报告")
    return parser


def _sdk_statistics(camera: MindVisionCamera) -> dict:
    getter = getattr(camera.sdk, "CameraGetFrameStatistic", None)
    if not callable(getter):
        return {}
    statistic = getter(camera.handle)
    fields = ("iTotal", "iCapture", "iLost", "iError")
    return {
        field: int(getattr(statistic, field, 0))
        for field in fields
        if hasattr(statistic, field)
    }


def _measure_exposure(
    exposure_us: int,
    *,
    frames: int,
    serial: str | None,
    timeout_ms: int,
    analog_gain: int | None,
) -> dict:
    warmup = min(3, frames)
    with MindVisionCamera(
        exposure_time_us=exposure_us,
        device_serial=serial,
        timeout_ms=timeout_ms,
        analog_gain=analog_gain,
    ) as camera:
        metadata = camera.get_metadata()
        for _ in range(warmup):
            camera.read(timeout_ms / 1000.0)
        started = time.perf_counter()
        means = []
        stds = []
        for _ in range(frames):
            frame = camera.read(timeout_ms / 1000.0)
            means.append(float(frame.mean()))
            stds.append(float(frame.std()))
        elapsed = max(time.perf_counter() - started, 1e-9)
        statistics = _sdk_statistics(camera)
        mean = float(np.mean(means)) if means else None
        return {
            "requested_exposure_us": exposure_us,
            "actual_exposure_us": metadata.get("exposure_us"),
            "analog_gain": metadata.get("analog_gain"),
            "frames": frames,
            "elapsed_s": elapsed,
            "capture_fps": frames / elapsed,
            "brightness_mean": mean,
            "brightness_std": float(np.mean(stds)) if stds else None,
            "brightness_min_mean": float(np.min(means)) if means else None,
            "brightness_max_mean": float(np.max(means)) if means else None,
            "valid_frame": bool(
                mean is not None and mean > 5.0 and mean < 254.0 and np.mean(stds) > 5.0
            ),
            "sdk_statistics": statistics,
            "metadata": metadata,
        }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.frames < 0:
        print("--frames 必须大于或等于 0", file=sys.stderr)
        return 2
    if args.frames == 0 and args.headless and args.source == "synthetic":
        print("headless 模拟取流需要有限的 --frames", file=sys.stderr)
        return 2
    if args.list:
        try:
            print(json.dumps(enumerate_mindvision_devices(), ensure_ascii=False, indent=2))
            return 0
        except MindVisionCameraError as error:
            print(str(error), file=sys.stderr)
            return 2

    if args.save_config:
        target = project_path(args.save_config)
        write_yaml_atomic(target, {
            "source": "industrial" if args.source == "mindvision" else "synthetic",
            "serial": args.serial,
            "exposure_us": args.exposure_us,
            "gain": args.gain,
            "timeout_ms": args.timeout_ms,
        })
        print(f"相机参数已写入：{target}")

    if args.exposure_sweep:
        try:
            if args.source != "mindvision":
                raise ValueError("--exposure-sweep 只能用于真实 MindVision 相机")
            exposures = [
                int(item.strip())
                for item in args.exposure_sweep.split(",")
                if item.strip()
            ]
            if not exposures or any(
                value < 4 or value > 32400 for value in exposures
            ):
                raise ValueError("曝光值必须在 4～32400 μs 范围内")
            sample_count = args.frames if args.frames > 0 else 60
            results = [
                _measure_exposure(
                    exposure,
                    frames=sample_count,
                    serial=args.serial,
                    timeout_ms=args.timeout_ms,
                    analog_gain=args.gain,
                )
                for exposure in exposures
            ]
            for index, item in enumerate(results):
                item["brightness_drop_anomaly"] = bool(
                    index > 0
                    and item["brightness_mean"] is not None
                    and results[index - 1]["brightness_mean"] is not None
                    and item["brightness_mean"]
                    < results[index - 1]["brightness_mean"] * 0.5
                )
            detected_serial = results[0]["metadata"]["device"].get("serial")
            report = {
                "schema": "miniradar.hardware_camera_acceptance.v1",
                "tested_at_utc": datetime.now(timezone.utc).isoformat(),
                "verification_kind": "real_mindvision_camera",
                "serial": args.serial or detected_serial,
                "exposure_results": results,
            }
            if args.report:
                target = project_path(args.report)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(
                    json.dumps(
                        report,
                        ensure_ascii=False,
                        indent=2,
                        default=str,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                print(f"实机验收报告：{target}")
            for item in results:
                print(
                    f"exposure={item['requested_exposure_us']} μs "
                    f"actual={item['actual_exposure_us']} μs "
                    f"FPS={item['capture_fps']:.2f} "
                    f"brightness={item['brightness_mean']:.2f} "
                    f"std={item['brightness_std']:.2f} "
                    f"valid={item['valid_frame']} "
                    f"anomaly={item['brightness_drop_anomaly']} "
                    f"lost={item['sdk_statistics'].get('iLost', 'n/a')}"
                )
            return 0
        except (MindVisionCameraError, RuntimeError, ValueError, OSError) as error:
            print(f"实机验收失败：{error}", file=sys.stderr)
            return 2

    count = 0
    started = time.monotonic()
    try:
        with camera_source(
            args.source,
            args.exposure_us,
            args.serial,
            args.timeout_ms,
            analog_gain=args.gain if args.source == "mindvision" else None,
        ) as camera:
            print(json.dumps(camera.get_metadata(), ensure_ascii=False, indent=2, default=str))
            while args.frames == 0 or count < args.frames:
                frame = camera.read(args.timeout_ms / 1000)
                count += 1
                if not args.headless:
                    elapsed = max(time.monotonic() - started, 1e-9)
                    if show_frame(frame, count, count / elapsed, args.source):
                        break
            elapsed = max(time.monotonic() - started, 1e-9)
            print(f"已采集 {count} 帧，耗时 {elapsed:.3f} s，平均 {count / elapsed:.2f} FPS")
        return 0
    except (MindVisionCameraError, RuntimeError, ValueError, cv2.error) as error:
        print(f"相机取流失败：{error}", file=sys.stderr)
        return 2
    finally:
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
