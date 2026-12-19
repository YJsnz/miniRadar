"""MindVision 相机取流、设备信息和基本帧率检查。"""

from __future__ import annotations

import argparse
import json
import sys
import time

import cv2

from camera import MindVisionCameraError, enumerate_mindvision_devices
from core.config import CameraConfig
from tool.common.media import camera_source
from tool.common.paths import load_yaml, project_path, write_yaml_atomic
from tool.camera_test.gui import show_frame


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="迈德威视相机取流与参数检查")
    parser.add_argument("--list", action="store_true", help="只枚举 MindVision 设备，不打开取流")
    parser.add_argument("--source", choices=("mindvision", "synthetic"), default="mindvision",
                        help="synthetic 仅用于离线演练，不会在相机失败时自动切换")
    parser.add_argument("--serial", help="MindVision 相机序列号；多台设备时必填")
    parser.add_argument("--exposure-us", type=int, default=11000, help="曝光时间，4～32400 μs")
    parser.add_argument("--frames", type=int, default=150, help="采集帧数；0 表示按 q 退出")
    parser.add_argument("--timeout-ms", type=int, default=1000)
    parser.add_argument("--headless", action="store_true", help="不打开预览窗口")
    parser.add_argument("--save-config", metavar="PATH", help="将当前相机设置原子写入 YAML")
    return parser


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
        document: dict = {}
        if target.is_file():
            loaded = load_yaml(target)
            if not isinstance(loaded, dict):
                raise ValueError(f"现有相机配置顶层必须是映射：{target}")
            document = dict(loaded)
        document.setdefault("schema", "miniradar.camera.v1")
        document["source"] = (
            "mindvision" if args.source == "mindvision" else "synthetic"
        )
        document["serial"] = args.serial
        document["timeout_ms"] = args.timeout_ms
        # 旧版工具曾写顶层 exposure_us；主配置不允许该字段，迁移到 mindvision 段。
        document.pop("exposure_us", None)
        mindvision = (
            dict(document["mindvision"])
            if isinstance(document.get("mindvision"), dict)
            else {}
        )
        mindvision.update(
            {
                "exposure_us": args.exposure_us,
                "device_serial": args.serial,
                "timeout_ms": args.timeout_ms,
            }
        )
        mindvision.setdefault("require_single", True)
        document["mindvision"] = mindvision
        CameraConfig.from_mapping(document)
        target = write_yaml_atomic(target, document)
        print(f"相机参数已写入：{target}")

    count = 0
    started = time.monotonic()
    try:
        with camera_source(args.source, args.exposure_us, args.serial, args.timeout_ms) as camera:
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
