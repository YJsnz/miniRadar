"""输入源与双层模型适配器的独立调试入口。"""

from __future__ import annotations

import argparse
import json
import sys
import time

import cv2

from camera import MindVisionCameraError
from core.config import load_detector_config
from core.types import VehicleDetection
from tool.common.media import camera_source
from tool.common.paths import project_path
from tool.detector_test.gui import annotate_input


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="车辆/装甲板双层检测器测试入口")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="图片输入")
    source.add_argument("--video", help="视频输入")
    source.add_argument("--camera", action="store_true", help="MindVision 实时输入")
    parser.add_argument("--serial", help="MindVision 相机序列号")
    parser.add_argument("--exposure-us", type=int, default=11000)
    parser.add_argument("--gain", type=int, default=160, help="模拟增益，64～256")
    parser.add_argument("--vehicle-model", help="车辆检测权重；缺省使用配置路径")
    parser.add_argument("--armor-model", help="装甲板检测权重；缺省使用配置路径")
    parser.add_argument("--config", default="config/detector.yaml")
    parser.add_argument("--device", help="覆盖配置中的推理设备：auto/cpu/cuda:0")
    parser.add_argument("--view-only", action="store_true", help="只验证取图和显示，不执行检测")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-frames", type=int, default=300)
    return parser


def _load_detector(args):
    config_path = project_path(args.config)
    config = load_detector_config(config_path)
    vehicle_path = (
        project_path(args.vehicle_model)
        if args.vehicle_model
        else config.vehicle.weights
    )
    armor_path = (
        project_path(args.armor_model)
        if args.armor_model
        else config.armor.weights
    )
    for path in (vehicle_path, armor_path):
        if not path.is_file():
            raise ValueError(f"模型文件不存在：{path}")

    from detector import Detector

    return Detector.from_files(
        vehicle_path,
        armor_path,
        config_path,
        args.device or config.device,
    )


def _result_summary(result: list[VehicleDetection]) -> list[dict]:
    return [
        {
            "bbox_xyxy": [round(value, 2) for value in vehicle.bbox_xyxy],
            "confidence": round(vehicle.confidence, 4),
            "armors": [
                {
                    "bbox_xyxy": [round(value, 2) for value in armor.bbox_xyxy],
                    "robot_id": armor.robot_id,
                    "confidence": round(armor.confidence, 4),
                }
                for armor in vehicle.armor_candidates
            ],
        }
        for vehicle in result
    ]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_frames < 1:
        print("--max-frames 必须大于 0", file=sys.stderr)
        return 2
    detector = None
    if not args.view_only:
        try:
            detector = _load_detector(args)
            print(f"推理设备：{detector.device}")
        except (OSError, ValueError, RuntimeError) as error:
            print(f"检测器尚未就绪：{error}", file=sys.stderr)
            return 2

    frame_count = 0
    cap = None

    def handle(frame, source_name):
        nonlocal frame_count
        start = time.perf_counter()
        result = detector.detect(frame) if detector is not None else None
        latency_ms = (time.perf_counter() - start) * 1000
        display = annotate_input(frame, frame_count, latency_ms, source_name, detector is None)
        if result is not None:
            draw = getattr(detector, "draw", None)
            if callable(draw):
                display = draw(display, result)
            print(
                f"frame={frame_count} inference_ms={latency_ms:.2f} "
                f"detections={json.dumps(_result_summary(result), ensure_ascii=False)}"
            )
        elif args.headless:
            print(f"frame={frame_count} shape={frame.shape[1]}x{frame.shape[0]} input_ms={latency_ms:.2f}")
        if not args.headless:
            cv2.imshow("MiniRadar Detector Test", display)
            return cv2.waitKey(1) & 0xFF in (ord("q"), 27)
        return False

    try:
        if args.image:
            frame = cv2.imread(str(project_path(args.image)), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"无法读取图片：{args.image}")
            handle(frame, "image")
        elif args.video:
            input_path = project_path(args.video)
            cap = cv2.VideoCapture(str(input_path))
            if not cap.isOpened():
                raise ValueError(f"无法打开视频：{input_path}")
            while frame_count < args.max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if handle(frame, "video"):
                    break
                frame_count += 1
        else:
            with camera_source(
                "mindvision",
                args.exposure_us,
                args.serial,
                analog_gain=args.gain,
            ) as camera:
                while frame_count < args.max_frames:
                    if handle(camera.read(), "mindvision"):
                        break
                    frame_count += 1
        print(f"输入预览完成：{frame_count + (1 if args.image else 0)} 帧；"
              f"检测执行={'是' if detector is not None else '否（view-only）'}")
        return 0
    except (OSError, ValueError, RuntimeError, MindVisionCameraError, cv2.error) as error:
        print(f"检测器测试失败：{error}", file=sys.stderr)
        return 2
    finally:
        if cap is not None:
            cap.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
