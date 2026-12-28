"""对比原始与矫正图像，并验证输入尺寸匹配。"""

from __future__ import annotations

import argparse
import sys

import cv2

from camera import MindVisionCamera, MindVisionCameraError
from core.config import load_intrinsics_config
from localization.calibration import IntrinsicsCalibration
from localization.undistort import Undistorter
from tool.camera_undistort.gui import comparison_image
from tool.common.paths import load_yaml, project_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="相机原图/去畸变对照工具")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="待检查图片")
    source.add_argument("--camera", action="store_true", help="从 MindVision SDK 实时取流")
    parser.add_argument("--intrinsics", default="config/camera_intrinsics.yaml")
    parser.add_argument("--serial", help="实时相机序列号")
    parser.add_argument("--exposure-us", type=int, default=11000)
    parser.add_argument("--output", default="data/results/undistort-comparison.png")
    parser.add_argument("--frames", type=int, default=1, help="实时模式处理帧数")
    parser.add_argument("--grid", action="store_true", help="叠加网格检查边缘形变")
    parser.add_argument("--headless", action="store_true", help="不显示窗口，只保存结果")
    return parser


def make_processor(path: str) -> Undistorter:
    """加载内参并构造主体模块的全图去畸变器。"""

    config = load_intrinsics_config(project_path(path))
    calibration = IntrinsicsCalibration.from_config(config)
    return Undistorter(calibration)


def make_undistorter(path: str):
    """兼容旧调用：仍返回 ``(原 YAML 字典, maps, image_size)``。"""

    values = load_yaml(path)
    processor = make_processor(path)
    return values, processor.maps, processor.image_size


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.frames < 1:
        print("--frames 必须大于 0", file=sys.stderr)
        return 2
    try:
        processor = make_processor(args.intrinsics)
        target = project_path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)

        def process(frame):
            corrected = processor.apply(frame)
            comparison = comparison_image(frame, corrected, args.grid)
            if not cv2.imwrite(str(target), comparison):
                raise OSError(f"无法写入对照图：{target}")
            if not args.headless:
                cv2.imshow("原始图 | 去畸变图", comparison)
                cv2.waitKey(1)

        if args.input:
            frame = cv2.imread(str(project_path(args.input)), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"无法读取图片：{args.input}")
            process(frame)
        else:
            with MindVisionCamera(args.exposure_us, args.serial) as camera:
                for _ in range(args.frames):
                    process(camera.read())
                    if not args.headless and cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
        print(f"对照图已保存：{target}")
        return 0
    except (OSError, ValueError, MindVisionCameraError, cv2.error) as error:
        print(f"去畸变检查失败：{error}", file=sys.stderr)
        return 2
    finally:
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
