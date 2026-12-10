"""对比原始与矫正图像，并验证输入尺寸匹配。"""

from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np

from camera import MindVisionCamera, MindVisionCameraError
from tool.camera_undistort.gui import comparison_image
from tool.common.paths import project_path, load_yaml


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


def make_undistorter(path: str):
    values = load_yaml(path)
    if not isinstance(values, dict) or values.get("valid") is not True:
        raise ValueError("内参文件缺失或 valid 未设为 true；请先完成内参标定")
    size = values.get("image_size")
    matrix = np.asarray(values.get("K"), dtype=np.float64)
    distortion = np.asarray(values.get("D"), dtype=np.float64).reshape(-1, 1)
    new_matrix = np.asarray(values.get("K_new", values.get("K")), dtype=np.float64)
    if (matrix.shape != (3, 3) or new_matrix.shape != (3, 3)
            or not np.isfinite(matrix).all() or not np.isfinite(new_matrix).all()):
        raise ValueError("K/K_new 必须是有限的 3×3 矩阵")
    if (not isinstance(size, list) or len(size) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in size)):
        raise ValueError("内参文件 image_size 必须为 [宽, 高]")
    if distortion.size != 5 or not np.isfinite(distortion).all():
        raise ValueError("当前工具只支持有限的 OpenCV 五参数 D=[k1,k2,p1,p2,k3]")
    maps = cv2.initUndistortRectifyMap(
        matrix, distortion, None, new_matrix, tuple(map(int, size)), cv2.CV_16SC2
    )
    return values, maps, tuple(map(int, size))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.frames < 1:
        print("--frames 必须大于 0", file=sys.stderr)
        return 2
    try:
        _, maps, expected_size = make_undistorter(args.intrinsics)
        target = project_path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)

        def process(frame):
            if frame.shape[1::-1] != expected_size:
                raise ValueError(
                    f"帧尺寸 {frame.shape[1]}×{frame.shape[0]} 与内参尺寸 "
                    f"{expected_size[0]}×{expected_size[1]} 不一致"
                )
            corrected = cv2.remap(frame, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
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
