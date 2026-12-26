"""MiniRadar RoboMaster 赛场雷达操作台入口。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence


ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "MiniRadar PyQt 雷达操作界面：左侧战术地图与控制台，"
            "右上实时相机画面，右下系统日志。"
        )
    )
    parser.add_argument(
        "--config",
        default="config/system.yaml",
        help="主配置文件（默认 config/system.yaml）",
    )
    parser.add_argument(
        "--source",
        choices=("mindvision", "industrial", "webcam", "video"),
        help="真实输入源；缺省时读取 config/camera.yaml（industrial 等价 mindvision）",
    )
    parser.add_argument("--serial", help="MindVision 相机序列号")
    parser.add_argument(
        "--exposure-us",
        type=int,
        help="MindVision 曝光时间（μs）",
    )
    parser.add_argument("--video", help="--source video 时的视频文件")
    parser.add_argument(
        "--device",
        default="auto",
        help="真实模型推理设备（auto/cpu/cuda:0 等）",
    )
    parser.add_argument(
        "--intrinsics",
        help="覆盖相机内参配置路径（默认 config/camera_intrinsics.yaml）",
    )
    parser.add_argument(
        "--homography",
        help="覆盖单应性配置路径（默认 config/homography.yaml）",
    )
    parser.add_argument(
        "--fullscreen",
        action="store_true",
        help="全屏启动界面",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.exposure_us is not None and not 4 <= args.exposure_us <= 32400:
        print("--exposure-us 应在 4～32400 μs 范围内", file=sys.stderr)
        return 2
    try:
        from ui.radar_window import run_radar_app
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 2
    engine_options = {
        "config_path": args.config,
        "source": args.source,
        "serial": args.serial,
        "exposure_us": args.exposure_us,
        "video_path": args.video,
        "device": args.device,
        "intrinsics_path": args.intrinsics,
        "homography_path": args.homography,
    }
    try:
        return run_radar_app(
            engine_options=engine_options,
            fullscreen=args.fullscreen,
        )
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f"雷达界面运行失败：{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
