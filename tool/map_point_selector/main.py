"""从相机图片和场地图选取像素到世界坐标的点对。"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import sys

import cv2

from tool.map_generator.main import generate_map
from tool.map_point_selector.gui import PointSelector
from tool.common.paths import project_path, write_yaml_atomic


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="交互式图像/地图标定对应点选择器")
    parser.add_argument("--image", required=True, help="用于标定的相机图像")
    parser.add_argument("--map", help="俯视地图 PNG；缺省时根据场地尺寸生成临时网格")
    parser.add_argument("--width-m", type=float, default=8.0)
    parser.add_argument("--height-m", type=float, default=8.0)
    parser.add_argument("--pixels-per-meter", type=int, default=100)
    parser.add_argument("--geometry-id", default="", help="绑定相机内参档案 ID")
    parser.add_argument("--output", default="config/homography.yaml")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.width_m <= 0 or args.height_m <= 0 or args.pixels_per_meter <= 0:
        print("场地尺寸和比例尺必须大于 0", file=sys.stderr)
        return 2
    image = cv2.imread(str(project_path(args.image)), cv2.IMREAD_COLOR)
    if image is None:
        print(f"无法读取相机图像：{args.image}", file=sys.stderr)
        return 2
    try:
        if args.map:
            map_image = cv2.imread(str(project_path(args.map)), cv2.IMREAD_COLOR)
            if map_image is None:
                raise ValueError(f"无法读取地图图片：{args.map}")
        else:
            map_image = generate_map(args.width_m, args.height_m, args.pixels_per_meter, 1.0)
        pairs = PointSelector(image, map_image, args.width_m, args.height_m).run()
        if len(pairs) < 4:
            print("至少需要 4 组图像/地面对应点；本次不写入标定文件。", file=sys.stderr)
            return 1
        output = write_yaml_atomic(args.output, {
            "schema": "miniradar.homography.v1",
            "valid": False,
            "validation_confirmed": False,
            "geometry_id": args.geometry_id or None,
            "transform": "image_px_to_world_m",
            "image_size": [image.shape[1], image.shape[0]],
            "map_size": [args.width_m, args.height_m],
            "origin": "bottom_left",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "correspondences": pairs,
            "validation_points": [],
            "note": "对应点已保存，拟合与独立验证尚未完成。",
        })
        print(f"已保存 {len(pairs)} 组对应点：{output}")
        return 0
    except (OSError, ValueError, cv2.error) as error:
        print(f"选点工具失败：{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
