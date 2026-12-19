"""按米制尺寸生成可用于标定选点的俯视网格地图。"""

from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np

from tool.common.paths import project_path, write_yaml_atomic


def generate_map(width_m: float, height_m: float, pixels_per_meter: int, grid_m: float) -> np.ndarray:
    if width_m <= 0 or height_m <= 0 or pixels_per_meter <= 0 or grid_m <= 0:
        raise ValueError("场地尺寸、比例尺和网格间距必须大于 0")
    width_px = round(width_m * pixels_per_meter) + 1
    height_px = round(height_m * pixels_per_meter) + 1
    if width_px > 16000 or height_px > 16000:
        raise ValueError("生成地图单边不能超过 16000 像素")
    image = np.full((height_px, width_px, 3), (246, 247, 244), dtype=np.uint8)
    grid_px = max(1, round(grid_m * pixels_per_meter))
    for x in range(0, width_px, grid_px):
        cv2.line(image, (x, 0), (x, height_px - 1), (218, 222, 221), 1)
    for y in range(0, height_px, grid_px):
        cv2.line(image, (0, y), (width_px - 1, y), (218, 222, 221), 1)
    cv2.rectangle(image, (0, 0), (width_px - 1, height_px - 1), (48, 55, 58), 2)
    return image


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="生成米制场地图 PNG")
    parser.add_argument("--width-m", type=float, default=8.0)
    parser.add_argument("--height-m", type=float, default=8.0)
    parser.add_argument("--pixels-per-meter", type=int, default=100)
    parser.add_argument("--grid-m", type=float, default=1.0)
    parser.add_argument("--output", default="assets/maps/field.png")
    parser.add_argument("--write-config", action="store_true", help="同步保存 config/map.yaml（保留 .bak）")
    parser.add_argument("--gui", action="store_true", help="打开场地尺寸预览窗口，S 保存、Q 取消")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.gui:
            from tool.map_generator.gui import choose_dimensions
            selection = choose_dimensions(args.width_m, args.height_m,
                                          args.pixels_per_meter, args.grid_m, generate_map)
            if selection is None:
                print("已取消地图生成。")
                return 0
            args.width_m, args.height_m, args.pixels_per_meter, args.grid_m = selection
        image = generate_map(args.width_m, args.height_m, args.pixels_per_meter, args.grid_m)
        output = project_path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), image):
            raise OSError(f"无法写入地图图片：{output}")
        if args.write_config:
            grid_cells = [
                max(1, int(round(args.width_m / args.grid_m))),
                max(1, int(round(args.height_m / args.grid_m))),
            ]
            config = write_yaml_atomic("config/map.yaml", {
                "schema": "miniradar.map.v1",
                "image": str(output.relative_to(project_path(".")))
                if output.is_relative_to(project_path(".")) else str(output),
                "width_m": args.width_m,
                "height_m": args.height_m,
                "grid_cells": grid_cells,
                "pixels_per_meter": args.pixels_per_meter,
                "grid_m": args.grid_m,
                "origin": "bottom_left",
                "x_axis": "right",
                "y_axis": "up",
            })
            print(f"地图参数已保存：{config}")
        print(f"地图已生成：{output}（{image.shape[1]}×{image.shape[0]} px）")
        return 0
    except (OSError, ValueError) as error:
        print(f"地图生成失败：{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
