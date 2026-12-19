"""相机内参采集与标定命令行工具。"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import cv2

from localization.calibration import compute_geometry_id, parse_intrinsics_mapping
from tool.camera_intrinsics.capture import capture_session
from tool.camera_intrinsics.chessboard import calibrate_images, collect_images
from tool.common.paths import project_path, write_yaml_atomic


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MindVision 棋盘格内参采集和解算工具")
    subparsers = parser.add_subparsers(dest="command")
    capture = subparsers.add_parser("capture", help="使用迈德威视 SDK 采集棋盘格图片")
    capture.add_argument("--output", default="data/calibration/intrinsics")
    capture.add_argument("--serial")
    capture.add_argument("--exposure-us", type=int, default=11000)
    capture.add_argument("--columns", type=int, required=True, help="棋盘格横向内角点数")
    capture.add_argument("--rows", type=int, required=True, help="棋盘格纵向内角点数")
    capture.add_argument("--square-mm", type=float, required=True, help="实测方格边长，单位 mm")
    capture.add_argument("--max-samples", type=int, default=40)
    capture.add_argument("--lens", default="", help="人工记录镜头型号")
    capture.add_argument("--focus", default="", help="人工记录对焦环位置/状态")

    calibrate = subparsers.add_parser("calibrate", help="从原始图片目录计算 K/D 并导出报告")
    calibrate.add_argument("--images", required=True)
    calibrate.add_argument("--columns", type=int, required=True)
    calibrate.add_argument("--rows", type=int, required=True)
    calibrate.add_argument("--square-mm", type=float, required=True)
    calibrate.add_argument("--output", default="config/camera_intrinsics.yaml")
    calibrate.add_argument("--max-rms-px", type=float, default=2.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        if args.command == "capture":
            if args.max_samples < 1:
                raise ValueError("--max-samples 必须大于 0")
            capture_session(
                project_path(args.output), args.columns, args.rows, args.square_mm,
                serial=args.serial, exposure_us=args.exposure_us, max_samples=args.max_samples,
                lens=args.lens, focus=args.focus,
            )
            return 0

        if args.max_rms_px <= 0:
            raise ValueError("--max-rms-px 必须大于 0")
        image_paths = collect_images(project_path(args.images))
        result = calibrate_images(image_paths, args.columns, args.rows, args.square_mm)
        result["created_at_utc"] = datetime.now(timezone.utc).isoformat()
        result["source_directory"] = str(project_path(args.images))
        metadata_path = project_path(args.images) / "camera_metadata.json"
        if metadata_path.is_file():
            result["capture_metadata"] = json.loads(metadata_path.read_text(encoding="utf-8"))
        else:
            result["capture_metadata"] = {"camera_mode": "imported_images", "device": None}
        geometry_profile = {
            "camera_mode": result["capture_metadata"].get("camera_mode"),
            "device": result["capture_metadata"].get("device"),
            "resolution": result["capture_metadata"].get("resolution"),
            "image_size": result["image_size"],
            "K": result["K"],
            "D": result["D"],
            "K_new": result["K_new"],
            "lens": result["capture_metadata"].get("lens"),
            "focus": result["capture_metadata"].get("focus"),
        }
        result["geometry_id"] = compute_geometry_id(geometry_profile)
        result["quality_check"] = {
            "max_rms_px": args.max_rms_px,
            "passed": result["rms_px"] <= args.max_rms_px,
        }
        result["valid"] = result["quality_check"]["passed"]
        # 复用核心内参校验，保证写入配置可被主流程直接加载。
        parse_intrinsics_mapping(result, require_valid=False)
        output = write_yaml_atomic(project_path(args.output), result)
        report_path = output.with_suffix(".report.json")
        report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已使用 {len(result['accepted_images'])} 张图片完成求解")
        print(f"RMS={result['rms_px']:.4f} px；阈值={args.max_rms_px:.4f} px；通过={result['valid']}")
        print(f"内参：{output}\n报告：{report_path}")
        return 0 if result["valid"] else 1
    except (OSError, ValueError, RuntimeError, cv2.error, json.JSONDecodeError) as error:
        print(f"内参工具失败：{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
