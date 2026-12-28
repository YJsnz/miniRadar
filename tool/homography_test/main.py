"""单应性矩阵拟合、独立点误差计算与交互投影检查。"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import sys

import cv2

from core.config import HomographyConfig, load_intrinsics_config
from localization.calibration import (
    CalibrationBundle,
    HomographyCalibration,
    IntrinsicsCalibration,
)
from localization.perspective import (
    fit_homography,
    pixels_to_world,
    validate_mapping,
    validation_statistics,
)
from tool.common.paths import load_yaml, project_path, write_yaml_atomic
from tool.homography_test.gui import inspect_homography


# 工具兼容旧名称；主体算法只保留 localization.perspective 一份实现。
fit_matrix = fit_homography
project = pixels_to_world


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="拟合并验证图像到世界坐标的单应性")
    parser.add_argument("--config", default="config/homography.yaml", help="对应点与单应性配置")
    parser.add_argument("--intrinsics", help="可选内参 YAML，用于检查 geometry_id")
    parser.add_argument("--point", nargs=4, action="append", metavar=("U", "V", "X", "Y"),
                        help="独立验证点：图像像素 u v、实测世界坐标 X Y（米），可重复")
    parser.add_argument("--ransac-threshold-m", type=float, default=0.05)
    parser.add_argument("--max-error-m", type=float, help="人工审阅后指定的验证误差上限")
    parser.add_argument("--confirm", action="store_true", help="确认独立验证后将标定标为 valid")
    parser.add_argument("--image", help="可选相机图片，用鼠标点击查看投影位置")
    parser.add_argument("--report", default="data/results/homography-validation.json")
    parser.add_argument("--output", default="config/homography.yaml")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.ransac_threshold_m <= 0:
            raise ValueError("RANSAC 阈值必须大于 0")
        values = load_yaml(args.config)
        if not isinstance(values, dict):
            raise ValueError("单应性配置必须是 YAML 映射")
        geometry_id = values.get("geometry_id")
        intrinsic_config = None
        if args.intrinsics:
            intrinsic_config = load_intrinsics_config(
                project_path(args.intrinsics)
            )
            intrinsic_model = IntrinsicsCalibration.from_config(intrinsic_config)
            if geometry_id and geometry_id != intrinsic_model.geometry_id:
                raise ValueError("单应性对应点与相机内参 geometry_id 不一致")
            declared_size = values.get("image_size")
            if declared_size is not None:
                if (
                    not isinstance(declared_size, (list, tuple))
                    or len(declared_size) != 2
                    or tuple(int(item) for item in declared_size)
                    != intrinsic_model.image_size
                ):
                    raise ValueError(
                        "单应性对应点 image_size 与相机内参分辨率不一致"
                    )
            values["image_size"] = list(intrinsic_model.image_size)
            geometry_id = intrinsic_model.geometry_id
        correspondences = values.get("correspondences", [])
        matrix, inliers = fit_homography(
            correspondences, args.ransac_threshold_m
        )
        independent_points = list(values.get("validation_points", []))
        independent_points.extend({"image_px": [row[0], row[1]], "world_xy_m": [row[2], row[3]]}
                                  for row in args.point or [])
        validation = validate_mapping(
            matrix,
            independent_points,
            map_size=values.get("map_size"),
        )
        mean_error, max_error = validation_statistics(validation)
        report = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "fit_point_count": len(correspondences),
            "inlier_indices": inliers,
            "H_image_px_to_world_m": matrix.tolist(),
            "independent_validation_points": validation,
            "validation_mean_error_m": mean_error,
            "validation_max_error_m": max_error,
            "geometry_id": geometry_id,
        }
        if args.max_error_m is not None:
            if args.max_error_m <= 0:
                raise ValueError("--max-error-m 必须大于 0")
            report["max_error_limit_m"] = args.max_error_m
            report["within_limit"] = (
                bool(validation) and max_error is not None and max_error <= args.max_error_m
            )
        confirmed = (
            args.confirm
            and bool(validation)
            and report.get("within_limit", True)
        )
        result = dict(values)
        result.update({
            "valid": confirmed,
            "H": matrix.tolist(),
            "validation_points": validation,
            "geometry_id": geometry_id,
            "validation_confirmed": confirmed,
        })
        if confirmed:
            try:
                candidate = HomographyConfig(
                    valid=True,
                    simulated=bool(values.get("simulated", False)),
                    schema=values.get("schema"),
                    H=matrix,
                    geometry_id=geometry_id,
                    image_size=tuple(values["image_size"]),
                    map_size=tuple(values["map_size"])
                    if values.get("map_size") is not None
                    else None,
                    origin=values.get("origin", "bottom_left"),
                    correspondences=tuple(correspondences),
                    validation_points=tuple(validation),
                    validation_confirmed=True,
                )
                HomographyCalibration.from_config(candidate)
                if intrinsic_config is not None:
                    CalibrationBundle.from_configs(
                        intrinsic_config,
                        candidate,
                        expected_image_size=tuple(values["image_size"]),
                    )
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"无法确认有效单应性：{error}；请先绑定内参或确保 image_size/geometry_id 完整"
                ) from error
        output = write_yaml_atomic(args.output, result)
        report_path = project_path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(f"H 已拟合；拟合内点 {len(inliers)}/{len(correspondences)}")
        if validation and mean_error is not None and max_error is not None:
            print(f"独立点平均误差 {mean_error:.4f} m，最大误差 {max_error:.4f} m")
        else:
            print("没有独立验证点；配置保持 valid: false。")
        if args.image:
            image = cv2.imread(str(project_path(args.image)), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"无法读取图片：{args.image}")
            expected_size = values.get("image_size")
            if expected_size and image.shape[1::-1] != tuple(expected_size):
                raise ValueError("检查图片尺寸与对应点 image_size 不匹配")
            inspect_homography(image, matrix)
        print(f"配置：{output}\n验证报告：{report_path}")
        return 0
    except (OSError, TypeError, ValueError, cv2.error) as error:
        print(f"单应性检查失败：{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
