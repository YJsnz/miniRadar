"""单应性矩阵拟合、独立点误差计算与交互投影检查。"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import sys

import cv2
import numpy as np

from tool.common.paths import load_yaml, project_path, write_yaml_atomic
from tool.homography_test.gui import inspect_homography


def fit_matrix(correspondences: list[dict], ransac_threshold_m: float) -> tuple[np.ndarray, list[int]]:
    if len(correspondences) < 4:
        raise ValueError("拟合单应矩阵至少需要 4 组对应点")
    image_points = np.asarray([item["image_px"] for item in correspondences], dtype=np.float64)
    world_points = np.asarray([item["world_xy_m"] for item in correspondences], dtype=np.float64)
    if image_points.shape != world_points.shape or image_points.shape[1] != 2:
        raise ValueError("对应点须使用 [u,v] 像素和 [X,Y] 米两列坐标")
    if not np.isfinite(image_points).all() or not np.isfinite(world_points).all():
        raise ValueError("对应点不能包含非有限坐标")
    method = 0 if len(correspondences) == 4 else cv2.RANSAC
    matrix, mask = cv2.findHomography(image_points, world_points, method, ransac_threshold_m)
    if matrix is None or matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("对应点退化，无法求出有限的 3×3 单应矩阵")
    if np.linalg.matrix_rank(matrix) < 3:
        raise ValueError("拟合得到的单应矩阵不可逆")
    inliers = np.flatnonzero(mask.reshape(-1)).tolist() if mask is not None else list(range(len(correspondences)))
    if len(inliers) < 4:
        raise ValueError("RANSAC 内点少于 4 组，拟合结果无效")
    return matrix, inliers


def project(matrix: np.ndarray, image_points: list[list[float]]) -> np.ndarray:
    points = np.asarray(image_points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, matrix).reshape(-1, 2)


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
        if args.intrinsics:
            intrinsics = load_yaml(args.intrinsics)
            if not isinstance(intrinsics, dict) or intrinsics.get("valid") is not True:
                raise ValueError("指定的内参 YAML 无效或尚未标定")
            intrinsics_id = intrinsics.get("geometry_id")
            if geometry_id and geometry_id != intrinsics_id:
                raise ValueError("单应性对应点与相机内参 geometry_id 不一致")
            geometry_id = intrinsics_id
        correspondences = values.get("correspondences", [])
        matrix, inliers = fit_matrix(correspondences, args.ransac_threshold_m)
        validation = []
        independent_points = list(values.get("validation_points", []))
        independent_points.extend({"image_px": [row[0], row[1]], "world_xy_m": [row[2], row[3]]}
                                  for row in args.point or [])
        if independent_points:
            pixel_points = [[float(v) for v in item["image_px"]] for item in independent_points]
            world_points = [[float(v) for v in item["world_xy_m"]] for item in independent_points]
            if not np.isfinite(pixel_points).all() or not np.isfinite(world_points).all():
                raise ValueError("验证点不能包含非有限坐标")
            predicted = project(matrix, pixel_points)
            map_size = values.get("map_size")
            for pixel, reference, estimate in zip(pixel_points, world_points, predicted):
                error = float(np.linalg.norm(estimate - np.asarray(reference)))
                in_bounds = (
                    isinstance(map_size, list) and len(map_size) == 2
                    and 0 <= estimate[0] <= float(map_size[0])
                    and 0 <= estimate[1] <= float(map_size[1])
                )
                validation.append({
                    "image_px": pixel,
                    "reference_xy_m": reference,
                    "predicted_xy_m": estimate.tolist(),
                    "error_m": error,
                    "inside_map": bool(in_bounds) if map_size is not None else None,
                })
        errors = [point["error_m"] for point in validation]
        report = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "fit_point_count": len(correspondences),
            "inlier_indices": inliers,
            "H_image_px_to_world_m": matrix.tolist(),
            "independent_validation_points": validation,
            "validation_mean_error_m": float(np.mean(errors)) if errors else None,
            "validation_max_error_m": max(errors) if errors else None,
            "geometry_id": geometry_id,
        }
        if args.max_error_m is not None:
            if args.max_error_m <= 0:
                raise ValueError("--max-error-m 必须大于 0")
            report["max_error_limit_m"] = args.max_error_m
            report["within_limit"] = bool(errors) and max(errors) <= args.max_error_m
        confirmed = args.confirm and bool(errors)
        result = dict(values)
        result.update({
            "valid": confirmed,
            "H": matrix.tolist(),
            "validation_points": validation,
            "geometry_id": geometry_id,
            "validation_confirmed": confirmed,
        })
        if args.max_error_m is not None and report.get("within_limit") is False:
            result["valid"] = False
        output = write_yaml_atomic(args.output, result)
        report_path = project_path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(f"H 已拟合；拟合内点 {len(inliers)}/{len(correspondences)}")
        if validation:
            print(f"独立点平均误差 {report['validation_mean_error_m']:.4f} m，最大误差 {max(errors):.4f} m")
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
