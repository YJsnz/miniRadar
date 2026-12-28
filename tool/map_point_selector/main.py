"""实际相机帧与地图成对选点，实时计算 H 并可选独立验证确认。"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import sys
import time

import cv2

from camera import MindVisionCamera, MindVisionCameraError
from core.config import (
    PROJECT_ROOT,
    load_application_config,
    load_camera_config,
    load_intrinsics_config,
)
from localization.calibration import IntrinsicsCalibration
from localization.undistort import Undistorter
from tool.map_generator.main import generate_map
from tool.map_point_selector.gui import PointSelector
from tool.common.paths import project_path, write_yaml_atomic


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="从实际相机帧与地图依次选对应点，计算图像→世界单应矩阵 H"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="相机原始图片")
    source.add_argument(
        "--camera",
        action="store_true",
        help="打开真实 MindVision 相机并持续实时显示，用于交互选点",
    )
    parser.add_argument("--serial", help="MindVision 序列号")
    parser.add_argument(
        "--exposure-us",
        type=int,
        default=30000,
        help="真实相机曝光时间；当前室内建议 30000 μs",
    )
    parser.add_argument(
        "--gain",
        type=int,
        help="SDK 模拟增益 64～256；缺省使用 camera.yaml 的 gain",
    )
    parser.add_argument("--warmup-frames", type=int, default=5)
    parser.add_argument(
        "--no-detection",
        action="store_true",
        help="仅显示实时相机，不加载车辆检测模型",
    )
    parser.add_argument(
        "--device",
        help="车辆检测设备覆盖：auto/cpu/cuda:0",
    )
    parser.add_argument(
        "--intrinsics",
        help="可选有效内参 YAML；提供后先执行与运行一致的全图去畸变并绑定 geometry_id",
    )
    parser.add_argument("--map", help="俯视地图 PNG；缺省时根据场地尺寸生成网格")
    parser.add_argument("--width-m", type=float, default=8.0)
    parser.add_argument("--height-m", type=float, default=8.0)
    parser.add_argument("--pixels-per-meter", type=int, default=100)
    parser.add_argument("--geometry-id", default="", help="无内参 YAML 时手工绑定几何 ID")
    parser.add_argument(
        "--snapshot",
        help="保存当前实时相机帧作为复现快照；默认 data/calibration/map_selector_source.png",
    )
    parser.add_argument(
        "--ransac-threshold-m",
        type=float,
        default=0.05,
        help="超过 4 点时的 RANSAC 阈值，单位米",
    )
    parser.add_argument(
        "--max-error-m",
        type=float,
        help="确认独立验证点时的最大允许误差；省略时由用户点击确认按钮",
    )
    parser.add_argument("--output", default="config/homography.yaml")
    return parser


def _capture_camera_frame(
    *,
    serial: str | None,
    exposure_us: int,
    warmup_frames: int,
    analog_gain: int | float | None = None,
) -> tuple[cv2.Mat, dict]:
    if warmup_frames < 0:
        raise ValueError("--warmup-frames 不能小于 0")
    with MindVisionCamera(
        exposure_time_us=exposure_us,
        device_serial=serial,
        timeout_ms=1000,
        analog_gain=analog_gain,
    ) as camera:
        metadata = camera.get_metadata()
        for _ in range(warmup_frames):
            camera.read()
        return camera.read(), metadata


def _relative_or_absolute(path) -> str:
    root = project_path(".")
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(root))
    except ValueError:
        return str(resolved)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.width_m <= 0 or args.height_m <= 0 or args.pixels_per_meter <= 0:
            raise ValueError("场地尺寸和比例尺必须大于 0")
        if args.ransac_threshold_m <= 0:
            raise ValueError("--ransac-threshold-m 必须大于 0")
        if args.max_error_m is not None and args.max_error_m <= 0:
            raise ValueError("--max-error-m 必须大于 0")

        if args.warmup_frames < 0:
            raise ValueError("--warmup-frames 不能小于 0")
        geometry_id = args.geometry_id or None
        undistorter: Undistorter | None = None
        if args.intrinsics:
            intrinsics_config = load_intrinsics_config(
                project_path(args.intrinsics)
            )
            intrinsics = IntrinsicsCalibration.from_config(intrinsics_config)
            if (
                geometry_id is not None
                and geometry_id != intrinsics.geometry_id
            ):
                raise ValueError(
                    "--geometry-id 与 --intrinsics 的 geometry_id 不一致"
                )
            undistorter = Undistorter(intrinsics)
            geometry_id = intrinsics.geometry_id

        if args.map:
            map_image = cv2.imread(str(project_path(args.map)), cv2.IMREAD_COLOR)
            if map_image is None:
                raise ValueError(f"无法读取地图图片：{args.map}")
        else:
            map_image = generate_map(
                args.width_m,
                args.height_m,
                args.pixels_per_meter,
                1.0,
            )

        camera_metadata = None
        snapshot_target = project_path(
            args.snapshot or "data/calibration/map_selector_source.png"
        )
        print("操作：左侧为地图，右侧为实际相机画面。")
        print("先在右侧相机画面点落地点，再在左侧地图点对应位置；至少 4 对后实时计算 H。")
        print("请使用左侧地图下方的可点击按钮执行拟合、独立验证、撤销、重置和保存。")
        if args.camera:
            camera_config = load_camera_config(
                PROJECT_ROOT / "config/camera.yaml",
                root=PROJECT_ROOT,
            )
            camera_serial = args.serial or camera_config.serial
            camera_gain = (
                args.gain if args.gain is not None else camera_config.gain
            )
            detection_worker = None
            if not args.no_detection:
                from detector import Detector
                from tool.map_point_selector.detection import LiveDetectionWorker
                from tracking import MultiObjectTracker

                app_config = load_application_config(
                    PROJECT_ROOT / "config",
                    root=PROJECT_ROOT,
                    validate_geometry=False,
                )
                detector = Detector.from_files(
                    None,
                    None,
                    app_config.detector,
                    args.device or app_config.detector.device,
                )
                print(f"车辆检测设备：{detector.device}")
                tracker = MultiObjectTracker(
                    app_config.tracker,
                    box_config=app_config.kalman.box,
                )
                detection_worker = LiveDetectionWorker(
                    detector=detector,
                    tracker=tracker,
                    queue_size=app_config.system.queue_size,
                )
            camera = MindVisionCamera(
                exposure_time_us=args.exposure_us,
                device_serial=camera_serial,
                timeout_ms=1000,
                analog_gain=camera_gain,
            )
            camera.open()
            try:
                camera_metadata = camera.get_metadata()
                for _ in range(args.warmup_frames):
                    camera.read()
                initial_frame = camera.read()
                if undistorter is not None:
                    initial_frame = undistorter.apply(initial_frame)
                if geometry_id is None and undistorter is None:
                    geometry_id = (
                        f"raw:{initial_frame.shape[1]}x{initial_frame.shape[0]}"
                    )
                selector = PointSelector(
                    initial_frame,
                    map_image,
                    args.width_m,
                    args.height_m,
                    ransac_threshold_m=args.ransac_threshold_m,
                    max_error_m=args.max_error_m,
                    world_config=(
                        app_config.kalman.world
                        if detection_worker is not None
                        else None
                    ),
                )
                if detection_worker is not None:
                    selector._log(f"车辆检测设备：{detector.device}")
                captured_started = time.monotonic()
                live_index = 0
                if detection_worker is not None:
                    detection_worker.start()

                def live_frame_provider():
                    nonlocal live_index
                    live = camera.read()
                    processed = (
                        undistorter.apply(live)
                        if undistorter is not None
                        else live
                    )
                    if detection_worker is not None:
                        detection_worker.submit(
                            frame_id=live_index,
                            timestamp_s=time.monotonic() - captured_started,
                            image_bgr=processed,
                        )
                    live_index += 1
                    return processed

                print("相机已打开，右侧实际相机画面正在实时刷新。")
                if detection_worker is not None:
                    print("后台真实 YOLOv5 检测与跟踪已启动；计算 H 后车辆将显示在地图上。")
                result = selector.run(
                    frame_provider=live_frame_provider,
                    detection_provider=(
                        detection_worker.latest
                        if detection_worker is not None
                        else None
                    ),
                )
                source_image = snapshot_target
            finally:
                if detection_worker is not None:
                    detection_worker.close()
                camera.close()
        else:
            source_image = project_path(args.image)
            frame = cv2.imread(str(source_image), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"无法读取图片：{args.image}")
            if undistorter is not None:
                frame = undistorter.apply(frame)
                source_image = snapshot_target
            elif geometry_id is None:
                geometry_id = f"raw:{frame.shape[1]}x{frame.shape[0]}"
            selector = PointSelector(
                frame,
                map_image,
                args.width_m,
                args.height_m,
                ransac_threshold_m=args.ransac_threshold_m,
                max_error_m=args.max_error_m,
            )
            result = selector.run()

        if not selector.accepted or result["H"] is None or result["n_fit_points"] < 4:
            print("未获得有效 H，本次不写入配置。", file=sys.stderr)
            return 1
        if args.camera or undistorter is not None:
            frame = selector.image
            source_image.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(source_image), frame):
                raise OSError(f"无法保存当前相机/矫正帧：{source_image}")

        validation_confirmed = bool(result["confirmed"])
        valid = bool(
            validation_confirmed
            and geometry_id
            and result["n_validation_points"] > 0
        )
        if not validation_confirmed:
            note = "H 已由选择点拟合；尚未完成独立验证确认，valid 保持 false。"
        elif undistorter is None:
            note = (
                "H 已在原始相机像素坐标系经独立验证确认；"
                "该模式未矫正镜头畸变，可用于实机临时地图定位。"
            )
        else:
            note = "H 已在实际去畸变相机坐标系经独立验证确认。"

        fit_statistics = {
            "fit_point_count": result["n_fit_points"],
            "inlier_indices": result["inliers"],
            "fit_residual_mean_m": result["fit_mean_error_m"],
            "fit_residual_max_m": result["fit_max_error_m"],
            "validation_point_count": result["n_validation_points"],
            "validation_mean_error_m": result["validation_mean_error_m"],
            "validation_max_error_m": result["validation_max_error_m"],
            "max_error_m": args.max_error_m,
        }
        payload = {
            "schema": "miniradar.homography.v1",
            "valid": valid,
            "simulated": False,
            "H": result["H"].tolist(),
            "geometry_id": geometry_id,
            "image_size": [frame.shape[1], frame.shape[0]],
            "map_size": [args.width_m, args.height_m],
            "origin": "bottom_left",
            "correspondences": result["correspondences"],
            "validation_points": (
                result["validation_points"]
                if result["validation_points"]
                else selector.points.validation_pairs
            ),
            "validation_confirmed": validation_confirmed,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_image": _relative_or_absolute(source_image),
            "camera_source": "mindvision" if args.camera else "image",
            "camera_metadata": camera_metadata,
            "fit_statistics": fit_statistics,
            "note": note,
        }
        output = write_yaml_atomic(args.output, payload)
        print(
            f"H 已计算：{output}\n"
            f"拟合点={result['n_fit_points']}，内点={len(result['inliers'])}，"
            f"fit 残差 mean/max={result['fit_mean_error_m']:.4f}/"
            f"{result['fit_max_error_m']:.4f} m"
        )
        if result["n_validation_points"]:
            print(
                f"独立验证点={result['n_validation_points']}，"
                f"mean/max={result['validation_mean_error_m']:.4f}/"
                f"{result['validation_max_error_m']:.4f} m，"
                f"confirmed={validation_confirmed}"
            )
        if not valid:
            print(f"提示：{note}")
        return 0
    except (
        OSError,
        ValueError,
        RuntimeError,
        MindVisionCameraError,
        cv2.error,
    ) as error:
        print(f"相机-地图选点失败：{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
