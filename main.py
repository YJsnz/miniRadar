#!/usr/bin/env python3
"""MiniRadar 命令行入口（阶段 A：基础采集与确定性模拟链路）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import threading

from camera import (
    MindVisionCamera,
    SyntheticCamera,
    SyntheticVehicle,
)
from camera.base import Camera, CameraError
from core.config import (
    ApplicationConfig,
    ConfigError,
    PROJECT_ROOT,
    load_application_config,
    load_synthetic_config,
    resolve_path,
    validate_geometry_consistency,
)
from core.pipeline import FoundationPipeline, PipelineError
from core.runtime import (
    AsyncPipelineRunner,
    IndustrialRealtimeProcessor,
    SyntheticRealtimeProcessor,
    live_camera_source,
    synthetic_camera_source,
)
from visualization import DashboardRenderer, DashboardWindow


VERSION = "0.1.0"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "MiniRadar 固定相机视觉定位平台；synthetic/industrial 支持实时 GUI，"
            "--headless 运行确定性基础采集链路"
        )
    )
    parser.add_argument("--version", action="version", version=f"MiniRadar {VERSION}")
    parser.add_argument(
        "--config-dir",
        default="config",
        help="配置目录（相对项目根目录或绝对路径，默认 config）",
    )
    parser.add_argument(
        "--source",
        choices=("synthetic", "industrial", "video", "webcam"),
        help="覆盖 system.yaml 的输入源",
    )
    parser.add_argument("--headless", action="store_true", help="不打开 GUI 窗口")
    parser.add_argument(
        "--frames",
        type=int,
        help="处理帧数；synthetic 缺省 300，非模拟输入必须显式指定",
    )
    parser.add_argument("--fps", type=float, help="模拟源帧率覆盖值")
    parser.add_argument("--seed", type=int, help="模拟源确定性种子覆盖值")
    parser.add_argument(
        "--device",
        help="车辆推理设备覆盖：auto/cpu/cuda:0；缺省使用 detector.yaml",
    )
    parser.add_argument("--video", help="视频源文件路径")
    parser.add_argument("--no-record", action="store_true", help="不写入逐帧 JSONL")
    parser.add_argument(
        "--full-pipeline",
        action="store_true",
        help="headless synthetic 运行完整 检测→跟踪→定位→估计 链路并记录",
    )
    parser.add_argument(
        "--record-output",
        help="逐帧 JSONL 输出路径；显式提供时即使 system.record=false 也会记录",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="只输出确定性 JSON 运行摘要，便于脚本比较",
    )
    parser.add_argument("--verbose", action="store_true", help="逐帧输出到 stderr")
    return parser


def _build_input(
    args: argparse.Namespace,
    *,
    source: str,
    config_dir: Path,
    app: ApplicationConfig,
) -> tuple[Camera, str, str, bool, float, tuple[int, int] | None]:
    if source == "synthetic":
        synthetic = load_synthetic_config(
            config_dir / "synthetic.yaml", root=PROJECT_ROOT
        )
        if args.seed is not None and args.seed < 0:
            raise ValueError("--seed 必须是非负整数")
        fps = synthetic.camera.fps if args.fps is None else args.fps
        seed = synthetic.camera.seed if args.seed is None else args.seed
        vehicles = [
            SyntheticVehicle(
                ground_truth_id=item.ground_truth_id,
                robot_id=item.robot_id,
                start_xy_m=item.start_xy_m,
                velocity_mps=item.velocity_mps,
            )
            for item in synthetic.detection.targets
        ]
        camera = SyntheticCamera(
            width=synthetic.camera.width,
            height=synthetic.camera.height,
            fps=fps,
            seed=seed,
            vehicles=vehicles,
        )
        assert synthetic.intrinsics.geometry_id is not None
        return (
            camera,
            "synthetic",
            synthetic.intrinsics.geometry_id,
            True,
            fps,
            (synthetic.camera.width, synthetic.camera.height),
        )

    if source == "industrial":
        fps = app.camera.fps if args.fps is None else args.fps
        camera = MindVisionCamera(
            exposure_time_us=app.camera.exposure_us,
            device_serial=app.camera.serial,
            timeout_ms=app.camera.timeout_ms,
            analog_gain=app.camera.gain,
        )
        geometry_id = (
            app.intrinsics.geometry_id
            if app.intrinsics.valid and app.intrinsics.geometry_id is not None
            else "uncalibrated:industrial"
        )
        expected_size = (
            app.intrinsics.image_size if app.intrinsics.valid else None
        )
        return camera, "industrial", geometry_id, False, fps, expected_size

    if source == "video":
        video_path = args.video
        if video_path is None and app.camera.video is not None:
            video_path = str(app.camera.video)
        if not video_path:
            raise ConfigError("--source video 需要 --video 或 camera.yaml 的 video 路径")
        raise ConfigError(
            "camera/video.py 适配器尚未实现；当前基础阶段仅开放 synthetic "
            "与已有 MindVision 工业相机采集"
        )

    raise ConfigError(
        "camera/webcam.py 适配器尚未实现；当前基础阶段仅开放 synthetic "
        "与已有 MindVision 工业相机采集"
    )


def _record_path(
    args: argparse.Namespace,
    *,
    source: str,
    record_enabled: bool,
) -> Path | None:
    if args.no_record:
        return None
    if args.record_output is not None:
        return Path(args.record_output).expanduser().resolve()
    if not record_enabled:
        return None
    return PROJECT_ROOT / "data" / "results" / f"foundation_{source}_frames.jsonl"


def _run_dashboard(
    args: argparse.Namespace,
    *,
    config_dir: Path,
    app: ApplicationConfig,
    frames: int,
) -> int:
    source_name = args.source or app.system.source
    if source_name not in ("synthetic", "industrial"):
        raise ConfigError(
            "当前完整可视化演示仅支持 synthetic 与 industrial 输入"
        )
    if args.json:
        raise ValueError("--json 需要与 --headless 一起使用")
    record_path = None
    if not args.no_record:
        if args.record_output:
            record_path = Path(args.record_output).expanduser().resolve()
        elif app.system.record:
            record_path = (
                PROJECT_ROOT
                / "data"
                / "results"
                / f"trace_{source_name}.jsonl"
            )
    if source_name == "synthetic":
        processor = SyntheticRealtimeProcessor(
            config_dir=config_dir,
            record_path=record_path,
            fps=args.fps,
        )
        fps = float(processor.synthetic.camera.fps)
        source = synthetic_camera_source(
            processor.camera,
            max_frames=frames,
            fps=fps,
            realtime=True,
        )
        launch_text = f"synthetic {frames} 帧 @ {fps:.1f} FPS"
    else:
        processor = IndustrialRealtimeProcessor(
            config_dir=config_dir,
            record_path=record_path,
            device=args.device,
        )
        source = live_camera_source(
            processor.camera,
            max_frames=frames,
        )
        launch_text = (
            f"industrial 持续取流 @ {app.camera.fps:.1f} FPS"
            if frames == 0
            else f"industrial {frames} 帧"
        )
    runner = AsyncPipelineRunner(
        source,
        processor,
        queue_size=app.system.queue_size,
    )
    renderer = DashboardRenderer(app.map)
    window = DashboardWindow(
        runner.display_queue,
        renderer,
        stop_event=runner.stop_event,
    )
    print(
        f"启动 MiniRadar GUI：{launch_text}，"
        f"队列容量={app.system.queue_size}，Q/ESC 退出"
    )
    runner.start()
    try:
        return window.run()
    finally:
        runner.stop()
        runner.join(timeout=3.0)
        if record_path is not None:
            print(f"轨迹记录：{record_path}")


def _run_headless_full(
    args: argparse.Namespace,
    *,
    config_dir: Path,
    app: ApplicationConfig,
    frames: int,
) -> int:
    source_name = args.source or app.system.source
    if source_name != "synthetic":
        raise ConfigError("--full-pipeline 当前仅支持 synthetic 在线链路")
    record_path = None
    if not args.no_record:
        if args.record_output:
            record_path = Path(args.record_output).expanduser().resolve()
        elif app.system.record:
            record_path = PROJECT_ROOT / "data" / "results" / "trace_synthetic.jsonl"
    processor = SyntheticRealtimeProcessor(
        config_dir=config_dir,
        record_path=record_path,
        fps=args.fps,
    )
    fps = float(processor.synthetic.camera.fps)
    source = synthetic_camera_source(
        processor.camera,
        max_frames=frames,
        fps=fps,
        realtime=False,
    )
    stop_event = threading.Event()
    last_snapshot = None
    try:
        for captured in source(stop_event):
            last_snapshot = processor.process(captured)
    finally:
        processor.close()

    evaluation = None
    if record_path is not None:
        from evaluation import benchmark_records, load_recording_rows

        evaluation = benchmark_records(load_recording_rows(record_path))
    summary = {
        "schema": "miniradar.full_pipeline_summary.v1",
        "source": "synthetic",
        "full_pipeline": True,
        "frames": frames,
        "last_frame_id": last_snapshot.frame_id if last_snapshot else None,
        "targets": len(last_snapshot.targets) if last_snapshot else 0,
        "record": str(record_path) if record_path else None,
        "evaluation": evaluation["metrics"] if evaluation else None,
        "algorithm_stage": "full_synthetic_dashboard_pipeline",
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2))
    else:
        print(
            f"synthetic 完整链路完成：{frames} 帧；"
            f"目标 {summary['targets']}；记录={record_path or '关闭'}"
        )
        if evaluation:
            metrics = evaluation["metrics"]
            if metrics["absolute_position_metrics_available"]:
                print(
                    f"位置 RMSE/MAE/P95: {metrics['position_rmse_m']:.4f}/"
                    f"{metrics['position_mae_m']:.4f}/"
                    f"{metrics['position_p95_m']:.4f} m"
                )
            else:
                print("绝对定位误差不可用：缺少可信参考真值。")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config_dir = resolve_path(args.config_dir, PROJECT_ROOT)
        if not config_dir.is_dir():
            raise ConfigError(f"配置目录不存在：{config_dir}")
        app = load_application_config(
            config_dir,
            root=PROJECT_ROOT,
            validate_geometry=False,
        )
        source = args.source or app.system.source
        if source != "synthetic":
            raw_homography_mode = (
                app.homography.H is not None
                and not app.intrinsics.valid
                and str(app.homography.geometry_id or "").startswith("raw:")
            )
            if not raw_homography_mode:
                validate_geometry_consistency(app.intrinsics, app.homography)
        headless = args.headless or app.system.headless

        frames = args.frames
        if frames is None:
            frames = 300 if source == "synthetic" else 0
        if frames < 0 or (
            frames == 0
            and (headless or source != "industrial")
        ):
            raise ValueError("当前输入模式要求 --frames 大于 0")
        if not headless:
            return _run_dashboard(
                args,
                config_dir=config_dir,
                app=app,
                frames=frames,
            )
        if args.full_pipeline:
            return _run_headless_full(
                args,
                config_dir=config_dir,
                app=app,
                frames=frames,
            )

        camera, source_id, geometry_id, deterministic, fps, expected_size = (
            _build_input(
                args,
                source=source,
                config_dir=config_dir,
                app=app,
            )
        )
        if (
            isinstance(fps, bool)
            or not isinstance(fps, (int, float))
            or fps <= 0
        ):
            raise ValueError("--fps 必须是大于 0 的有限数值")

        pipeline = FoundationPipeline(
            source_id=source_id,
            geometry_id=geometry_id,
            simulated_input=deterministic,
            expected_image_size=expected_size,
        )
        output_path = _record_path(
            args,
            source=source_id,
            record_enabled=app.system.record,
        )
        on_frame = None
        if args.verbose:
            def on_frame(record) -> None:
                print(
                    f"frame={record.frame_id:06d} "
                    f"t={record.timestamp_s:.6f}s "
                    f"size={record.image_size[0]}x{record.image_size[1]} "
                    f"sha256={record.image_sha256[:12]}",
                    file=sys.stderr,
                )

        summary = pipeline.run(
            camera,
            frame_count=frames,
            fps=fps,
            deterministic_timestamps=deterministic,
            record_path=output_path,
            on_frame=on_frame,
        )
        if args.json:
            print(
                json.dumps(
                    summary.to_dict(),
                    ensure_ascii=False,
                    sort_keys=True,
                    indent=2,
                    allow_nan=False,
                )
            )
        else:
            mode = "确定性模拟" if summary.simulated_input else "实时单调时钟"
            print("MiniRadar 基础流水线完成")
            print(
                f"source={summary.source_id} mode={mode} "
                f"frames={summary.frame_count} "
                f"frame_id={summary.first_frame_id}..{summary.last_frame_id} "
                f"timestamp={summary.first_timestamp_s:.6f}.."
                f"{summary.last_timestamp_s:.6f}s"
            )
            print(
                f"image_size={summary.image_size[0]}x{summary.image_size[1]} "
                f"geometry_id={summary.geometry_id}"
            )
            print("algorithm_stage=foundation_only（尚未生成检测/跟踪/定位结果）")
            if output_path is not None:
                print(f"逐帧记录：{output_path}")
        return 0
    except KeyboardInterrupt:
        print("已中断。", file=sys.stderr)
        return 130
    except (
        ConfigError,
        ValueError,
        CameraError,
        PipelineError,
        RuntimeError,
        OSError,
    ) as error:
        print(f"MiniRadar 启动失败：{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
