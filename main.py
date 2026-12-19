"""MiniRadar 命令行主入口。"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Sequence

from camera import CameraError
from core.config import ConfigError, load_config_bundle
from core.pipeline import (
    MiniRadarPipeline,
    PipelineError,
    PipelineOptions,
)
from evaluation.recorder import json_safe


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "MiniRadar 固定相机视觉定位系统。默认配置使用确定性模拟输入；"
            "真实相机与实机精度仍需现场验证。"
        )
    )
    parser.add_argument("--config", default="config/system.yaml", help="主配置文件")
    parser.add_argument(
        "--source",
        choices=("synthetic", "video", "industrial", "mindvision", "webcam"),
        help="输入源；industrial 等价于 mindvision",
    )
    parser.add_argument("--video", help="--source video 时的视频路径")
    parser.add_argument("--serial", help="MindVision 相机序列号")
    parser.add_argument("--exposure-us", type=int, help="MindVision 曝光时间（μs）")
    parser.add_argument("--frames", type=int, help="最多处理帧数；0 表示按输入结束/退出")
    parser.add_argument(
        "--headless",
        action="store_true",
        default=None,
        help="不打开 GUI 窗口；未指定时沿用配置",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        default=None,
        help="写入轨迹/元数据/标注视频；未指定时沿用配置",
    )
    parser.add_argument(
        "--no-record",
        dest="record",
        action="store_false",
        help="本次运行不写输出文件",
    )
    parser.add_argument(
        "--realtime",
        action="store_true",
        default=None,
        help="模拟源按配置帧率节流",
    )
    parser.add_argument(
        "--no-realtime",
        dest="realtime",
        action="store_false",
        help="模拟源尽快运行，不按实时节流",
    )
    parser.add_argument(
        "--detector",
        choices=("auto", "synthetic", "real"),
        default="auto",
        help="检测器模式；auto 在 synthetic 输入时使用模拟检测器",
    )
    parser.add_argument("--device", default="auto", help="真实模型推理设备")
    parser.add_argument("--vehicle-model", help="覆盖车辆检测权重路径")
    parser.add_argument("--armor-model", help="覆盖装甲板检测权重路径")
    parser.add_argument("--intrinsics", help="覆盖相机内参配置路径")
    parser.add_argument("--homography", help="覆盖单应性配置路径")
    parser.add_argument(
        "--no-undistort",
        action="store_true",
        help="显式关闭去畸变（H 必须对应未矫正坐标系）",
    )
    parser.add_argument(
        "--synthetic-dropout-every",
        type=int,
        default=0,
        help="模拟检测器每 N 帧制造一次漏检，0 关闭",
    )
    parser.add_argument(
        "--synthetic-noise-px",
        type=float,
        default=0.0,
        help="模拟检测框像素抖动幅度",
    )
    parser.add_argument("--output-video", help="覆盖标注视频输出路径")
    parser.add_argument("--output-trajectory", help="覆盖轨迹 CSV/JSONL 输出路径")
    parser.add_argument("--output-metadata", help="覆盖运行元数据 JSON 输出路径")
    parser.add_argument(
        "--no-annotated-video",
        dest="save_annotated_video",
        action="store_false",
        default=None,
        help="记录时不写标注视频",
    )
    parser.add_argument("--queue-size", type=int, help="实时最新帧队列容量")
    parser.add_argument(
        "--no-relay",
        dest="use_latest_frame_relay",
        action="store_false",
        default=None,
        help="禁用实时最新帧后台取流（调试用）",
    )
    parser.add_argument(
        "--relay",
        dest="use_latest_frame_relay",
        action="store_true",
        help="强制启用实时最新帧后台取流",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        help="日志级别",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        bundle = load_config_bundle(args.config)
    except (ConfigError, OSError, ValueError) as error:
        print(f"配置加载失败：{error}", file=sys.stderr)
        return 2
    log_level = args.log_level or str(bundle.system.runtime.get("log_level", "INFO"))
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger = logging.getLogger("miniradar")
    options = PipelineOptions(
        source=args.source,
        headless=args.headless,
        record=args.record,
        max_frames=args.frames,
        realtime=args.realtime,
        video_path=args.video,
        serial=args.serial,
        exposure_us=args.exposure_us,
        detector_mode=args.detector,
        device=args.device,
        vehicle_model=args.vehicle_model,
        armor_model=args.armor_model,
        intrinsics_path=args.intrinsics,
        homography_path=args.homography,
        disable_undistort=args.no_undistort,
        output_video_path=args.output_video,
        output_trajectory_path=args.output_trajectory,
        output_metadata_path=args.output_metadata,
        save_annotated_video=args.save_annotated_video,
        synthetic_dropout_every=args.synthetic_dropout_every,
        synthetic_noise_px=args.synthetic_noise_px,
        queue_size=args.queue_size,
        use_latest_frame_relay=args.use_latest_frame_relay,
    )
    try:
        pipeline = MiniRadarPipeline.from_config(bundle, options)
        result = pipeline.run()
    except KeyboardInterrupt:
        logger.warning("收到 Ctrl+C，已停止并释放资源")
        return 130
    except (PipelineError, ConfigError, CameraError, ValueError, RuntimeError, OSError) as error:
        logger.error("MiniRadar 运行失败：%s", error)
        return 2
    summary = {
        "frames_processed": result.frames_processed,
        "target_rows": result.target_rows,
        "dropped_frames": result.dropped_frames,
        "elapsed_s": result.elapsed_s,
        "processing_fps": result.processing_fps,
        "capture_fps": result.capture_fps,
        "stage_mean_ms": result.stage_mean_ms,
        "simulated": result.simulated,
        "source_mode": result.source_mode,
        "geometry_id": result.geometry_id,
        "trajectory_path": result.trajectory_path,
        "metadata_path": result.metadata_path,
        "video_path": result.video_path,
        "metrics": result.metrics,
        "note": (
            "Simulated run; not a hardware/field accuracy result."
            if result.simulated
            else "Real-world accuracy requires on-site validation."
        ),
    }
    print(json.dumps(json_safe(summary), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
