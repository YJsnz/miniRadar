"""MiniRadar 端到端处理流水线。

该模块只负责把相机输入、畸变矫正、双层检测、跟踪、落地点映射、世界坐标
卡尔曼滤波、记录和可选界面显示按规范顺序串联起来；具体算法在各自模块中。
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from pathlib import Path
import queue
import threading
import time
from typing import Any, Mapping, Sequence

import numpy as np

from camera import (
    Camera,
    CameraError,
    MindVisionCamera,
    SyntheticCamera,
    VideoCamera,
    WebcamCamera,
)
from core.config import ConfigBundle, config_summary, project_path
from core.types import (
    ArmorDetection,
    FramePacket,
    TargetState,
    TrackState,
    VehicleDetection,
    WorldMeasurement,
)
from evaluation.benchmark import evaluate_trajectory_file
from evaluation.recorder import (
    AnnotatedVideoWriter,
    TrajectoryRecorder,
    build_trajectory_row,
    write_metadata,
)
from localization.calibration import CameraIntrinsics, load_intrinsics
from localization.ground_point import GroundPointError, extract_ground_point
from localization.perspective import Homography, HomographyError, load_homography
from localization.undistort import Undistorter, UndistortError
from management.target import TargetManager
from tracking.tracker import Tracker, TrackerConfig, TrackerError
from visualization.camera_view import CameraViewRenderer
from visualization.dashboard import (
    DashboardStats,
    MiniRadarWindow,
    compose_dashboard,
)
from visualization.map_view import MapViewRenderer


class PipelineError(RuntimeError):
    """端到端流水线配置、输入或运行失败。"""


@dataclass
class PipelineOptions:
    """命令行或测试可覆盖的运行选项。"""

    source: str | None = None
    headless: bool | None = None
    record: bool | None = None
    max_frames: int | None = None
    realtime: bool | None = None
    video_path: str | Path | None = None
    serial: str | None = None
    exposure_us: int | None = None
    detector_mode: str = "auto"
    device: str = "auto"
    vehicle_model: str | Path | None = None
    armor_model: str | Path | None = None
    intrinsics_path: str | Path | None = None
    homography_path: str | Path | None = None
    disable_undistort: bool = False
    output_video_path: str | Path | None = None
    output_trajectory_path: str | Path | None = None
    output_metadata_path: str | Path | None = None
    save_annotated_video: bool | None = None
    ground_point_offset_px: tuple[float, float] | None = None
    synthetic_dropout_every: int = 0
    synthetic_noise_px: float = 0.0
    queue_size: int | None = None
    use_latest_frame_relay: bool | None = None


@dataclass(frozen=True)
class CapturedFrame:
    packet: FramePacket
    capture_monotonic_s: float | None = None


@dataclass
class PipelineResult:
    frames_processed: int
    target_rows: int
    dropped_frames: int
    elapsed_s: float
    processing_fps: float
    capture_fps: float
    stage_mean_ms: dict[str, float]
    trajectory_path: str | None
    metadata_path: str | None
    video_path: str | None
    metrics: dict[str, Any] | None
    simulated: bool
    source_mode: str
    geometry_id: str | None


def _normalize_source(source: str) -> str:
    normalized = str(source).strip().lower()
    if normalized == "industrial":
        return "mindvision"
    if normalized not in {"synthetic", "video", "webcam", "mindvision"}:
        raise PipelineError(f"不支持的输入源：{source}")
    return normalized


def _is_end_of_stream(exc: Exception, camera: Any) -> bool:
    if bool(getattr(camera, "loop", False)):
        return False
    message = str(exc).lower()
    return any(
        token in message
        for token in ("已结束", "end of stream", "video has ended", "stream ended")
    )


def create_camera(
    bundle: ConfigBundle,
    options: PipelineOptions,
    source_mode: str,
    *,
    realtime_override: bool | None = None,
) -> Camera:
    """根据配置与覆盖选项构造相机；失败时直接报错，不静默切换模拟源。"""
    camera_cfg = bundle.camera
    if source_mode == "synthetic":
        synthetic = camera_cfg.synthetic
        realtime = (
            bool(realtime_override)
            if realtime_override is not None
            else bool(synthetic.get("realtime", False) or bundle.system.realtime)
        )
        return SyntheticCamera(
            width=int(synthetic["width"]),
            height=int(synthetic["height"]),
            fps=float(synthetic["fps"]),
            start_frame=int(synthetic["start_frame"]),
            realtime=realtime,
            max_frames=synthetic["max_frames"],
            loop=bool(synthetic["loop"]),
        )
    if source_mode == "video":
        raw_path = options.video_path
        if raw_path is None:
            raw_path = bundle.system.video.get("path") or camera_cfg.video.get("path")
        if not raw_path:
            raise PipelineError("--source video 需要通过 --video 或配置提供视频路径")
        video_path = project_path(raw_path, bundle.root)
        if not video_path.is_file():
            raise PipelineError(f"视频文件不存在：{video_path}")
        loop = bool(bundle.system.video.get("loop", False) or camera_cfg.video.get("loop", False))
        start_frame = int(
            bundle.system.video.get("start_frame", 0)
            or camera_cfg.video.get("start_frame", 0)
        )
        return VideoCamera(
            video_path,
            loop=loop,
            start_frame=start_frame,
            backend=camera_cfg.video.get("backend"),
        )
    if source_mode == "webcam":
        webcam = camera_cfg.webcam
        return WebcamCamera(
            device_index=int(webcam["device_index"]),
            width=int(webcam["width"]),
            height=int(webcam["height"]),
            fps=float(webcam["fps"]),
            fourcc=webcam.get("fourcc"),
            backend=webcam.get("backend"),
            buffer_size=int(webcam["buffer_size"]),
            warmup_frames=int(webcam["warmup_frames"]),
        )

    # MindVision / industrial
    mindvision = camera_cfg.mindvision
    exposure = (
        int(options.exposure_us)
        if options.exposure_us is not None
        else int(mindvision["exposure_us"])
    )
    serial = options.serial or camera_cfg.serial or mindvision.get("device_serial")
    return MindVisionCamera(
        exposure_time_us=exposure,
        device_serial=serial,
        timeout_ms=int(mindvision["timeout_ms"]),
        require_single=bool(mindvision["require_single"]),
    )


def create_detector(
    bundle: ConfigBundle,
    options: PipelineOptions,
    source_mode: str,
    *,
    synthetic_start_frame: int = 0,
) -> Any:
    from detector import Detector, SyntheticDetector

    mode = str(options.detector_mode or "auto").lower()
    if mode not in {"auto", "synthetic", "real"}:
        raise PipelineError("--detector 必须是 auto、synthetic 或 real")
    use_synthetic = mode == "synthetic" or (mode == "auto" and source_mode == "synthetic")
    if use_synthetic:
        return SyntheticDetector(
            start_frame=int(synthetic_start_frame),
            dropout_every=int(options.synthetic_dropout_every),
            noise_px=float(options.synthetic_noise_px),
            max_vehicles=2,
        )

    detector_cfg = bundle.detector

    def _model_override(value: str | Path | None, section_name: str) -> Path:
        if value is not None:
            return project_path(value, bundle.root)
        raw = str(detector_cfg[section_name]["weights"])
        return project_path(raw, bundle.root)

    vehicle_weights = _model_override(options.vehicle_model, "vehicle")
    armor_weights = _model_override(options.armor_model, "armor")
    if not vehicle_weights.is_file():
        raise PipelineError(f"车辆模型文件不存在：{vehicle_weights}")
    if not armor_weights.is_file():
        raise PipelineError(f"装甲板模型文件不存在：{armor_weights}")
    try:
        return Detector.from_config(
            detector_cfg,
            device=options.device,
            vehicle_model=vehicle_weights,
            armor_model=armor_weights,
        )
    except Exception as error:
        raise PipelineError(f"初始化检测器失败：{error}") from error


def load_pipeline_geometry(
    bundle: ConfigBundle,
    options: PipelineOptions,
    source_mode: str,
) -> tuple[CameraIntrinsics, Homography, Undistorter | None, bool]:
    if source_mode == "synthetic":
        intrinsics_path = (
            project_path(options.intrinsics_path, bundle.root)
            if options.intrinsics_path is not None
            else bundle.simulation_camera_intrinsics_path
        )
        homography_path = (
            project_path(options.homography_path, bundle.root)
            if options.homography_path is not None
            else bundle.simulation_homography_path
        )
        if intrinsics_path is None or homography_path is None:
            raise PipelineError(
                "模拟输入需要 system.simulation 中配置独立的模拟内参与单应性文件"
            )
    else:
        intrinsics_path = (
            project_path(options.intrinsics_path, bundle.root)
            if options.intrinsics_path is not None
            else bundle.camera_intrinsics_path
        )
        homography_path = (
            project_path(options.homography_path, bundle.root)
            if options.homography_path is not None
            else bundle.homography_path
        )
    try:
        intrinsics = load_intrinsics(intrinsics_path, require_valid=True)
        homography = load_homography(homography_path, require_valid=True)
        homography.check_intrinsics(intrinsics)
    except (ValueError, HomographyError) as error:
        raise PipelineError(f"几何标定配置无效：{error}") from error
    undistorter = None
    if not options.disable_undistort:
        try:
            undistorter = Undistorter.from_intrinsics(intrinsics)
        except UndistortError as error:
            raise PipelineError(f"初始化去畸变器失败：{error}") from error
    return intrinsics, homography, undistorter, bool(
        intrinsics.simulated or homography.simulated
    )


def _convert_detection(item: Any) -> VehicleDetection:
    if isinstance(item, VehicleDetection):
        return item
    bbox = tuple(float(value) for value in getattr(item, "bbox_xyxy"))
    confidence = float(getattr(item, "confidence"))
    armors: list[ArmorDetection] = []
    for armor in getattr(item, "armor_candidates", []) or []:
        armors.append(
            ArmorDetection(
                bbox_xyxy=tuple(float(value) for value in armor.bbox_xyxy),
                confidence=float(armor.confidence),
                robot_id=getattr(armor, "robot_id", None),
                class_id=getattr(armor, "class_id", None),
                class_name=getattr(armor, "class_name", None),
                simulated=bool(getattr(armor, "simulated", False)),
            )
        )
    return VehicleDetection(
        bbox_xyxy=bbox,
        confidence=confidence,
        armor_candidates=armors,
        class_id=getattr(item, "class_id", None),
        class_name=getattr(item, "class_name", None),
        simulated=bool(getattr(item, "simulated", False)),
    )


class LatestFrameRelay:
    """实时相机后台取流 + 有界最新帧队列，避免处理慢时延迟累积。"""

    def __init__(
        self,
        camera: Camera,
        geometry_id: str | None,
        source_id: str,
        *,
        queue_size: int = 2,
        timeout_s: float = 1.0,
    ) -> None:
        self.camera = camera
        self.geometry_id = geometry_id
        self.source_id = source_id
        self.timeout_s = float(timeout_s)
        self._queue: queue.Queue[CapturedFrame] = queue.Queue(
            maxsize=max(1, int(queue_size))
        )
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="MiniRadarCapture",
            daemon=True,
        )
        self._lock = threading.Lock()
        self._captured = 0
        self._dropped = 0
        self._first_capture: float | None = None
        self._last_capture: float | None = None
        self._error: Exception | None = None

    @property
    def dropped(self) -> int:
        with self._lock:
            return self._dropped

    @property
    def error(self) -> Exception | None:
        with self._lock:
            return self._error

    @property
    def capture_fps(self) -> float:
        with self._lock:
            if (
                self._captured < 2
                or self._first_capture is None
                or self._last_capture is None
            ):
                return 0.0
            span = self._last_capture - self._first_capture
            return (self._captured - 1) / span if span > 0 else 0.0

    def start(self) -> None:
        self._thread.start()

    def get(self, timeout: float = 0.2) -> CapturedFrame:
        return self._queue.get(timeout=timeout)

    def empty(self) -> bool:
        return self._queue.empty()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=max(1.0, self.timeout_s + 1.0))

    def _run(self) -> None:
        fallback_frame_id = 0
        while not self._stop_event.is_set():
            try:
                image = self.camera.read(self.timeout_s)
            except CameraError as error:
                if self._stop_event.is_set():
                    break
                with self._lock:
                    self._error = error
                break
            except Exception as error:  # pragma: no cover - 防御性兜底
                if self._stop_event.is_set():
                    break
                with self._lock:
                    self._error = error
                break

            now = time.monotonic()
            frame_id = getattr(self.camera, "last_frame_id", None)
            if frame_id is None:
                frame_id = fallback_frame_id
                fallback_frame_id += 1
            timestamp = getattr(self.camera, "last_timestamp_s", None)
            if timestamp is None:
                timestamp = now
            try:
                packet = FramePacket(
                    frame_id=int(frame_id),
                    timestamp_s=float(timestamp),
                    image=image,
                    source_id=self.source_id,
                    geometry_id=self.geometry_id,
                )
            except Exception as error:
                with self._lock:
                    self._error = error
                break
            item = CapturedFrame(packet=packet, capture_monotonic_s=now)
            with self._lock:
                self._captured += 1
                if self._first_capture is None:
                    self._first_capture = now
                self._last_capture = now
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    with self._lock:
                        self._dropped += 1
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(item)
                except queue.Full:
                    with self._lock:
                        self._dropped += 1


class MiniRadarPipeline:
    """已装配完成的 MiniRadar 端到端流水线。"""

    def __init__(
        self,
        bundle: ConfigBundle,
        options: PipelineOptions,
        *,
        source_mode: str,
        camera: Camera,
        detector: Any,
        tracker: Tracker,
        intrinsics: CameraIntrinsics,
        homography: Homography,
        undistorter: Undistorter | None,
        target_manager: TargetManager,
        simulated: bool,
        simulated_detector: bool,
        max_frames: int,
        headless: bool,
        record: bool,
        save_annotated_video: bool,
        wait_timeout_s: float,
        ground_point_offset_px: tuple[float, float],
        trajectory_path: Path,
        video_path: Path,
        metadata_path: Path,
        queue_size: int,
        use_latest_frame_relay: bool,
    ) -> None:
        self.bundle = bundle
        self.options = options
        self.source_mode = source_mode
        self.camera = camera
        self.detector = detector
        self.tracker = tracker
        self.intrinsics = intrinsics
        self.homography = homography
        self.undistorter = undistorter
        self.target_manager = target_manager
        self.simulated = bool(simulated)
        self.simulated_detector = bool(simulated_detector)
        self.max_frames = int(max_frames)
        self.headless = bool(headless)
        self.record = bool(record)
        self.save_annotated_video = bool(save_annotated_video)
        self.wait_timeout_s = float(wait_timeout_s)
        self.ground_point_offset_px = tuple(ground_point_offset_px)
        self.trajectory_path = trajectory_path
        self.video_path = video_path
        self.metadata_path = metadata_path
        self.queue_size = int(queue_size)
        self.use_latest_frame_relay = bool(use_latest_frame_relay)
        self.geometry_id = intrinsics.geometry_id
        self._source_id = source_mode
        self._camera_metadata: dict[str, Any] = {}

    @classmethod
    def from_config(
        cls,
        bundle: ConfigBundle,
        options: PipelineOptions | None = None,
    ) -> "MiniRadarPipeline":
        options = options or PipelineOptions()
        source_mode = _normalize_source(options.source or bundle.system.source)
        if source_mode not in {"synthetic", "video", "webcam", "mindvision"}:
            raise PipelineError(f"不支持的输入源：{source_mode}")
        max_frames = (
            int(options.max_frames)
            if options.max_frames is not None
            else int(bundle.system.max_frames)
        )
        if max_frames < 0:
            raise PipelineError("max_frames 不能小于 0")
        headless = (
            bool(options.headless)
            if options.headless is not None
            else bool(bundle.system.headless)
        )
        if (
            source_mode == "synthetic"
            and headless
            and max_frames == 0
            and bundle.camera.synthetic.get("max_frames") is None
        ):
            raise PipelineError(
                "模拟输入在 --headless 模式下需要有限 --frames N，"
                "或在 config/camera.yaml 的 synthetic.max_frames 设置上限"
            )
        record = (
            bool(options.record)
            if options.record is not None
            else bool(bundle.system.record)
        )
        realtime = (
            bool(options.realtime)
            if options.realtime is not None
            else bool(bundle.system.realtime)
        )
        camera = create_camera(
            bundle,
            options,
            source_mode,
            realtime_override=(
                realtime
                if source_mode == "synthetic" and options.realtime is not None
                else None
            ),
        )
        # 先校验几何标定，避免无效标定时仍去加载大型模型。
        intrinsics, homography, undistorter, simulated_geometry = (
            load_pipeline_geometry(bundle, options, source_mode)
        )
        synthetic_start = (
            int(bundle.camera.synthetic["start_frame"])
            if source_mode == "synthetic"
            else 0
        )
        detector = create_detector(
            bundle,
            options,
            source_mode,
            synthetic_start_frame=synthetic_start,
        )
        from detector import SyntheticDetector

        simulated_detector = isinstance(detector, SyntheticDetector)
        simulated = bool(
            source_mode == "synthetic"
            or simulated_detector
            or simulated_geometry
        )
        try:
            tracker_config = TrackerConfig.from_mapping(bundle.tracker)
            tracker = Tracker(tracker_config)
        except (TrackerError, TypeError, ValueError) as error:
            raise PipelineError(f"初始化跟踪器失败：{error}") from error
        try:
            target_manager = TargetManager(
                bundle.kalman,
                map_width_m=bundle.map.width_m,
                map_height_m=bundle.map.height_m,
            )
        except (TypeError, ValueError) as error:
            raise PipelineError(f"初始化世界坐标目标管理失败：{error}") from error

        if options.ground_point_offset_px is not None:
            ground_offset = tuple(float(v) for v in options.ground_point_offset_px)
            if len(ground_offset) != 2:
                raise PipelineError("ground_point_offset_px 必须是两个数值")
        else:
            raw_offset = bundle.system.localization.get(
                "ground_point_offset_px", [0.0, 0.0]
            )
            ground_offset = (float(raw_offset[0]), float(raw_offset[1]))

        save_annotated_video = (
            bool(options.save_annotated_video)
            if options.save_annotated_video is not None
            else bool(bundle.system.output["save_annotated_video"])
        )
        trajectory_path = project_path(
            options.output_trajectory_path
            if options.output_trajectory_path is not None
            else bundle.system.output["trajectory_path"],
            bundle.root,
        )
        video_path = project_path(
            options.output_video_path
            if options.output_video_path is not None
            else bundle.system.output["video_path"],
            bundle.root,
        )
        metadata_path = project_path(
            options.output_metadata_path
            if options.output_metadata_path is not None
            else bundle.system.output["metadata_path"],
            bundle.root,
        )
        runtime_cfg = bundle.system.runtime
        use_relay = (
            bool(options.use_latest_frame_relay)
            if options.use_latest_frame_relay is not None
            else bool(
                source_mode in {"mindvision", "webcam"}
                and runtime_cfg.get("latest_frame_only", True)
                and runtime_cfg.get("drop_stale_frames", True)
            )
        )
        queue_size = (
            int(options.queue_size)
            if options.queue_size is not None
            else int(bundle.system.queue_size)
        )
        if queue_size < 1:
            raise PipelineError("queue_size 必须大于 0")
        wait_timeout = (
            float(bundle.camera.mindvision["timeout_ms"]) / 1000.0
            if source_mode == "mindvision"
            else max(0.05, float(bundle.camera.timeout_ms) / 1000.0)
        )
        return cls(
            bundle,
            options,
            source_mode=source_mode,
            camera=camera,
            detector=detector,
            tracker=tracker,
            intrinsics=intrinsics,
            homography=homography,
            undistorter=undistorter,
            target_manager=target_manager,
            simulated=simulated,
            simulated_detector=simulated_detector,
            max_frames=max_frames,
            headless=headless,
            record=record,
            save_annotated_video=save_annotated_video,
            wait_timeout_s=wait_timeout,
            ground_point_offset_px=ground_offset,
            trajectory_path=trajectory_path,
            video_path=video_path,
            metadata_path=metadata_path,
            queue_size=queue_size,
            use_latest_frame_relay=use_relay,
        )

    def _build_source_id(self, metadata: Mapping[str, Any]) -> str:
        device = metadata.get("device") if isinstance(metadata.get("device"), Mapping) else {}
        identifier = (
            device.get("serial")
            or device.get("path")
            or device.get("friendly_name")
            or device.get("device_index")
        )
        return f"{self.source_mode}:{identifier or 'default'}"

    def _calibration_status(self) -> str:
        if self.simulated:
            return "simulated-valid"
        physical = "confirmed" if self.intrinsics.physical_validation_confirmed else "pending"
        return f"config-valid/physical-{physical}"

    def _prepare_measurements(
        self,
        tracker_result: Any,
        timestamp_s: float,
    ) -> list[WorldMeasurement]:
        measurements: list[WorldMeasurement] = []
        for matched in tracker_result.matched:
            detection = matched.detection
            try:
                ground_uv = extract_ground_point(
                    detection.bbox_xyxy,
                    offset_px=self.ground_point_offset_px,
                )
            except (GroundPointError, ValueError) as error:
                measurements.append(
                    WorldMeasurement(
                        track_id=matched.track_id,
                        timestamp_s=timestamp_s,
                        ground_uv=None,
                        xy_m=None,
                        valid=False,
                        reject_reason=f"ground_point_error:{error}",
                    )
                )
                continue
            try:
                xy_m = self.homography.project_image_to_world(ground_uv)
            except HomographyError as error:
                measurements.append(
                    WorldMeasurement(
                        track_id=matched.track_id,
                        timestamp_s=timestamp_s,
                        ground_uv=ground_uv,
                        xy_m=None,
                        valid=False,
                        reject_reason=f"projection_error:{error}",
                    )
                )
                continue
            if not self.homography.in_field(xy_m):
                measurements.append(
                    WorldMeasurement(
                        track_id=matched.track_id,
                        timestamp_s=timestamp_s,
                        ground_uv=ground_uv,
                        xy_m=xy_m,
                        valid=False,
                        reject_reason="outside_field",
                    )
                )
            else:
                measurements.append(
                    WorldMeasurement(
                        track_id=matched.track_id,
                        timestamp_s=timestamp_s,
                        ground_uv=ground_uv,
                        xy_m=xy_m,
                        valid=True,
                    )
                )
        return measurements

    def run(self) -> PipelineResult:
        """打开资源并运行完整链路，退出时保证释放相机、窗口和文件。"""
        run_started_perf = time.perf_counter()
        run_started_utc = datetime.now(timezone.utc)
        recorder: TrajectoryRecorder | None = None
        video_writer: AnnotatedVideoWriter | None = None
        window: MiniRadarWindow | None = None
        relay: LatestFrameRelay | None = None
        camera_opened = False
        camera_renderer: CameraViewRenderer | None = None
        map_renderer: MapViewRenderer | None = None

        processed = 0
        rows_written = 0
        dropped_frames = 0
        stage_samples: dict[str, list[float]] = defaultdict(list)
        capture_fps_values: list[float] = []
        last_timestamp: float | None = None
        fallback_frame_id = 0
        capture_fps_ema = 0.0
        trajectory_path_out: str | None = None
        video_path_out: str | None = None
        metadata_path_out: str | None = None

        def process_item(item: CapturedFrame) -> bool:
            nonlocal processed, rows_written, last_timestamp, fallback_frame_id
            nonlocal capture_fps_ema, capture_fps_values
            nonlocal camera_renderer, map_renderer
            packet = item.packet
            frame_started = time.perf_counter()
            expected_size = self.intrinsics.image_size
            if expected_size is None:
                raise PipelineError("内参缺少 image_size")
            actual_size = (int(packet.image.shape[1]), int(packet.image.shape[0]))
            if actual_size != expected_size:
                raise PipelineError(
                    f"输入帧尺寸 {actual_size[0]}×{actual_size[1]} 与几何配置 "
                    f"{expected_size[0]}×{expected_size[1]} 不一致"
                )
            if last_timestamp is not None and packet.timestamp_s <= last_timestamp + 1e-12:
                raise PipelineError(
                    f"时间戳非递增：{packet.timestamp_s} <= {last_timestamp}"
                )

            timings: dict[str, float] = {}
            stage_started = time.perf_counter()
            if self.undistorter is not None:
                image = self.undistorter.apply(packet.image)
            else:
                image = packet.image
            timings["undistort"] = (time.perf_counter() - stage_started) * 1000.0

            stage_started = time.perf_counter()
            detection_result = self.detector.detect(image)
            timings["detect"] = (time.perf_counter() - stage_started) * 1000.0
            detections = [
                _convert_detection(item)
                for item in (getattr(detection_result, "vehicles", []) or [])
            ]

            stage_started = time.perf_counter()
            try:
                tracker_result = self.tracker.update(packet.timestamp_s, detections)
            except TrackerError as error:
                raise PipelineError(f"跟踪失败：{error}") from error
            timings["track"] = (time.perf_counter() - stage_started) * 1000.0

            stage_started = time.perf_counter()
            measurements = self._prepare_measurements(
                tracker_result, packet.timestamp_s
            )
            timings["localize"] = (time.perf_counter() - stage_started) * 1000.0

            stage_started = time.perf_counter()
            targets = self.target_manager.step(
                tracker_result.tracks,
                measurements,
                packet.timestamp_s,
            )
            timings["estimate"] = (time.perf_counter() - stage_started) * 1000.0

            now = time.perf_counter()
            processing_fps = (processed + 1) / max(now - run_started_perf, 1e-9)
            if relay is not None:
                capture_fps = relay.capture_fps
            else:
                if last_timestamp is not None and packet.timestamp_s > last_timestamp:
                    instant = 1.0 / (packet.timestamp_s - last_timestamp)
                    capture_fps_ema = (
                        instant
                        if capture_fps_ema <= 0.0
                        else 0.85 * capture_fps_ema + 0.15 * instant
                    )
                elif capture_fps_ema <= 0.0:
                    capture_fps_ema = float(getattr(self.camera, "fps", 0.0) or 0.0)
                capture_fps = capture_fps_ema
            capture_fps_values.append(capture_fps)

            end_to_end_ms = (
                (time.perf_counter() - item.capture_monotonic_s) * 1000.0
                if item.capture_monotonic_s is not None
                else None
            )

            dashboard: np.ndarray | None = None
            needs_render = (not self.headless) or (video_writer is not None)
            if needs_render:
                if camera_renderer is None:
                    camera_renderer = CameraViewRenderer()
                if map_renderer is None:
                    map_renderer = MapViewRenderer(self.bundle.map, root=self.bundle.root)
                render_started = time.perf_counter()
                camera_annotated = camera_renderer.render(
                    image, tracker_result.tracks, targets
                )
                map_rendered = map_renderer.render(
                    targets,
                    self.target_manager.histories(),
                    simulated=self.simulated,
                )
                stats = DashboardStats(
                    frame_id=packet.frame_id,
                    timestamp_s=packet.timestamp_s,
                    source=self.source_mode,
                    capture_fps=float(capture_fps),
                    processing_fps=float(processing_fps),
                    end_to_end_ms=end_to_end_ms,
                    target_count=len(targets),
                    dropped_frames=relay.dropped if relay is not None else 0,
                    calibration_status=self._calibration_status(),
                    simulated=self.simulated,
                    stage_ms={
                        **timings,
                        "total": (time.perf_counter() - frame_started) * 1000.0,
                    },
                    notes=(
                        "Simulated input/geometry; not a hardware validation result."
                        if self.simulated
                        else "Values are computed online; physical accuracy requires field validation."
                    ),
                )
                dashboard = compose_dashboard(camera_annotated, map_rendered, stats)
                timings["render"] = (time.perf_counter() - render_started) * 1000.0
            else:
                timings["render"] = 0.0
            timings["total"] = (time.perf_counter() - frame_started) * 1000.0

            if recorder is not None:
                track_map = tracker_result.track_map
                target_map = {target.track_id: target for target in targets}
                measurement_map = {
                    measurement.track_id: measurement for measurement in measurements
                }
                track_ids = sorted(set(track_map) | set(target_map))
                rows: list[dict[str, Any]] = []
                runtime_info = {
                    "capture_fps": capture_fps,
                    "processing_fps": processing_fps,
                }
                for track_id in track_ids:
                    rows.append(
                        build_trajectory_row(
                            frame_id=packet.frame_id,
                            timestamp_s=packet.timestamp_s,
                            track=track_map.get(track_id),
                            target=target_map.get(track_id),
                            measurement=measurement_map.get(track_id),
                            timings_ms=timings,
                            runtime=runtime_info,
                            source_id=packet.source_id,
                            geometry_id=packet.geometry_id,
                            config_version=self.bundle.config_version,
                            simulated=self.simulated,
                        )
                    )
                if not rows:
                    rows.append(
                        build_trajectory_row(
                            frame_id=packet.frame_id,
                            timestamp_s=packet.timestamp_s,
                            track=None,
                            target=None,
                            measurement=None,
                            timings_ms=timings,
                            runtime=runtime_info,
                            source_id=packet.source_id,
                            geometry_id=packet.geometry_id,
                            config_version=self.bundle.config_version,
                            simulated=self.simulated,
                        )
                    )
                recorder.write_rows(rows)
                rows_written += len(rows)

            if video_writer is not None and dashboard is not None:
                video_writer.write(dashboard)

            should_stop = False
            if window is not None and dashboard is not None:
                should_stop = window.show(dashboard)

            for name in (
                "undistort",
                "detect",
                "track",
                "localize",
                "estimate",
                "render",
                "total",
            ):
                stage_samples[name].append(float(timings.get(name, 0.0)))
            processed += 1
            last_timestamp = packet.timestamp_s
            return should_stop

        try:
            self.camera.open()
            camera_opened = True
            self._camera_metadata = self.camera.get_metadata()
            self._source_id = self._build_source_id(self._camera_metadata)
            declared_fps = getattr(self.camera, "fps", None)
            if declared_fps:
                capture_fps_ema = float(declared_fps)
            if self.record:
                recorder = TrajectoryRecorder(self.trajectory_path)
                trajectory_path_out = str(self.trajectory_path)
                if self.save_annotated_video:
                    output_fps = float(
                        getattr(self.camera, "fps", None)
                        or self.bundle.camera.fps
                        or 30.0
                    )
                    video_writer = AnnotatedVideoWriter(self.video_path, output_fps)
                    video_path_out = str(self.video_path)
                metadata_path_out = str(self.metadata_path)
            if not self.headless:
                window = MiniRadarWindow("MiniRadar", headless=False)

            if self.use_latest_frame_relay:
                relay = LatestFrameRelay(
                    self.camera,
                    self.geometry_id,
                    self._source_id,
                    queue_size=self.queue_size,
                    timeout_s=self.wait_timeout_s,
                )
                relay.start()
                while self.max_frames == 0 or processed < self.max_frames:
                    try:
                        item = relay.get(timeout=0.2)
                    except queue.Empty:
                        error = relay.error
                        if error is not None:
                            raise PipelineError(f"实时采集失败：{error}") from error
                        continue
                    if process_item(item):
                        break
            else:
                while self.max_frames == 0 or processed < self.max_frames:
                    try:
                        image = self.camera.read(self.wait_timeout_s)
                    except CameraError as error:
                        if _is_end_of_stream(error, self.camera):
                            break
                        raise PipelineError(f"相机/视频取帧失败：{error}") from error
                    except ValueError as error:
                        raise PipelineError(f"取帧参数错误：{error}") from error
                    capture_time = time.monotonic()
                    frame_id = getattr(self.camera, "last_frame_id", None)
                    if frame_id is None:
                        frame_id = fallback_frame_id
                        fallback_frame_id += 1
                    timestamp = getattr(self.camera, "last_timestamp_s", None)
                    if timestamp is None:
                        timestamp = capture_time
                    try:
                        packet = FramePacket(
                            frame_id=int(frame_id),
                            timestamp_s=float(timestamp),
                            image=image,
                            source_id=self._source_id,
                            geometry_id=self.geometry_id,
                        )
                    except (TypeError, ValueError) as error:
                        raise PipelineError(f"构造帧数据失败：{error}") from error
                    capture_monotonic = (
                        capture_time
                        if self.source_mode in {"mindvision", "webcam"}
                        else None
                    )
                    if process_item(
                        CapturedFrame(
                            packet=packet,
                            capture_monotonic_s=capture_monotonic,
                        )
                    ):
                        break
            if processed == 0:
                raise PipelineError("输入源没有产生任何可处理帧")
        finally:
            if relay is not None:
                relay.stop()
                dropped_frames = relay.dropped
            if recorder is not None:
                recorder.close()
            if video_writer is not None:
                video_writer.close()
            if window is not None:
                window.close()
            if camera_opened:
                try:
                    self.camera.close()
                except Exception:
                    pass

        elapsed_s = max(time.perf_counter() - run_started_perf, 1e-9)
        processing_fps = processed / elapsed_s
        capture_fps = (
            float(np.mean(capture_fps_values)) if capture_fps_values else 0.0
        )
        stage_mean_ms = {
            name: float(np.mean(values)) if values else 0.0
            for name, values in stage_samples.items()
        }
        metrics: dict[str, Any] | None = None
        if recorder is not None and rows_written > 0:
            try:
                metrics = evaluate_trajectory_file(self.trajectory_path)
            except Exception:
                metrics = None
        result = PipelineResult(
            frames_processed=processed,
            target_rows=rows_written,
            dropped_frames=dropped_frames,
            elapsed_s=elapsed_s,
            processing_fps=processing_fps,
            capture_fps=capture_fps,
            stage_mean_ms=stage_mean_ms,
            trajectory_path=trajectory_path_out,
            metadata_path=metadata_path_out,
            video_path=video_path_out,
            metrics=metrics,
            simulated=self.simulated,
            source_mode=self.source_mode,
            geometry_id=self.geometry_id,
        )
        if self.record and metadata_path_out is not None:
            detector_metadata: dict[str, Any] = {
                "class": type(self.detector).__name__,
                "simulated": self.simulated_detector,
            }
            getter = getattr(self.detector, "get_metadata", None)
            if callable(getter):
                try:
                    detector_metadata.update(getter())
                except Exception:
                    pass
            metadata = {
                "schema": "miniradar.run_metadata.v1",
                "run_started_utc": run_started_utc.isoformat(),
                "run_finished_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_s": elapsed_s,
                "source_mode": self.source_mode,
                "simulated": self.simulated,
                "hardware_validation": (
                    "not_applicable_simulated"
                    if self.simulated
                    else "requires_manual_field_validation"
                ),
                "config": config_summary(self.bundle),
                "camera": self._camera_metadata,
                "detector": detector_metadata,
                "intrinsics": {
                    "valid": self.intrinsics.valid,
                    "simulated": self.intrinsics.simulated,
                    "image_size": list(self.intrinsics.image_size or []),
                    "geometry_id": self.intrinsics.geometry_id,
                    "physical_validation_confirmed": self.intrinsics.physical_validation_confirmed,
                    "rms_px": self.intrinsics.rms_px,
                },
                "homography": {
                    "valid": self.homography.valid,
                    "simulated": self.homography.simulated,
                    "geometry_id": self.homography.geometry_id,
                    "validation_confirmed": self.homography.validation_confirmed,
                    "map_size": list(self.homography.map_size),
                },
                "frames_processed": processed,
                "target_rows": rows_written,
                "dropped_frames": dropped_frames,
                "processing_fps": processing_fps,
                "capture_fps": capture_fps,
                "stage_mean_ms": stage_mean_ms,
                "metrics": metrics,
                "outputs": {
                    "trajectory": trajectory_path_out,
                    "annotated_video": video_path_out,
                },
            }
            write_metadata(self.metadata_path, metadata)
        return result


__all__ = [
    "CapturedFrame",
    "LatestFrameRelay",
    "MiniRadarPipeline",
    "PipelineError",
    "PipelineOptions",
    "PipelineResult",
    "create_camera",
    "create_detector",
    "load_pipeline_geometry",
]
