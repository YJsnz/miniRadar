"""在线同步链路的线程解耦：采集、推理、记录与 GUI 刷新分离。"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import threading
import time
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from camera.synthetic import SyntheticCamera, SyntheticVehicle
from core.config import (
    PROJECT_ROOT,
    load_application_config,
    load_synthetic_config,
)
from core.pipeline import BoundedLatestQueue
from core.types import WorldMeasurement
from detector.synthetic import SyntheticDetector
from estimation import WorldEstimator
from evaluation import FrameTimings, TraceRecorder, compute_config_version
from localization import (
    HomographyCalibration,
    Undistorter,
    WorldBounds,
    WorldLocator,
    bottom_center,
)
from tracking import MultiObjectTracker
from visualization import DisplaySnapshot, ProcessingStatus


@dataclass(frozen=True, slots=True)
class CapturedFrame:
    frame_id: int
    timestamp_s: float
    image_bgr: np.ndarray


class AsyncPipelineRunner:
    """采集/推理双线程，两个阶段都用有界最新项队列连接。"""

    def __init__(
        self,
        source: Callable[[threading.Event], Iterator[CapturedFrame]],
        processor: Callable[[CapturedFrame], DisplaySnapshot],
        *,
        queue_size: int = 2,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.source = source
        self.processor = processor
        self.stop_event = stop_event or threading.Event()
        self.capture_queue: BoundedLatestQueue[CapturedFrame] = (
            BoundedLatestQueue(queue_size)
        )
        self.display_queue: BoundedLatestQueue[DisplaySnapshot] = (
            BoundedLatestQueue(queue_size)
        )
        self.captured_count = 0
        self.processed_count = 0
        self.error: BaseException | None = None
        self._inference_thread: threading.Thread | None = None
        self._capture_thread: threading.Thread | None = None

    def start(self) -> None:
        if self._capture_thread is not None or self._inference_thread is not None:
            raise RuntimeError("AsyncPipelineRunner 已启动")
        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name="miniradar-capture",
            daemon=True,
        )
        self._inference_thread = threading.Thread(
            target=self._inference_loop,
            name="miniradar-inference",
            daemon=True,
        )
        self._inference_thread.start()
        self._capture_thread.start()

    def _capture_loop(self) -> None:
        try:
            for captured in self.source(self.stop_event):
                if self.stop_event.is_set():
                    break
                self.capture_queue.put_latest(captured)
                self.captured_count += 1
        except BaseException as error:
            self.error = error
            self.stop_event.set()
        finally:
            self.capture_queue.close()

    def _inference_loop(self) -> None:
        try:
            while not self.stop_event.is_set():
                captured = self.capture_queue.get_latest(0.1)
                if captured is None:
                    if self.capture_queue.closed:
                        break
                    continue
                snapshot = self.processor(captured)
                dropped = (
                    self.capture_queue.dropped_count
                    + self.display_queue.dropped_count
                )
                snapshot = replace(
                    snapshot,
                    status=replace(
                        snapshot.status,
                        dropped_frames=dropped,
                    ),
                )
                self.display_queue.put_latest(snapshot)
                self.processed_count += 1
        except BaseException as error:
            self.error = error
            self.stop_event.set()
        finally:
            try:
                close = getattr(self.processor, "close", None)
                if callable(close):
                    close()
            finally:
                self.display_queue.close()

    def stop(self) -> None:
        self.stop_event.set()

    def join(self, timeout: float | None = None) -> None:
        deadline = None if timeout is None else time.monotonic() + timeout
        for thread in (self._capture_thread, self._inference_thread):
            if thread is None:
                continue
            remaining = (
                None
                if deadline is None
                else max(0.0, deadline - time.monotonic())
            )
            thread.join(remaining)
        if self.error is not None:
            raise RuntimeError("在线流水线线程失败") from self.error

    def wait_until_done(self, timeout: float | None = None) -> None:
        self.join(timeout)


class SyntheticRealtimeProcessor:
    """完整合成在线链路：检测→跟踪→真实检测定位→世界估计→记录。"""

    def __init__(
        self,
        *,
        config_dir: str | Path = "config",
        camera: SyntheticCamera | None = None,
        record_path: str | Path | None = None,
        fps: float | None = None,
        occlusion_every: int = 0,
        occlusion_length: int = 2,
    ) -> None:
        self.config_dir = Path(config_dir).expanduser().resolve()
        self.app = load_application_config(
            self.config_dir,
            root=PROJECT_ROOT,
            validate_geometry=False,
        )
        self.synthetic = load_synthetic_config(
            self.config_dir / "synthetic.yaml",
            root=PROJECT_ROOT,
        )
        if fps is not None:
            if (
                isinstance(fps, bool)
                or not isinstance(fps, (int, float))
                or not math.isfinite(float(fps))
                or fps <= 0
            ):
                raise ValueError("fps 必须是有限正数")
            self.synthetic = replace(
                self.synthetic,
                camera=replace(self.synthetic.camera, fps=float(fps)),
            )
        vehicles = [
            SyntheticVehicle(
                item.ground_truth_id,
                item.robot_id,
                item.start_xy_m,
                item.velocity_mps,
            )
            for item in self.synthetic.detection.targets
        ]
        self.camera = camera or SyntheticCamera(
            width=self.synthetic.camera.width,
            height=self.synthetic.camera.height,
            fps=self.synthetic.camera.fps,
            seed=self.synthetic.camera.seed,
            vehicles=vehicles,
            annotate=False,
        )
        self.detector = SyntheticDetector(self.synthetic)
        self.tracker = MultiObjectTracker(
            self.app.tracker,
            box_config=self.app.kalman.box,
        )
        self.locator = WorldLocator.from_configs(
            self.synthetic.homography,
            self.app.map,
            expected_image_size=(
                self.synthetic.camera.width,
                self.synthetic.camera.height,
            ),
        )
        self.world_estimator = WorldEstimator(self.app.kalman.world)
        self.config_version = compute_config_version(
            self.config_dir,
            root=PROJECT_ROOT,
        )
        self.recorder = (
            TraceRecorder(
                record_path,
                config_version=self.config_version,
                truth_source="synthetic_ground_truth",
            )
            if record_path is not None
            else None
        )
        self.occlusion_every = int(occlusion_every)
        self.occlusion_length = int(occlusion_length)
        self._last_processing_at: float | None = None
        self._processing_fps: float | None = None
        self._closed = False

    def _visible_detections(
        self,
        frame_id: int,
        detections,
    ):
        if (
            self.occlusion_every <= 0
            or frame_id < self.occlusion_every
            or frame_id % self.occlusion_every >= self.occlusion_length
        ):
            return detections, set()
        visible = []
        hidden_ids: set[str] = set()
        for detection in detections:
            if (
                detection.armor_candidates
                and detection.armor_candidates[0].robot_id is not None
            ):
                hidden_ids.add(detection.armor_candidates[0].robot_id)
            else:
                hidden_ids.add(f"vehicle#{len(visible)}")
        return [], hidden_ids

    def process(self, captured: CapturedFrame) -> DisplaySnapshot:
        if self._closed:
            raise RuntimeError("SyntheticRealtimeProcessor 已关闭")
        frame_id = captured.frame_id
        timestamp = captured.timestamp_s
        total_started = time.perf_counter()

        detector_started = time.perf_counter()
        detections = self.detector.detect(
            captured.image_bgr,
            frame_id=frame_id,
        )
        detections, hidden_robots = self._visible_detections(
            frame_id, detections
        )
        inference_ms = (time.perf_counter() - detector_started) * 1000.0

        existing_ids = sorted(self.tracker.targets.targets)
        tracking_started = time.perf_counter()
        tracks = self.tracker.update(
            detections,
            timestamp_s=timestamp,
            frame_id=frame_id,
        )
        tracking_ms = (time.perf_counter() - tracking_started) * 1000.0

        # 只有当前帧真实匹配到车辆检测的 track 才构造世界测量。
        vehicle_for_track: dict[int, int] = {}
        association = self.tracker.last_association
        if association is not None:
            for row, detection_col in association.matches:
                if row < len(existing_ids):
                    vehicle_for_track[existing_ids[row]] = detection_col
            new_track_ids = sorted(
                set(self.tracker.targets.targets) - set(existing_ids)
            )
            for track_id, detection_col in zip(
                new_track_ids, association.unmatched_detections
            ):
                vehicle_for_track[track_id] = detection_col

        localization_started = time.perf_counter()
        measurements: list[WorldMeasurement] = []
        for track in tracks:
            vehicle_index = vehicle_for_track.get(track.track_id)
            if vehicle_index is None:
                continue
            detection = detections[vehicle_index]
            measurements.append(
                self.locator.to_world_measurement(
                    track_id=track.track_id,
                    timestamp_s=timestamp,
                    bbox_xyxy=detection.bbox_xyxy,
                )
            )
        localization_ms = (
            time.perf_counter() - localization_started
        ) * 1000.0

        estimation_started = time.perf_counter()
        targets = self.world_estimator.update(
            measurements,
            tracks,
            timestamp,
        )
        estimation_ms = (
            time.perf_counter() - estimation_started
        ) * 1000.0

        truth_boxes = self.camera.ground_truth_boxes(frame_id)
        truth_by_robot = {item.robot_id: item for item in truth_boxes}
        truth_by_track: dict[int, tuple[float, float]] = {}
        truth_velocity_by_track: dict[int, tuple[float, float]] = {}
        truth_ids: dict[int, str] = {}
        truth_occluded: dict[int, bool] = {}
        for track in tracks:
            if track.robot_id is None or track.robot_id not in truth_by_robot:
                continue
            truth = truth_by_robot[track.robot_id]
            truth_by_track[track.track_id] = truth.world_xy_m
            truth_velocity_by_track[track.track_id] = truth.velocity_mps
            truth_ids[track.track_id] = truth.ground_truth_id
            truth_occluded[track.track_id] = track.robot_id in hidden_robots

        total_ms = (time.perf_counter() - total_started) * 1000.0
        now = time.monotonic()
        if self._last_processing_at is not None and now > self._last_processing_at:
            self._processing_fps = 1.0 / (now - self._last_processing_at)
        self._last_processing_at = now
        timings = FrameTimings(
            inference_ms=inference_ms,
            tracking_ms=tracking_ms,
            localization_ms=localization_ms,
            estimation_ms=estimation_ms,
            total_ms=total_ms,
        )
        if self.recorder is not None:
            timed_out_ids = [
                target.track_id
                for target in targets
                if target.is_predicted and target.xy_m is None
            ]
            self.recorder.record_frame(
                frame_id=frame_id,
                timestamp_s=timestamp,
                vehicles=detections,
                tracks=tracks,
                targets=targets,
                measurements=measurements,
                timings=timings,
                truth_by_track=truth_by_track,
                truth_velocity_by_track=truth_velocity_by_track,
                truth_ids=truth_ids,
                truth_occluded=truth_occluded,
                truth_source="synthetic_ground_truth",
                prediction_timed_out_ids=timed_out_ids,
            )

        track_for_vehicle = {
            vehicle_index: track_id
            for track_id, vehicle_index in vehicle_for_track.items()
        }
        status = ProcessingStatus(
            source="synthetic",
            mode="full_simulated_pipeline",
            calibration_status="simulated_valid",
            geometry_id=self.synthetic.intrinsics.geometry_id or "",
            capture_fps=self.synthetic.camera.fps,
            processing_fps=self._processing_fps,
            end_to_end_ms=total_ms,
            dropped_frames=0,
            target_count=len(targets),
            stage_timings_ms={
                "detect": inference_ms,
                "track": tracking_ms,
                "loc": localization_ms,
                "est": estimation_ms,
            },
            message="truth=synthetic_ground_truth",
        )
        return DisplaySnapshot(
            frame_id=frame_id,
            timestamp_s=timestamp,
            frame_bgr=captured.image_bgr,
            vehicles=detections,
            tracks=tracks,
            targets=targets,
            measurements=measurements,
            status=status,
            track_for_vehicle=track_for_vehicle,
        )

    __call__ = process

    def close(self) -> None:
        if self._closed:
            return
        if self.recorder is not None:
            self.recorder.close()
        self._closed = True


class IndustrialRealtimeProcessor:
    """MindVision 实机可视化；有有效标定时自动启用定位与世界估计。"""

    def __init__(
        self,
        *,
        config_dir: str | Path = "config",
        record_path: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        from camera import MindVisionCamera
        from detector import Detector

        self.config_dir = Path(config_dir).expanduser().resolve()
        self.app = load_application_config(
            self.config_dir,
            root=PROJECT_ROOT,
            validate_geometry=False,
        )
        self.camera = MindVisionCamera(
            exposure_time_us=self.app.camera.exposure_us,
            device_serial=self.app.camera.serial,
            timeout_ms=self.app.camera.timeout_ms,
            analog_gain=self.app.camera.gain,
        )
        self.detector = Detector.from_files(
            None,
            None,
            self.app.detector,
            device or self.app.detector.device,
        )
        self.detection_device = getattr(
            self.detector,
            "device",
            device or self.app.detector.device,
        )
        self.tracker = MultiObjectTracker(
            self.app.tracker,
            box_config=self.app.kalman.box,
        )
        homography_model = None
        if self.app.homography.H is not None:
            try:
                homography_model = HomographyCalibration.from_config(
                    self.app.homography,
                    require_valid=False,
                )
            except ValueError:
                homography_model = None

        self.calibration_status = "uncalibrated"
        self.geometry_id = None
        self.undistorter = None
        self.locator = None
        if homography_model is not None:
            if (
                self.app.intrinsics.valid
                and homography_model.geometry_id
                == self.app.intrinsics.geometry_id
                and homography_model.image_size
                == self.app.intrinsics.image_size
            ):
                self.undistorter = Undistorter(self.app.intrinsics)
                self.locator = WorldLocator(
                    homography_model,
                    WorldBounds.from_map_config(self.app.map),
                )
                self.calibration_status = (
                    "valid"
                    if self.app.homography.valid
                    and self.app.homography.validation_confirmed
                    else "calibrated_homography_unconfirmed"
                )
            elif homography_model.geometry_id.startswith("raw:"):
                self.locator = WorldLocator(
                    homography_model,
                    WorldBounds.from_map_config(self.app.map),
                )
                self.calibration_status = (
                    "raw_homography_verified"
                    if self.app.homography.valid
                    and self.app.homography.validation_confirmed
                    else "raw_homography_unconfirmed"
                )
            elif self.app.intrinsics.valid:
                self.calibration_status = "geometry_mismatch"
            self.geometry_id = homography_model.geometry_id
        self.world_estimator = WorldEstimator(self.app.kalman.world)
        self.config_version = compute_config_version(
            self.config_dir,
            root=PROJECT_ROOT,
        )
        self.recorder = (
            TraceRecorder(
                record_path,
                config_version=self.config_version,
                truth_source="none",
            )
            if record_path is not None
            else None
        )
        self._last_processing_at: float | None = None
        self._last_capture_timestamp: float | None = None
        self._processing_fps: float | None = None
        self._capture_fps: float | None = None
        self._closed = False

    def process(self, captured: CapturedFrame) -> DisplaySnapshot:
        if self._closed:
            raise RuntimeError("IndustrialRealtimeProcessor 已关闭")
        timestamp = captured.timestamp_s
        if (
            self._last_capture_timestamp is not None
            and timestamp > self._last_capture_timestamp
        ):
            self._capture_fps = 1.0 / (timestamp - self._last_capture_timestamp)
        self._last_capture_timestamp = timestamp
        total_started = time.perf_counter()
        working_frame = (
            self.undistorter.apply(captured.image_bgr)
            if self.undistorter is not None
            else captured.image_bgr
        )
        frame_size = (working_frame.shape[1], working_frame.shape[0])
        mapping_enabled = bool(
            self.locator is not None
            and frame_size == self.locator.image_size
        )
        detection_started = time.perf_counter()
        vehicles = self.detector.detect(working_frame)
        inference_ms = (time.perf_counter() - detection_started) * 1000.0

        existing_ids = sorted(self.tracker.targets.targets)
        tracking_started = time.perf_counter()
        tracks = self.tracker.update(
            vehicles,
            timestamp_s=timestamp,
            frame_id=captured.frame_id,
        )
        tracking_ms = (time.perf_counter() - tracking_started) * 1000.0
        vehicle_for_track: dict[int, int] = {}
        association = self.tracker.last_association
        if association is not None:
            for row, detection_col in association.matches:
                if row < len(existing_ids):
                    vehicle_for_track[existing_ids[row]] = detection_col
            new_ids = sorted(
                set(self.tracker.targets.targets) - set(existing_ids)
            )
            for track_id, detection_col in zip(
                new_ids, association.unmatched_detections
            ):
                vehicle_for_track[track_id] = detection_col

        localization_started = time.perf_counter()
        measurements: list[WorldMeasurement] = []
        if self.locator is not None and mapping_enabled:
            for track in tracks:
                vehicle_index = vehicle_for_track.get(track.track_id)
                if vehicle_index is None:
                    continue
                measurements.append(
                    self.locator.to_world_measurement(
                        track_id=track.track_id,
                        timestamp_s=timestamp,
                        bbox_xyxy=vehicles[vehicle_index].bbox_xyxy,
                    )
                )
        localization_ms = (
            time.perf_counter() - localization_started
        ) * 1000.0

        estimation_started = time.perf_counter()
        targets = (
            self.world_estimator.update(measurements, tracks, timestamp)
            if self.locator is not None and mapping_enabled
            else []
        )
        estimation_ms = (
            time.perf_counter() - estimation_started
        ) * 1000.0
        total_ms = (time.perf_counter() - total_started) * 1000.0
        now = time.monotonic()
        if self._last_processing_at is not None and now > self._last_processing_at:
            self._processing_fps = 1.0 / (now - self._last_processing_at)
        self._last_processing_at = now
        timings = FrameTimings(
            inference_ms=inference_ms,
            tracking_ms=tracking_ms,
            localization_ms=localization_ms,
            estimation_ms=estimation_ms,
            total_ms=total_ms,
        )
        if self.recorder is not None:
            self.recorder.record_frame(
                frame_id=captured.frame_id,
                timestamp_s=timestamp,
                vehicles=vehicles,
                tracks=tracks,
                targets=targets,
                measurements=measurements,
                timings=timings,
                truth_source="none",
            )
        track_for_vehicle = {
            vehicle_index: track_id
            for track_id, vehicle_index in vehicle_for_track.items()
        }
        if self.locator is not None and not mapping_enabled:
            calibration_status = "geometry_mismatch"
            mode = "detection_tracking_geometry_mismatch"
            message = (
                f"H 图像尺寸 {self.locator.image_size} 与当前帧 "
                f"{frame_size} 不一致，已禁用地图定位"
            )
        elif self.locator is not None:
            calibration_status = self.calibration_status
            mode = "full_realtime" if self.undistorter is not None else "raw_homography_realtime"
            message = (
                f"H 原始像素映射：{self.calibration_status}，"
                f"检测设备：{self.detection_device}"
                if self.undistorter is None
                else f"真实相机去畸变与 H 映射已启用，检测设备：{self.detection_device}"
            )
        else:
            calibration_status = self.calibration_status
            mode = "detection_tracking_uncalibrated"
            message = (
                f"尚未加载可用 H，仅显示相机检测与跟踪；"
                f"检测设备：{self.detection_device}"
            )
        status = ProcessingStatus(
            source="industrial",
            mode=mode,
            calibration_status=calibration_status,
            geometry_id=self.geometry_id or "uncalibrated:industrial",
            capture_fps=self._capture_fps,
            processing_fps=self._processing_fps,
            end_to_end_ms=total_ms,
            dropped_frames=0,
            target_count=len(targets) if targets else len(tracks),
            stage_timings_ms={
                "detect": inference_ms,
                "track": tracking_ms,
                "loc": localization_ms,
                "est": estimation_ms,
            },
            message=message,
        )
        return DisplaySnapshot(
            frame_id=captured.frame_id,
            timestamp_s=timestamp,
            frame_bgr=working_frame,
            vehicles=vehicles,
            tracks=tracks,
            targets=targets,
            measurements=measurements,
            status=status,
            track_for_vehicle=track_for_vehicle,
        )

    __call__ = process

    def close(self) -> None:
        if self._closed:
            return
        if self.recorder is not None:
            self.recorder.close()
        self._closed = True


def synthetic_camera_source(
    camera: SyntheticCamera,
    *,
    max_frames: int,
    fps: float,
    realtime: bool = True,
) -> Callable[[threading.Event], Iterator[CapturedFrame]]:
    if max_frames < 1 or fps <= 0:
        raise ValueError("max_frames 和 fps 必须大于 0")

    def source(stop_event: threading.Event) -> Iterator[CapturedFrame]:
        camera.open()
        started = time.monotonic()
        try:
            for frame_id in range(max_frames):
                if stop_event.is_set():
                    break
                if realtime:
                    delay = started + frame_id / fps - time.monotonic()
                    if delay > 0 and stop_event.wait(delay):
                        break
                image = camera.read()
                yield CapturedFrame(
                    frame_id=frame_id,
                    timestamp_s=frame_id / fps,
                    image_bgr=image,
                )
        finally:
            camera.close()

    return source


def live_camera_source(
    camera,
    *,
    max_frames: int = 0,
    realtime: bool = True,
) -> Callable[[threading.Event], Iterator[CapturedFrame]]:
    """MindVision 实时源；``max_frames=0`` 表示持续到用户退出。"""

    if max_frames < 0:
        raise ValueError("max_frames 不能小于 0")

    def source(stop_event: threading.Event) -> Iterator[CapturedFrame]:
        camera.open()
        started = time.monotonic()
        frame_id = 0
        try:
            while not stop_event.is_set() and (max_frames == 0 or frame_id < max_frames):
                image = camera.read()
                timestamp = time.monotonic() - started
                yield CapturedFrame(
                    frame_id=frame_id,
                    timestamp_s=max(timestamp, 0.0),
                    image_bgr=image,
                )
                frame_id += 1
                if not realtime:
                    continue
        finally:
            camera.close()

    return source
