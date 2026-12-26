"""真实相机驱动的雷达前端数据引擎。

该引擎不使用模拟相机或模拟检测结果：
* 相机来源为 config/camera.yaml 或命令行指定的 MindVision / USB / 视频；
* 相机内参来自 config/camera_intrinsics.yaml；
* 单应性来自 config/homography.yaml，未标定时只显示地图底图，不伪造坐标；
* 检测器只加载车辆模型 car.pt，不加载或运行装甲板模型；检测器不可用时
  仍保留真实相机画面。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping

import numpy as np

from camera.base import Camera
from core.config import ConfigBundle, load_config_bundle, project_path
from core.pipeline import PipelineOptions, create_camera
from core.types import TargetState, TrackState, VehicleDetection, WorldMeasurement
from detector import VehicleOnlyDetector
from localization.calibration import CameraIntrinsics, load_intrinsics
from localization.ground_point import GroundPointError, extract_ground_point
from localization.perspective import (
    Homography,
    HomographyError,
    build_field_four_point_homography,
    load_homography,
)
from localization.undistort import Undistorter
from management.target import TargetManager
from tracking.tracker import Tracker, TrackerConfig
from tool.common.paths import write_yaml_atomic
from visualization.camera_view import CameraViewRenderer


@dataclass
class LiveOptions:
    """真实相机界面启动参数。"""

    config_path: str = "config/system.yaml"
    source: str | None = None
    serial: str | None = None
    exposure_us: int | None = None
    video_path: str | None = None
    device: str = "auto"
    intrinsics_path: str | None = None
    homography_path: str | None = None


@dataclass
class RadarFrame:
    """界面消费的一帧真实相机处理结果。"""

    frame_id: int
    timestamp_s: float
    camera_image: np.ndarray
    targets: list[dict[str, Any]]
    histories: dict[int, list[tuple[float, float]]]
    stats: dict[str, Any]
    events: list[tuple[str, str]]
    calibration_image: np.ndarray | None = None


class RadarLiveEngine:
    """把真实相机帧接入现有检测、跟踪、定位和地图显示流程。"""

    def __init__(
        self,
        options: LiveOptions | None = None,
        *,
        bundle: ConfigBundle | None = None,
        camera_factory: Callable[[], Any] | None = None,
        detector_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.options = options or LiveOptions()
        self.bundle = bundle
        self.camera_factory = camera_factory
        self.detector_factory = detector_factory
        self.camera: Any = None
        self.intrinsics: CameraIntrinsics | None = None
        self.undistorter: Undistorter | None = None
        self.homography: Homography | None = None
        self.homography_path: Path | None = None
        self._homography_lock = threading.Lock()
        self._world_lock = threading.Lock()
        self._last_frame_size: tuple[int, int] | None = None
        self._last_frame_size_ok = False
        self.detector: Any = None
        self.detector_mode = "unavailable"
        self.tracker: Tracker | None = None
        self.target_manager: TargetManager | None = None
        self.startup_events: list[tuple[str, str]] = []
        self.source_mode = "mindvision"
        self.source_label = "CAMERA"
        self.camera_metadata: dict[str, Any] = {}
        self.pace_fps: float | None = None
        self._renderer = CameraViewRenderer()
        self._opened = False
        self._closed = False
        self._frame_count = 0
        self._last_timestamp_s: float | None = None
        self._known_tracks: dict[int, TrackState] = {}
        self._process_ms_ema: float | None = None
        self._size_warning_emitted = False
        self._undistort_warning_emitted = False
        self._read_timeout_s = 1.0

    def _event(self, level: str, message: str) -> None:
        self.startup_events.append((level, message))

    def _resolve_source(self) -> str:
        raw_source = (
            self.options.source
            or self.bundle.camera.source
            or self.bundle.system.source
        )
        source = str(raw_source).strip().lower()
        if source == "industrial":
            return "mindvision"
        if source in {"mindvision", "webcam", "video"}:
            return source
        raise RuntimeError(
            "实时雷达界面不自动使用模拟输入。请在 config/camera.yaml "
            "或 --source 中选择 mindvision、webcam 或 video。"
        )

    def _source_display_label(
        self,
        metadata: Mapping[str, Any],
        image_size: tuple[int, int] | None,
    ) -> str:
        device = metadata.get("device")
        device_map = device if isinstance(device, Mapping) else {}
        identifier = (
            device_map.get("serial")
            or device_map.get("path")
            or device_map.get("friendly_name")
            or self.options.serial
            or self.source_mode
        )
        text = f"{self.source_mode.upper()} {identifier}"
        if image_size is not None:
            text += f" · {image_size[0]}×{image_size[1]}"
        return text

    def open(self) -> None:
        """在后台线程中连接真实相机并加载标定/检测器。"""
        if self._opened:
            return
        self.startup_events = []
        if self.bundle is None:
            self.bundle = load_config_bundle(self.options.config_path)
        self.source_mode = self._resolve_source()

        if self.camera_factory is not None:
            self.camera = self.camera_factory()
        else:
            pipeline_options = PipelineOptions(
                source=self.source_mode,
                serial=self.options.serial,
                exposure_us=self.options.exposure_us,
                video_path=self.options.video_path,
                device=self.options.device,
            )
            self.camera = create_camera(
                self.bundle,
                pipeline_options,
                self.source_mode,
            )
        self.camera.open()
        self._opened = True
        self.camera_metadata = dict(self.camera.get_metadata() or {})
        metadata_size = self.camera_metadata.get("image_size")
        initial_size = (
            (int(metadata_size[0]), int(metadata_size[1]))
            if isinstance(metadata_size, (list, tuple)) and len(metadata_size) == 2
            else None
        )
        self.source_label = self._source_display_label(
            self.camera_metadata, initial_size
        )
        self._event("OK", f"真实相机已连接：{self.source_label}")

        if self.source_mode == "mindvision":
            self._read_timeout_s = max(
                0.1,
                float(self.bundle.camera.mindvision.get("timeout_ms", 1000)) / 1000.0,
            )
        else:
            self._read_timeout_s = 1.0
        if self.source_mode == "video":
            fps = getattr(self.camera, "fps", None)
            if fps:
                self.pace_fps = float(fps)

        intrinsics_path = (
            project_path(self.options.intrinsics_path, self.bundle.root)
            if self.options.intrinsics_path is not None
            else self.bundle.camera_intrinsics_path
        )
        try:
            self.intrinsics = load_intrinsics(intrinsics_path, require_valid=True)
            self.undistorter = Undistorter.from_intrinsics(self.intrinsics)
            self._event(
                "OK",
                "相机内参已加载："
                f"{self.intrinsics.image_size[0]}×{self.intrinsics.image_size[1]}",
            )
        except Exception as error:
            self.intrinsics = None
            self.undistorter = None
            self._event(
                "WARN",
                f"内参未就绪，将显示相机原始画面：{error}",
            )

        homography_path = (
            project_path(self.options.homography_path, self.bundle.root)
            if self.options.homography_path is not None
            else self.bundle.homography_path
        )
        self.homography_path = homography_path
        try:
            homography = load_homography(homography_path, require_valid=True)
            if self.intrinsics is None:
                raise HomographyError("相机内参无效，无法校验单应性")
            homography.check_intrinsics(self.intrinsics)
            with self._homography_lock:
                self.homography = homography
            self._event("OK", "场地单应性已加载，车辆世界坐标可用")
        except Exception as error:
            with self._homography_lock:
                self.homography = None
            self._event(
                "WARN",
                "单应性未就绪，地图只显示 8×8 m 底图，"
                f"车辆坐标待现场标定：{error}",
            )

        if self.detector_factory is not None:
            try:
                self.detector = self.detector_factory()
            except Exception as error:
                self.detector = None
                self.detector_mode = "unavailable"
                self._event("WARN", f"检测器初始化失败，仅显示真实相机画面：{error}")
            else:
                self.detector_mode = (
                    str(getattr(self.detector, "detector_mode", "custom"))
                    if self.detector is not None
                    else "unavailable"
                )
        else:
            try:
                self.detector = VehicleOnlyDetector.from_config(
                    self.bundle.detector,
                    device=self.options.device,
                )
                self.detector_mode = self.detector.detector_mode
                device_name = getattr(
                    self.detector,
                    "device_name",
                    self.options.device,
                )
                self._event(
                    "OK",
                    f"车辆检测器已加载（仅识别车辆 · device={device_name}）",
                )
            except Exception as error:
                self.detector = None
                self.detector_mode = "unavailable"
                self._event(
                    "WARN",
                    f"检测器未就绪，仅显示真实相机画面：{error}",
                )

        try:
            self.tracker = Tracker(TrackerConfig.from_mapping(self.bundle.tracker))
            self.target_manager = TargetManager(
                self.bundle.kalman,
                map_width_m=self.bundle.map.width_m,
                map_height_m=self.bundle.map.height_m,
            )
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._opened and self.camera is not None:
            try:
                self.camera.close()
            except Exception:
                pass
        self._opened = False
        self._closed = True

    def _current_homography(self) -> Homography | None:
        with self._homography_lock:
            return self.homography

    def apply_homography(self, homography: Homography) -> None:
        """校验并热加载新的外参单应性。"""
        if self.intrinsics is None:
            raise HomographyError("相机内参无效，不能应用外参标定")
        homography.check_intrinsics(self.intrinsics)
        with self._homography_lock:
            self.homography = homography
        with self._world_lock:
            if self.target_manager is not None:
                self.target_manager.reset()

    def calibrate_homography(
        self,
        correspondences: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    ) -> tuple[Homography, Path]:
        """用控制台选取的四组点拟合、保存并热加载外参。"""
        if not self._opened or self.intrinsics is None:
            raise RuntimeError("相机尚未启动完成，无法进行外参标定")
        if not self.intrinsics.valid or self.intrinsics.image_size is None:
            raise HomographyError("相机内参无效，不能进行外参标定")
        if self._last_frame_size is None:
            raise RuntimeError("尚未收到相机画面，无法进行外参标定")
        if not self._last_frame_size_ok or self._last_frame_size != self.intrinsics.image_size:
            raise HomographyError(
                "当前相机帧尺寸与内参不一致，无法保证标定坐标系一致"
            )
        target_path = self.homography_path
        if target_path is None and self.bundle is not None:
            target_path = Path(self.bundle.root) / "config" / "homography.yaml"
        if target_path is None:
            raise RuntimeError("未确定 homography.yaml 保存路径")
        homography, mapping = build_field_four_point_homography(
            correspondences,
            geometry_id=str(self.intrinsics.geometry_id or ""),
            image_size=self.intrinsics.image_size,
            map_size=(
                float(self.bundle.map.width_m),
                float(self.bundle.map.height_m),
            ),
        )
        homography.check_intrinsics(self.intrinsics)
        write_yaml_atomic(target_path, mapping, backup=True)
        persisted = load_homography(target_path, require_valid=True)
        persisted.check_intrinsics(self.intrinsics)
        with self._homography_lock:
            self.homography = persisted
            self.homography_path = target_path
        with self._world_lock:
            if self.target_manager is not None:
                self.target_manager.reset()
        return persisted, target_path

    def _prepare_image(
        self,
        raw_image: np.ndarray,
    ) -> tuple[np.ndarray, list[tuple[str, str]], bool]:
        events: list[tuple[str, str]] = []
        image = raw_image
        if self.undistorter is None or self.intrinsics is None or self.intrinsics.image_size is None:
            return image, events, False
        expected = self.intrinsics.image_size
        actual = (int(image.shape[1]), int(image.shape[0]))
        if actual != expected:
            if not self._size_warning_emitted:
                events.append(
                    (
                        "WARN",
                        f"相机帧尺寸 {actual[0]}×{actual[1]} 与内参 "
                        f"{expected[0]}×{expected[1]} 不一致，跳过去畸变",
                    )
                )
                self._size_warning_emitted = True
            return image, events, False
        try:
            image = self.undistorter.apply(image)
        except Exception as error:
            if not self._undistort_warning_emitted:
                events.append(("WARN", f"去畸变处理失败，显示原始画面：{error}"))
                self._undistort_warning_emitted = True
            return raw_image, events, False
        return image, events, True

    def step(self) -> RadarFrame:
        if not self._opened or self.camera is None:
            raise RuntimeError("相机尚未打开")
        started = time.perf_counter()
        raw_image = self.camera.read(self._read_timeout_s)
        if not isinstance(raw_image, np.ndarray) or raw_image.ndim not in (2, 3):
            raise RuntimeError("相机返回了无效图像")
        timestamp_value = getattr(self.camera, "last_timestamp_s", None)
        timestamp_s = (
            float(timestamp_value)
            if timestamp_value is not None
            else time.monotonic()
        )
        if self._last_timestamp_s is not None and timestamp_s <= self._last_timestamp_s:
            timestamp_s = self._last_timestamp_s + 1e-6
        self._last_timestamp_s = timestamp_s
        frame_value = getattr(self.camera, "last_frame_id", None)
        frame_id = int(frame_value) if frame_value is not None else self._frame_count

        image, events, frame_size_ok = self._prepare_image(raw_image)
        self._last_frame_size = (int(image.shape[1]), int(image.shape[0]))
        self._last_frame_size_ok = bool(frame_size_ok and self.intrinsics is not None)
        detections: list[VehicleDetection] = []
        if self.detector is not None:
            try:
                detection_result = self.detector.detect(image)
                detections = list(getattr(detection_result, "vehicles", []) or [])
            except Exception as error:
                events.append(("WARN", f"检测器推理失败：{error}"))

        assert self.tracker is not None
        assert self.target_manager is not None
        tracker_result = self.tracker.update(timestamp_s, detections)

        measurements: list[WorldMeasurement] = []
        homography = self._current_homography()
        homography_usable = homography is not None and frame_size_ok
        if homography_usable:
            assert homography is not None
            offset = tuple(
                float(value)
                for value in self.bundle.system.localization.get(
                    "ground_point_offset_px", [0.0, 0.0]
                )
            )
            for matched in tracker_result.matched:
                detection = matched.detection
                try:
                    ground_uv = extract_ground_point(
                        detection.bbox_xyxy,
                        offset_px=offset,
                    )
                except GroundPointError as error:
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
                    xy_m = homography.project_image_to_world(ground_uv)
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
                in_field = homography.in_field(xy_m)
                measurements.append(
                    WorldMeasurement(
                        track_id=matched.track_id,
                        timestamp_s=timestamp_s,
                        ground_uv=ground_uv,
                        xy_m=xy_m,
                        valid=in_field,
                        reject_reason=None if in_field else "outside_field",
                    )
                )

        with self._world_lock:
            targets = self.target_manager.step(
                tracker_result.tracks,
                measurements,
                timestamp_s,
            )
            history_snapshot = self.target_manager.histories()
        annotated = self._renderer.render(
            image,
            tracker_result.tracks,
            targets,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._process_ms_ema = (
            elapsed_ms
            if self._process_ms_ema is None
            else 0.85 * self._process_ms_ema + 0.15 * elapsed_ms
        )
        located_count = sum(
            1 for target in targets if target.xy_m is not None
        )
        stats = {
            "frame_id": frame_id,
            "timestamp_s": timestamp_s,
            "source_fps": getattr(self.camera, "fps", None),
            "fps": float(self.camera_metadata.get("fps") or 0.0),
            "step_ms": self._process_ms_ema,
            "target_count": len(targets),
            "located_target_count": located_count,
            "width_m": float(self.bundle.map.width_m),
            "height_m": float(self.bundle.map.height_m),
            "grid_cells": list(self.bundle.map.grid_cells),
            "source": self.source_label,
            "source_mode": self.source_mode,
            "image_size": [int(image.shape[1]), int(image.shape[0])],
            "simulated": False,
            "intrinsics_valid": self.intrinsics is not None,
            "frame_size_ok": frame_size_ok,
            "homography_valid": homography_usable,
            "homography_method": (
                homography.calibration_method if homography_usable else None
            ),
            "geometry_id": (
                self.intrinsics.geometry_id
                if self.intrinsics is not None
                else None
            ),
            "detector_ready": self.detector is not None,
            "detector_mode": self.detector_mode,
            "calibration_status": (
                "内参有效 · H有效"
                if homography_usable
                else (
                    "内参有效 · 帧尺寸不匹配"
                    if self.intrinsics is not None and not frame_size_ok
                    else (
                        "内参有效 · H未标定"
                        if self.intrinsics is not None
                        else "内参未就绪"
                    )
                )
            ),
        }
        target_dicts = [self._target_to_dict(target) for target in targets]
        histories = {
            int(track_id): [
                (float(point[0]), float(point[1])) for point in points
            ]
            for track_id, points in history_snapshot.items()
        }
        events.extend(self._collect_events(tracker_result.tracks))
        self._frame_count += 1
        return RadarFrame(
            frame_id=frame_id,
            timestamp_s=timestamp_s,
            camera_image=annotated,
            targets=target_dicts,
            histories=histories,
            stats=stats,
            events=events,
            calibration_image=image,
        )

    @staticmethod
    def _target_to_dict(target: TargetState) -> dict[str, Any]:
        return {
            "track_id": target.track_id,
            "robot_id": target.robot_id,
            "bbox_xyxy": tuple(float(value) for value in target.bbox_xyxy),
            "xy_m": target.xy_m,
            "raw_xy_m": target.raw_xy_m,
            "velocity_mps": target.velocity_mps,
            "is_predicted": target.is_predicted,
            "lifecycle": target.lifecycle,
            "measurement_present": target.measurement_present,
            "measurement_accepted": target.measurement_accepted,
            "reject_reason": target.reject_reason,
            "timestamp_s": target.timestamp_s,
        }

    def _collect_events(self, tracks: tuple[TrackState, ...]) -> list[tuple[str, str]]:
        events: list[tuple[str, str]] = []
        current = {track.track_id: track for track in tracks}
        for track_id in sorted(current):
            track = current[track_id]
            previous = self._known_tracks.get(track_id)
            if previous is None:
                identity = track.robot_id or "识别中"
                events.append(
                    ("INFO", f"发现目标 T{track_id}（{identity}），开始跟踪")
                )
                continue
            if previous.lifecycle != track.lifecycle:
                if track.lifecycle == "confirmed":
                    identity = track.robot_id or "未知身份"
                    events.append(("OK", f"轨迹 T{track_id} 已确认（{identity}）"))
                elif track.lifecycle == "lost":
                    events.append(
                        ("WARN", f"目标 T{track_id} 丢失，切换为 Kalman 短时预测")
                    )
                elif track.lifecycle == "deleted":
                    events.append(("WARN", f"轨迹 T{track_id} 已删除"))
            if track.robot_id and track.robot_id != previous.robot_id:
                events.append(("OK", f"T{track_id} 身份识别为 {track.robot_id}"))
        for track_id in sorted(set(self._known_tracks) - set(current)):
            events.append(("WARN", f"目标 T{track_id} 已离开视图"))
        self._known_tracks = dict(current)
        return events


__all__ = ["LiveOptions", "RadarFrame", "RadarLiveEngine"]
