"""选点窗口内的异步真实车辆检测与跟踪预览。"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time

import numpy as np

from core.pipeline import BoundedLatestQueue
from core.types import TrackState, VehicleDetection
from detector import Detector
from tracking import MultiObjectTracker


@dataclass(frozen=True, slots=True)
class CapturedDetectionFrame:
    frame_id: int
    timestamp_s: float
    image_bgr: np.ndarray


@dataclass(frozen=True, slots=True)
class DetectionPreview:
    frame_id: int
    timestamp_s: float
    vehicles: tuple[VehicleDetection, ...]
    tracks: tuple[TrackState, ...]
    vehicle_for_track: dict[int, int]
    detection_fps: float | None
    processing_ms: float
    error: str | None = None


class LiveDetectionWorker:
    """只保留最新待检测帧，检测慢时不会阻塞实时相机画面。"""

    def __init__(
        self,
        *,
        detector: Detector,
        tracker: MultiObjectTracker,
        queue_size: int = 2,
    ) -> None:
        self.detector = detector
        self.tracker = tracker
        self._input: BoundedLatestQueue[CapturedDetectionFrame] = (
            BoundedLatestQueue(queue_size)
        )
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: DetectionPreview | None = None
        self._thread = threading.Thread(
            target=self._loop,
            name="miniradar-selector-detection",
            daemon=True,
        )
        self._last_started: float | None = None
        self._fps: float | None = None
        self._error: str | None = None

    def start(self) -> None:
        if self._thread.is_alive():
            return
        self._thread.start()

    def submit(
        self,
        *,
        frame_id: int,
        timestamp_s: float,
        image_bgr: np.ndarray,
    ) -> None:
        if self._stop.is_set():
            return
        self._input.put_latest(
            CapturedDetectionFrame(
                frame_id=frame_id,
                timestamp_s=timestamp_s,
                image_bgr=image_bgr,
            )
        )

    def latest(self) -> DetectionPreview | None:
        with self._lock:
            return self._latest

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                captured = self._input.get_latest(0.1)
                if captured is None:
                    if self._input.closed:
                        break
                    continue
                started = time.perf_counter()
                now = time.monotonic()
                if self._last_started is not None and now > self._last_started:
                    instant = 1.0 / (now - self._last_started)
                    self._fps = (
                        instant
                        if self._fps is None
                        else self._fps * 0.8 + instant * 0.2
                    )
                self._last_started = now
                existing_ids = sorted(self.tracker.targets.targets)
                vehicles = self.detector.detect(captured.image_bgr)
                tracks = self.tracker.update(
                    vehicles,
                    timestamp_s=captured.timestamp_s,
                    frame_id=captured.frame_id,
                )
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
                preview = DetectionPreview(
                    frame_id=captured.frame_id,
                    timestamp_s=captured.timestamp_s,
                    vehicles=tuple(vehicles),
                    tracks=tuple(tracks),
                    vehicle_for_track=vehicle_for_track,
                    detection_fps=self._fps,
                    processing_ms=(time.perf_counter() - started) * 1000.0,
                )
                with self._lock:
                    self._latest = preview
        except BaseException as error:
            self._error = str(error)
            with self._lock:
                if self._latest is not None:
                    latest = self._latest
                    self._latest = DetectionPreview(
                        frame_id=latest.frame_id,
                        timestamp_s=latest.timestamp_s,
                        vehicles=latest.vehicles,
                        tracks=latest.tracks,
                        vehicle_for_track=latest.vehicle_for_track,
                        detection_fps=latest.detection_fps,
                        processing_ms=latest.processing_ms,
                        error=self._error,
                    )
                else:
                    self._latest = DetectionPreview(
                        frame_id=0,
                        timestamp_s=0.0,
                        vehicles=(),
                        tracks=(),
                        vehicle_for_track={},
                        detection_fps=None,
                        processing_ms=0.0,
                        error=self._error,
                    )
        finally:
            self._input.close()

    def close(self) -> None:
        self._stop.set()
        self._input.close()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)
