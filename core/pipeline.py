"""阶段 A 基础流水线：采集、封包、校验与确定性记录。

当前只验证基础设施链路，不生成虚假的检测、跟踪或定位结果。后续阶段可在
``FramePacket`` 之后接入真实算法；记录中的 ``algorithm_stage`` 明确标识这一点。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable, Generic, TypeVar

import numpy as np

from camera.base import Camera

from .types import FramePacket


class PipelineError(RuntimeError):
    """输入、时间顺序或图像几何不满足流水线约束。"""


_T = TypeVar("_T")


class BoundedLatestQueue(Generic[_T]):
    """有界最新项队列：满时淘汰最旧项，读取时一次跳到最新项。

    该队列用于把相机/推理线程与 GUI 刷新线程解耦。GUI 较慢时只丢弃过时显示
    快照，不会反向阻塞推理，也不会累积无限延迟。
    """

    def __init__(self, maxsize: int = 2) -> None:
        if isinstance(maxsize, bool) or not isinstance(maxsize, int) or maxsize < 1:
            raise ValueError("maxsize 必须是正整数")
        self.maxsize = maxsize
        self._items: deque[_T] = deque()
        self._condition = threading.Condition()
        self._closed = False
        self._dropped = 0

    @property
    def dropped_count(self) -> int:
        with self._condition:
            return self._dropped

    @property
    def size(self) -> int:
        with self._condition:
            return len(self._items)

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    def put_latest(self, item: _T) -> int:
        """放入最新项；返回本次因容量或旧项淘汰的数量。"""

        with self._condition:
            if self._closed:
                raise RuntimeError("BoundedLatestQueue 已关闭")
            dropped = 0
            while len(self._items) >= self.maxsize:
                self._items.popleft()
                self._dropped += 1
                dropped += 1
            self._items.append(item)
            self._condition.notify()
            return dropped

    put = put_latest

    def get_latest(self, timeout: float | None = None) -> _T | None:
        """等待并返回最新项；中间未消费项会被计为丢弃。超时/关闭返回 None。"""

        if (
            timeout is not None
            and (
                isinstance(timeout, bool)
                or not isinstance(timeout, (int, float))
                or timeout < 0
            )
        ):
            raise ValueError("timeout 必须是非负数值或 None")
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        with self._condition:
            while not self._items and not self._closed:
                if deadline is None:
                    self._condition.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._condition.wait(remaining)
            if not self._items:
                return None
            discarded = len(self._items) - 1
            if discarded > 0:
                self._dropped += discarded
            item = self._items[-1]
            self._items.clear()
            return item

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


LatestFrameQueue = BoundedLatestQueue


@dataclass(frozen=True, slots=True)
class FrameRecord:
    """不含像素本身的逐帧可复现记录。"""

    frame_id: int
    timestamp_s: float
    source_id: str
    geometry_id: str
    image_size: tuple[int, int]
    image_sha256: str
    simulated_input: bool
    algorithm_stage: str = "foundation_only"

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "timestamp_s": self.timestamp_s,
            "source_id": self.source_id,
            "geometry_id": self.geometry_id,
            "image_size": list(self.image_size),
            "image_sha256": self.image_sha256,
            "simulated_input": self.simulated_input,
            "algorithm_stage": self.algorithm_stage,
            "algorithm_results_available": False,
        }


@dataclass(frozen=True, slots=True)
class PipelineSummary:
    """一次有限长度运行的确定性摘要；不包含处理墙钟耗时。"""

    source_id: str
    simulated_input: bool
    frame_count: int
    first_frame_id: int
    last_frame_id: int
    first_timestamp_s: float
    last_timestamp_s: float
    image_size: tuple[int, int]
    geometry_id: str
    recorded: bool
    algorithm_stage: str = "foundation_only"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "miniradar.pipeline_summary.v1",
            "source_id": self.source_id,
            "simulated_input": self.simulated_input,
            "frame_count": self.frame_count,
            "first_frame_id": self.first_frame_id,
            "last_frame_id": self.last_frame_id,
            "first_timestamp_s": self.first_timestamp_s,
            "last_timestamp_s": self.last_timestamp_s,
            "image_size": list(self.image_size),
            "geometry_id": self.geometry_id,
            "recorded": self.recorded,
            "algorithm_stage": self.algorithm_stage,
            "algorithm_results_available": False,
        }


def _image_sha256(image: np.ndarray) -> str:
    height, width, channels = image.shape
    digest = hashlib.sha256()
    digest.update(f"{width}x{height}x{channels}:uint8:bgr:".encode("ascii"))
    digest.update(np.ascontiguousarray(image).tobytes())
    return digest.hexdigest()


class FoundationPipeline:
    """仅履行数据封包与基础设施验收的同步流水线。"""

    def __init__(
        self,
        *,
        source_id: str,
        geometry_id: str,
        simulated_input: bool,
        expected_image_size: tuple[int, int] | None = None,
    ) -> None:
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("source_id 不能为空")
        if not isinstance(geometry_id, str) or not geometry_id.strip():
            raise ValueError("geometry_id 不能为空")
        if expected_image_size is not None and (
            len(expected_image_size) != 2
            or expected_image_size[0] <= 0
            or expected_image_size[1] <= 0
        ):
            raise ValueError("expected_image_size 必须是正整数二元组")
        self.source_id = source_id.strip()
        self.geometry_id = geometry_id.strip()
        self.simulated_input = bool(simulated_input)
        self.expected_image_size = expected_image_size
        self._last_frame_id: int | None = None
        self._last_timestamp_s: float | None = None

    def reset(self) -> None:
        self._last_frame_id = None
        self._last_timestamp_s = None

    def build_packet(
        self, image: np.ndarray, *, frame_id: int, timestamp_s: float
    ) -> FramePacket:
        return FramePacket(
            frame_id=frame_id,
            timestamp_s=timestamp_s,
            image=image,
            source_id=self.source_id,
            geometry_id=self.geometry_id,
        )

    def process_frame(self, packet: FramePacket) -> FrameRecord:
        """校验帧并生成原始帧记录；不执行任何伪装为真值识别的算法。"""

        if not isinstance(packet, FramePacket):
            raise TypeError("packet 必须是 FramePacket")
        if packet.source_id != self.source_id:
            raise PipelineError(
                f"FramePacket.source_id={packet.source_id!r} 与流水线 "
                f"{self.source_id!r} 不一致"
            )
        if packet.geometry_id != self.geometry_id:
            raise PipelineError(
                "FramePacket.geometry_id 与当前流水线几何档案不一致"
            )
        if (
            self.expected_image_size is not None
            and packet.image_size != self.expected_image_size
        ):
            raise PipelineError(
                f"帧尺寸 {packet.image_size} 与几何配置 "
                f"{self.expected_image_size} 不一致"
            )
        if (
            self._last_frame_id is not None
            and packet.frame_id <= self._last_frame_id
        ):
            raise PipelineError(
                f"frame_id 必须严格递增：{packet.frame_id} <= {self._last_frame_id}"
            )
        if (
            self._last_timestamp_s is not None
            and packet.timestamp_s <= self._last_timestamp_s
        ):
            raise PipelineError(
                "timestamp_s 必须严格递增："
                f"{packet.timestamp_s} <= {self._last_timestamp_s}"
            )

        self._last_frame_id = packet.frame_id
        self._last_timestamp_s = packet.timestamp_s
        return FrameRecord(
            frame_id=packet.frame_id,
            timestamp_s=packet.timestamp_s,
            source_id=packet.source_id,
            geometry_id=packet.geometry_id,
            image_size=packet.image_size,
            image_sha256=_image_sha256(packet.image),
            simulated_input=self.simulated_input,
        )

    def run(
        self,
        camera: Camera,
        *,
        frame_count: int,
        fps: float,
        deterministic_timestamps: bool,
        record_path: str | Path | None = None,
        on_frame: Callable[[FrameRecord], None] | None = None,
    ) -> PipelineSummary:
        """打开相机、处理有限帧数并可靠关闭输入资源。"""

        if isinstance(frame_count, bool) or not isinstance(frame_count, int):
            raise ValueError("frame_count 必须是整数")
        if frame_count <= 0:
            raise ValueError("基础流水线的 frame_count 必须大于 0")
        if (
            isinstance(fps, bool)
            or not isinstance(fps, (int, float))
            or not math.isfinite(float(fps))
            or fps <= 0
        ):
            raise ValueError("fps 必须是有限正数")
        if not isinstance(camera, Camera):
            raise TypeError("camera 必须实现 camera.base.Camera")
        if deterministic_timestamps and not self.simulated_input:
            raise ValueError("只能对显式模拟输入启用确定性时间戳")

        target: Path | None = None
        stream: Any = None
        temporary_path: Path | None = None
        opened = False
        first_frame_id: int | None = None
        last_frame_id: int | None = None
        first_timestamp: float | None = None
        last_timestamp: float | None = None
        image_size: tuple[int, int] | None = None
        records = 0
        self.reset()

        try:
            camera.open()
            opened = True
            metadata = camera.get_metadata()
            camera_geometry_id = metadata.get("geometry_id")
            if (
                camera_geometry_id is not None
                and str(camera_geometry_id) != self.geometry_id
            ):
                raise PipelineError(
                    "相机 metadata.geometry_id 与流水线配置不一致："
                    f"{camera_geometry_id} != {self.geometry_id}"
                )
            metadata_size = metadata.get("image_size")
            if metadata_size is not None and self.expected_image_size is not None:
                try:
                    if not isinstance(metadata_size, (list, tuple)) or len(metadata_size) != 2:
                        raise ValueError
                    parsed_size = (int(metadata_size[0]), int(metadata_size[1]))
                except (TypeError, ValueError) as error:
                    raise PipelineError(
                        f"相机返回了无效的 image_size：{metadata_size!r}"
                    ) from error
                if parsed_size != self.expected_image_size:
                    raise PipelineError(
                        f"相机图像尺寸 {parsed_size} 与几何配置 "
                        f"{self.expected_image_size} 不一致"
                    )

            if record_path is not None:
                target = Path(record_path).expanduser().resolve()
                target.parent.mkdir(parents=True, exist_ok=True)
                descriptor, temporary_name = tempfile.mkstemp(
                    prefix=f".{target.name}.",
                    suffix=".tmp",
                    dir=target.parent,
                )
                temporary_path = Path(temporary_name)
                stream = os.fdopen(descriptor, "w", encoding="utf-8", newline="\n")

            started = time.monotonic()
            previous_generated_timestamp = -1.0
            for index in range(frame_count):
                image = camera.read(timeout_s=1.0)
                if deterministic_timestamps:
                    timestamp_s = index / float(fps)
                else:
                    timestamp_s = time.monotonic() - started
                    if timestamp_s <= previous_generated_timestamp:
                        timestamp_s = math.nextafter(
                            previous_generated_timestamp, math.inf
                        )
                    previous_generated_timestamp = timestamp_s

                packet = self.build_packet(
                    image, frame_id=index, timestamp_s=timestamp_s
                )
                record = self.process_frame(packet)
                if stream is not None:
                    payload = json.dumps(
                        record.to_dict(),
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    stream.write(payload + "\n")
                if on_frame is not None:
                    on_frame(record)
                if first_frame_id is None:
                    first_frame_id = record.frame_id
                    first_timestamp = record.timestamp_s
                    image_size = record.image_size
                last_frame_id = record.frame_id
                last_timestamp = record.timestamp_s
                records += 1

            if stream is not None:
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                stream = None
                assert target is not None and temporary_path is not None
                os.replace(temporary_path, target)
                temporary_path = None
        except Exception:
            if stream is not None:
                stream.close()
                stream = None
            if temporary_path is not None:
                try:
                    temporary_path.unlink()
                except FileNotFoundError:
                    pass
            raise
        finally:
            if opened:
                camera.close()

        if (
            first_frame_id is None
            or last_frame_id is None
            or first_timestamp is None
            or last_timestamp is None
            or image_size is None
        ):
            raise PipelineError("流水线没有产生任何有效帧")
        return PipelineSummary(
            source_id=self.source_id,
            simulated_input=self.simulated_input,
            frame_count=records,
            first_frame_id=first_frame_id,
            last_frame_id=last_frame_id,
            first_timestamp_s=first_timestamp,
            last_timestamp_s=last_timestamp,
            image_size=image_size,
            geometry_id=self.geometry_id,
            recorded=target is not None,
        )
