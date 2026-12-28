"""解析式模拟检测器，与真实 YOLOv5 权重和推理路径完全隔离。

本模块不会读取模型权重或执行神经网络；它直接使用
``config/synthetic.yaml`` 中的已知运动目标和 ``SyntheticCamera`` 同一套投影
公式生成车辆/装甲板框。所有输出必须显式视为模拟真值，而非真实识别。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from camera.synthetic import SyntheticCamera, SyntheticVehicle
from core.config import SyntheticConfig, load_synthetic_config
from core.types import ArmorDetection, VehicleDetection


class SyntheticDetector:
    """根据模拟目标轨迹生成可复现检测结果。"""

    simulated = True
    model_format = "analytic_ground_truth"
    weights = None
    model_paths: tuple[Path, ...] = ()

    def __init__(self, config: SyntheticConfig) -> None:
        if config.simulated is not True or config.detection.simulated is not True:
            raise ValueError("SyntheticDetector 只接受 simulated=true 的独立模拟配置")
        self.config = config
        self.confidence = float(config.detection.confidence_threshold)
        self.image_size = (config.camera.width, config.camera.height)
        self._camera = SyntheticCamera(
            width=config.camera.width,
            height=config.camera.height,
            fps=config.camera.fps,
            seed=config.camera.seed,
            vehicles=[
                SyntheticVehicle(
                    ground_truth_id=target.ground_truth_id,
                    robot_id=target.robot_id,
                    start_xy_m=target.start_xy_m,
                    velocity_mps=target.velocity_mps,
                )
                for target in config.detection.targets
            ],
        )
        self._next_frame_id = 0

    @classmethod
    def from_config(
        cls,
        config: str | Path | SyntheticConfig = "config/synthetic.yaml",
    ) -> SyntheticDetector:
        resolved = (
            config
            if isinstance(config, SyntheticConfig)
            else load_synthetic_config(config)
        )
        return cls(resolved)

    def reset(self) -> None:
        self._next_frame_id = 0

    def detect(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_id: int | None = None,
    ) -> list[VehicleDetection]:
        if (
            not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.dtype != np.uint8
            or frame_bgr.ndim != 3
            or frame_bgr.shape[2] != 3
        ):
            raise ValueError("模拟检测输入必须是 H×W×3 的 BGR uint8 数组")
        actual_size = (int(frame_bgr.shape[1]), int(frame_bgr.shape[0]))
        if actual_size != self.image_size:
            raise ValueError(
                f"模拟帧尺寸 {actual_size[0]}×{actual_size[1]} 与配置 "
                f"{self.image_size[0]}×{self.image_size[1]} 不一致"
            )
        if frame_id is None:
            resolved_frame_id = self._next_frame_id
        else:
            if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 0:
                raise ValueError("frame_id 必须是非负整数")
            resolved_frame_id = frame_id
        self._next_frame_id = resolved_frame_id + 1

        detections: list[VehicleDetection] = []
        for target in self._camera.ground_truth_boxes(resolved_frame_id):
            x1, y1, x2, y2 = target.bbox_xyxy
            width = x2 - x1
            height = y2 - y1
            armor_width = max(4.0, width * 0.36)
            armor_height = max(3.0, height * 0.34)
            center_x = (x1 + x2) / 2.0
            center_y = y1 + height * 0.44
            ax1 = max(x1, center_x - armor_width / 2.0)
            ay1 = max(y1, center_y - armor_height / 2.0)
            ax2 = min(x2, center_x + armor_width / 2.0)
            ay2 = min(y2, center_y + armor_height / 2.0)
            armor_candidates: list[ArmorDetection] = []
            if ax2 > ax1 and ay2 > ay1:
                armor_candidates.append(
                    ArmorDetection(
                        bbox_xyxy=(ax1, ay1, ax2, ay2),
                        robot_id=target.robot_id,
                        confidence=self.confidence,
                    )
                )
            detections.append(
                VehicleDetection(
                    bbox_xyxy=target.bbox_xyxy,
                    confidence=self.confidence,
                    armor_candidates=armor_candidates,
                )
            )
        return detections

    def draw(
        self,
        image: np.ndarray,
        result: list[VehicleDetection] | None = None,
    ) -> np.ndarray:
        output = image.copy()
        cv2.putText(
            output,
            "SIMULATED DETECTIONS - NOT REAL INFERENCE",
            (18, max(84, output.shape[0] - 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (40, 210, 250),
            1,
            cv2.LINE_AA,
        )
        if not result:
            return output
        for index, vehicle in enumerate(result):
            x1, y1, x2, y2 = (int(round(value)) for value in vehicle.bbox_xyxy)
            cv2.rectangle(output, (x1, y1), (x2, y2), (60, 230, 90), 2)
            cv2.putText(
                output,
                f"sim vehicle#{index}",
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (60, 230, 90),
                1,
                cv2.LINE_AA,
            )
            for armor in vehicle.armor_candidates:
                ax1, ay1, ax2, ay2 = (
                    int(round(value)) for value in armor.bbox_xyxy
                )
                cv2.rectangle(output, (ax1, ay1), (ax2, ay2), (40, 80, 240), 2)
                cv2.putText(
                    output,
                    f"sim {armor.robot_id}",
                    (ax1, max(16, ay1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (40, 80, 240),
                    1,
                    cv2.LINE_AA,
                )
        return output
