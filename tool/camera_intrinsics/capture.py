"""使用 MindVision SDK 采集原始棋盘格图片。"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import cv2

from camera import MindVisionCamera
from tool.camera_intrinsics.chessboard import detect_corners
from tool.camera_intrinsics.gui import draw_board_preview


def capture_session(
    output_dir: str | Path,
    columns: int,
    rows: int,
    square_size_mm: float,
    serial: str | None = None,
    exposure_us: int = 11000,
    max_samples: int = 40,
    lens: str = "",
    focus: str = "",
) -> Path:
    target = Path(output_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    manifest_path = target / "camera_metadata.json"
    accepted = 0
    camera = MindVisionCamera(exposure_us, serial, require_single=True)
    try:
        camera.open()
        metadata = camera.get_metadata()
        metadata.update({
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "board_inner_corners": [columns, rows],
            "square_size_mm": square_size_mm,
            "lens": lens,
            "focus": focus,
        })
        while accepted < max_samples:
            frame = camera.read()
            corners = detect_corners(frame, columns, rows)
            cv2.imshow("MiniRadar Intrinsics Capture", draw_board_preview(frame, corners, columns, rows))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                if corners is None:
                    print("当前未检测到完整棋盘格，不保存这帧。")
                    continue
                accepted += 1
                filename = target / f"view_{accepted:04d}.png"
                if not cv2.imwrite(str(filename), frame):
                    raise OSError(f"写入图片失败：{filename}")
                print(f"已保存 {filename.name}（{accepted}/{max_samples}）")
            time.sleep(0.001)
        manifest_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        camera.close()
        cv2.destroyAllWindows()
    print(f"采集结束：{accepted} 张图片；建议 20 张以上并覆盖画面边缘与不同倾角。")
    return target
