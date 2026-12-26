from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


_UI_TEST_SCRIPT = r"""
import json
import os
from pathlib import Path
import sys
import time

import ui.radar_window as radar_window
from PyQt5 import QtCore, QtTest, QtWidgets

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)

import numpy as np
import yaml
from ui.live_engine import LiveOptions, RadarLiveEngine

class FakeCamera:
    def __init__(self):
        self.is_open = False
        self.closed = False
        self.reads = 0
        self.last_frame_id = None
        self.last_timestamp_s = None
        self.fps = 30.0
        self.loop = False

    def open(self):
        self.is_open = True

    def read(self, timeout_s=1.0):
        if not self.is_open:
            raise RuntimeError("camera not open")
        time.sleep(0.01)
        self.last_frame_id = self.reads
        self.last_timestamp_s = self.reads / 100.0
        self.reads += 1
        return np.zeros((1024, 1280, 3), dtype=np.uint8)

    def close(self):
        self.is_open = False
        self.closed = True

    def get_metadata(self):
        return {
            "camera_mode": "mindvision",
            "device": {
                "friendly_name": "Fake MindVision Camera",
                "serial": "048170110020",
            },
            "output_format": "BGR8",
            "image_size": [1280, 1024],
            "fps": 30.0,
        }

homography_target = Path(os.environ["RADAR_TEST_TMP"]) / "homography.yaml"

def engine_factory():
    return RadarLiveEngine(
        LiveOptions(
            source="mindvision",
            homography_path=homography_target,
        ),
        camera_factory=lambda: FakeCamera(),
        detector_factory=lambda: None,
    )

radar_window.RESULTS_DIR = Path(os.environ["RADAR_TEST_TMP"])
window = radar_window.RadarMainWindow(engine_factory=engine_factory)
window.show()
window.start_camera()

deadline = time.perf_counter() + 2.5
while time.perf_counter() < deadline:
    app.processEvents()
    if (
        window.camera_widget._pixmap is not None
        and window.log_view.document().blockCount() >= 3
    ):
        break
    time.sleep(0.01)

log_text = window.log_view.toPlainText()
result = {
    "state_running": window._state,
    "has_camera": window.camera_widget._pixmap is not None,
    "map_loaded": window.map_widget._map_pixmap is not None,
    "map_filename": window.map_widget._map_image_path.name,
    "camera_connected_log": "真实相机已连接" in log_text,
    "homography_warning_log": "单应性未就绪" in log_text,
    "log_blocks": window.log_view.document().blockCount(),
}

window.toggle_pause()
app.processEvents()
result["paused_state"] = window._state
result["paused_button"] = window.btn_pause.text()
window.toggle_pause()
app.processEvents()
result["resumed_state"] = window._state

def click_calibration_point(canvas, point):
    widget_point = canvas.image_to_widget(point).toPoint()
    QtTest.QTest.mouseClick(
        canvas,
        QtCore.Qt.LeftButton,
        pos=widget_point,
    )
    app.processEvents()

result["calibrate_button_enabled"] = window.btn_calibrate.isEnabled()
window.start_extrinsic_calibration()
app.processEvents()
dialog = window._calibration_dialog
result["calibration_dialog_opened"] = dialog is not None
result["calibration_worker_paused"] = (
    window._worker is not None
    and not window._worker._resume_event.is_set()
)

image_points = [
    (100.0, 100.0),
    (1180.0, 100.0),
    (1180.0, 920.0),
    (100.0, 920.0),
]
world_points = [
    (0.5, 0.5),
    (7.5, 0.5),
    (7.5, 7.5),
    (0.5, 7.5),
]
map_width_px, map_height_px = dialog.map_canvas._image_size

click_calibration_point(dialog.camera_canvas, image_points[0])
map_point = (
    world_points[0][0] / 8.0 * (map_width_px - 1),
    (1.0 - world_points[0][1] / 8.0) * (map_height_px - 1),
)
click_calibration_point(dialog.map_canvas, map_point)
result["calibration_pairs_after_first"] = len(dialog._pairs)
result["calibration_save_disabled_before_four"] = not dialog.btn_save.isEnabled()
QtTest.QTest.mouseClick(dialog.btn_undo, QtCore.Qt.LeftButton)
app.processEvents()
result["calibration_pairs_after_undo"] = len(dialog._pairs)

for image_point, world_point in zip(image_points, world_points):
    click_calibration_point(dialog.camera_canvas, image_point)
    map_point = (
        world_point[0] / 8.0 * (map_width_px - 1),
        (1.0 - world_point[1] / 8.0) * (map_height_px - 1),
    )
    click_calibration_point(dialog.map_canvas, map_point)
result["calibration_pair_count"] = len(dialog._pairs)
result["calibration_save_enabled_after_four"] = dialog.btn_save.isEnabled()
result["calibration_fit_ready"] = dialog._preview_homography is not None
QtTest.QTest.mouseClick(dialog.btn_save, QtCore.Qt.LeftButton)
app.processEvents()
result["calibration_dialog_closed"] = window._calibration_dialog is None

deadline = time.perf_counter() + 2.0
while time.perf_counter() < deadline:
    app.processEvents()
    if window._latest_calibration_stats.get("homography_valid"):
        break
    time.sleep(0.01)
result["calibration_live"] = bool(
    window._latest_calibration_stats.get("homography_valid")
)
result["calibration_live_method"] = window._latest_calibration_stats.get(
    "homography_method"
)
result["calibration_file_saved"] = homography_target.is_file()
if homography_target.is_file():
    saved_homography = yaml.safe_load(
        homography_target.read_text(encoding="utf-8")
    )
    result["calibration_valid"] = saved_homography.get("valid")
    result["calibration_method"] = saved_homography.get("calibration_method")
    result["calibration_correspondences"] = len(
        saved_homography.get("correspondences", [])
    )
calibration_log_text = window.log_view.toPlainText()
result["calibration_saved_log"] = (
    "四点外参标定已保存并热加载" in calibration_log_text
)

window.save_screenshot()
window.save_log()
app.processEvents()
result["screenshots"] = len(list(Path(os.environ["RADAR_TEST_TMP"]).glob("radar_ui_*.png")))
result["logs"] = len(list(Path(os.environ["RADAR_TEST_TMP"]).glob("radar_log_*.txt")))

window.stop_camera()
app.processEvents()
result["stopped_state"] = window._state
result["worker_after_stop"] = window._worker is None

window.reset_camera()
app.processEvents()
result["idle_state"] = window._state
result["targets_after_reset"] = len(window.map_widget._targets)

window.close()
app.processEvents()
print(json.dumps(result))
"""


class RadarUiPyQtTests(unittest.TestCase):
    def test_window_start_pause_resume_stop_and_export_in_subprocess(self) -> None:
        if importlib.util.find_spec("PyQt5") is None:
            self.skipTest("当前环境未安装 PyQt5")
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ)
            env["QT_QPA_PLATFORM"] = "offscreen"
            env["XDG_RUNTIME_DIR"] = directory
            env["RADAR_TEST_TMP"] = directory
            env["MPLCONFIGDIR"] = directory
            project_root = Path(__file__).resolve().parents[1]
            env["PYTHONPATH"] = (
                str(project_root)
                + os.pathsep
                + env.get("PYTHONPATH", "")
            ).rstrip(os.pathsep)
            completed = subprocess.run(
                [sys.executable, "-c", _UI_TEST_SCRIPT],
                cwd=project_root,
                env=env,
                text=True,
                capture_output=True,
                timeout=20,
            )
            self.assertEqual(
                completed.returncode,
                0,
                msg=f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}",
            )
            output_line = next(
                line
                for line in reversed(completed.stdout.splitlines())
                if line.startswith("{")
            )
            result = json.loads(output_line)
            self.assertEqual(result["state_running"], "running")
            self.assertTrue(result["has_camera"])
            self.assertTrue(result["map_loaded"])
            self.assertEqual(result["map_filename"], "field.png")
            self.assertTrue(result["camera_connected_log"])
            self.assertTrue(result["homography_warning_log"])
            self.assertGreater(result["log_blocks"], 2)
            self.assertEqual(result["paused_state"], "paused")
            self.assertEqual(result["paused_button"], "继续")
            self.assertEqual(result["resumed_state"], "running")
            self.assertTrue(result["calibrate_button_enabled"])
            self.assertTrue(result["calibration_dialog_opened"])
            self.assertTrue(result["calibration_worker_paused"])
            self.assertEqual(result["calibration_pairs_after_first"], 1)
            self.assertTrue(result["calibration_save_disabled_before_four"])
            self.assertEqual(result["calibration_pairs_after_undo"], 0)
            self.assertEqual(result["calibration_pair_count"], 4)
            self.assertTrue(result["calibration_save_enabled_after_four"])
            self.assertTrue(result["calibration_fit_ready"])
            self.assertTrue(result["calibration_dialog_closed"])
            self.assertTrue(result["calibration_live"])
            self.assertEqual(result["calibration_live_method"], "field_four_point")
            self.assertTrue(result["calibration_file_saved"])
            self.assertTrue(result["calibration_valid"])
            self.assertEqual(result["calibration_method"], "field_four_point")
            self.assertEqual(result["calibration_correspondences"], 4)
            self.assertTrue(result["calibration_saved_log"])
            self.assertGreaterEqual(result["screenshots"], 1)
            self.assertGreaterEqual(result["logs"], 1)
            self.assertEqual(result["stopped_state"], "stopped")
            self.assertTrue(result["worker_after_stop"])
            self.assertEqual(result["idle_state"], "idle")
            self.assertEqual(result["targets_after_reset"], 0)


if __name__ == "__main__":
    unittest.main()
