from __future__ import annotations

import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def test_run_sh_works_from_another_working_directory(tmp_path: Path) -> None:
    command = [
        str(ROOT / "run.sh"),
        "--source",
        "synthetic",
        "--headless",
        "--frames",
        "3",
        "--no-record",
        "--json",
    ]
    completed = subprocess.run(
        command,
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["schema"] == "miniradar.pipeline_summary.v1"
    assert report["frame_count"] == 3
    assert report["simulated_input"] is True
    assert report["algorithm_results_available"] is False


def test_headless_full_pipeline_records_and_evaluates(tmp_path: Path) -> None:
    trace = tmp_path / "full.jsonl"
    completed = subprocess.run(
        [
            str(ROOT / "run.sh"),
            "--source",
            "synthetic",
            "--headless",
            "--full-pipeline",
            "--frames",
            "12",
            "--record-output",
            str(trace),
            "--json",
        ],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["full_pipeline"] is True
    assert report["frames"] == 12
    assert report["targets"] == 2
    assert trace.is_file()
    metrics = report["evaluation"]
    assert metrics["absolute_position_metrics_available"] is True
    assert metrics["position_rmse_m"] < 0.05
    assert metrics["id_switches"] == 0
