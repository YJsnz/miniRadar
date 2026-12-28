from __future__ import annotations

import pytest

from core.config import PROJECT_ROOT, load_detector_config
from detector.yolov5 import _resolve_device


def test_detector_auto_device_prefers_cuda_when_available() -> None:
    torch = pytest.importorskip("torch")
    config = load_detector_config()
    assert config.device == "auto"
    resolved = _resolve_device("auto")
    if torch.cuda.is_available():
        assert resolved.type == "cuda"
        assert resolved.index == 0
    else:
        assert resolved.type == "cpu"
        with pytest.raises(ValueError, match="CUDA"):
            _resolve_device("cuda:0")


def test_gpu_requirements_target_blackwell_cuda_12_8() -> None:
    requirements = (PROJECT_ROOT / "requirements-gpu.txt").read_text(
        encoding="utf-8"
    )
    assert "https://download.pytorch.org/whl/cu128" in requirements
    assert "torch==2.7.1+cu128" in requirements
    assert "torchvision==0.22.1+cu128" in requirements
    assert (PROJECT_ROOT / "install_gpu_env.sh").is_file()
