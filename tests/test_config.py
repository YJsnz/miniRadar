from __future__ import annotations

from pathlib import Path
import dataclasses

import pytest

from core.config import (
    ConfigError,
    PROJECT_ROOT,
    compute_intrinsics_geometry_id,
    load_application_config,
    load_system_config,
    load_synthetic_config,
    load_yaml,
    resolve_path,
    validate_geometry_consistency,
)


def test_real_templates_load_and_calibration_stays_unconfirmed() -> None:
    app = load_application_config()

    assert app.system.source == "synthetic"
    assert app.intrinsics.valid is False
    assert app.homography.valid is False
    assert app.intrinsics.geometry_id is None
    # 工作区可能已保存真实相机选点拟合的原始像素 H；它不能伪装成已确认标定。
    assert app.homography.simulated is False
    if app.homography.H is None:
        assert app.homography.geometry_id is None
    else:
        assert app.homography.geometry_id is not None
        assert app.homography.image_size is not None
        assert app.homography.validation_confirmed is False
    assert app.map.image == PROJECT_ROOT / "assets/maps/field.png"
    assert app.map.origin == "bottom_left"
    assert app.detector.vehicle.weights.is_absolute()
    assert app.detector.armor.weights.is_absolute()
    assert app.tracker.min_hits == 3
    assert app.kalman.world.gate_mahalanobis_sq == pytest.approx(9.21)


def test_synthetic_profiles_are_explicit_and_geometry_consistent() -> None:
    synthetic = load_synthetic_config()

    assert synthetic.simulated is True
    assert synthetic.intrinsics.valid is True
    assert synthetic.intrinsics.simulated is True
    assert synthetic.homography.valid is True
    assert synthetic.homography.simulated is True
    assert synthetic.detection.simulated is True
    assert synthetic.intrinsics.geometry_id == synthetic.homography.geometry_id
    assert synthetic.intrinsics.geometry_id == compute_intrinsics_geometry_id(
        synthetic.intrinsics
    )
    validate_geometry_consistency(
        synthetic.intrinsics,
        synthetic.homography,
        expected_image_size=(1280, 720),
    )

    mismatched = dataclasses.replace(
        synthetic.homography, geometry_id="different-geometry"
    )
    with pytest.raises(ConfigError, match="geometry_id 不一致"):
        validate_geometry_consistency(synthetic.intrinsics, mismatched)
    with pytest.raises(ConfigError, match="当前图像尺寸"):
        validate_geometry_consistency(
            synthetic.intrinsics,
            synthetic.homography,
            expected_image_size=(640, 480),
        )


def test_relative_paths_resolve_against_project_root(tmp_path: Path) -> None:
    resolved = resolve_path("config/system.yaml", tmp_path)
    assert resolved == (tmp_path / "config/system.yaml").resolve()
    assert resolve_path("/tmp/a", tmp_path) == Path("/tmp/a").resolve()


def test_safe_yaml_rejects_duplicate_keys_and_python_tags(tmp_path: Path) -> None:
    duplicate = tmp_path / "duplicate.yaml"
    duplicate.write_text("a: 1\na: 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="重复字段"):
        load_yaml(duplicate)

    unsafe = tmp_path / "unsafe.yaml"
    unsafe.write_text(
        "payload: !!python/object/apply:os.system ['echo unsafe']\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="YAML 格式无效"):
        load_yaml(unsafe)


def test_unknown_config_field_has_readable_error(tmp_path: Path) -> None:
    config = tmp_path / "system.yaml"
    config.write_text("source: synthetic\nunexpected: true\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="未知字段：unexpected"):
        load_system_config(config)
