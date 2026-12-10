"""项目路径与安全文件写入工具。"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_path(value: str | Path) -> Path:
    """解析项目内相对路径；绝对路径保持原样。"""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_yaml(path: str | Path) -> Any:
    source = project_path(path)
    try:
        return yaml.safe_load(source.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"YAML 格式无效：{source}: {error}") from error


def write_yaml_atomic(path: str | Path, data: Any, backup: bool = True) -> Path:
    """先写同目录临时文件，再原子替换；已有配置保留 .bak。"""
    target = project_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    if backup and target.exists():
        backup_path = target.with_suffix(target.suffix + ".bak")
        backup_path.write_bytes(target.read_bytes())
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, target)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return target
