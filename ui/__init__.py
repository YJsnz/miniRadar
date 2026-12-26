"""MiniRadar 可视化前端模块。

引擎采用延迟导入，避免在创建 QApplication 前加载 OpenCV 的 Qt 运行库。
"""

from __future__ import annotations

from typing import Any


def __getattr__(name: str) -> Any:
    if name in {"RadarLiveEngine", "RadarFrame", "LiveOptions"}:
        from . import live_engine

        return getattr(live_engine, name)
    raise AttributeError(name)


__all__ = ["LiveOptions", "RadarFrame", "RadarLiveEngine"]
