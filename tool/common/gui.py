"""GUI 依赖延迟加载，命令行工具在无桌面环境也可使用。"""

from __future__ import annotations

import os


def require_qt():
    """返回可用 Qt5 绑定，优先 PySide6，随后 PyQt5。"""
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    try:
        from PySide6 import QtCore, QtGui, QtWidgets
        return "PySide6", QtCore, QtGui, QtWidgets
    except ImportError:
        try:
            from PyQt5 import QtCore, QtGui, QtWidgets
            return "PyQt5", QtCore, QtGui, QtWidgets
        except ImportError as error:
            raise RuntimeError("GUI 需要安装 PySide6 或 PyQt5") from error
