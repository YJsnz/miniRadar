"""多目标跟踪、IoU 关联、匈牙利求解和身份管理。

采用延迟导出，避免 ``management.target`` 与主跟踪器之间的包初始化循环。
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS = {
    "AssociationResult": (".association", "AssociationResult"),
    "associate": (".association", "associate"),
    "iou_matrix": (".association", "iou_matrix"),
    "iou_xyxy": (".association", "iou_xyxy"),
    "BoxKalmanFilter": (".box_kalman", "BoxKalmanFilter"),
    "BoxKalman": (".box_kalman", "BoxKalman"),
    "cxcywh_to_xyxy": (".box_kalman", "cxcywh_to_xyxy"),
    "xyxy_to_cxcywh": (".box_kalman", "xyxy_to_cxcywh"),
    "AssignmentResult": (".hungarian", "AssignmentResult"),
    "hungarian_match": (".hungarian", "hungarian_match"),
    "linear_assignment": (".hungarian", "linear_assignment"),
    "IdentityAccumulator": (".identity", "IdentityAccumulator"),
    "IdentityConfig": (".identity", "IdentityConfig"),
    "IdentityManager": (".identity", "IdentityManager"),
    "MultiObjectTracker": (".tracker", "MultiObjectTracker"),
    "Tracker": (".tracker", "Tracker"),
    "TrackingError": (".tracker", "TrackingError"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    value = getattr(importlib.import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


__all__ = list(_LAZY_EXPORTS)
