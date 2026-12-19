"""匈牙利关联求解封装。

使用 ``scipy.optimize.linear_sum_assignment``；空矩阵、矩形矩阵和不可行门控
由调用层处理，本模块只负责数值校验和索引返回。
"""

from __future__ import annotations

import numpy as np


class HungarianError(RuntimeError):
    """代价矩阵非法或 SciPy 求解失败。"""


def solve_assignment(cost_matrix: np.ndarray) -> tuple[list[int], list[int]]:
    """求最小代价匹配，返回 ``(row_indices, col_indices)``。"""
    try:
        matrix = np.asarray(cost_matrix, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise HungarianError("代价矩阵必须是二维数值矩阵") from error
    if matrix.ndim != 2:
        raise HungarianError("代价矩阵必须是二维矩阵")
    if matrix.size == 0:
        return [], []
    if not np.isfinite(matrix).all():
        raise HungarianError("代价矩阵不能包含 NaN 或 Inf")
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError as error:
        raise HungarianError(
            "匈牙利匹配需要 SciPy，请安装 scipy（或使用无匹配降级模式）"
        ) from error
    try:
        rows, columns = linear_sum_assignment(matrix)
    except ValueError as error:
        raise HungarianError(f"匈牙利求解失败：{error}") from error
    return [int(value) for value in rows], [int(value) for value in columns]


__all__ = ["HungarianError", "solve_assignment"]
