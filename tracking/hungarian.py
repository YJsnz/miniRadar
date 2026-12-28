"""基于 SciPy 线性分配的矩形关联求解与门控过滤。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterator

import numpy as np
from scipy.optimize import linear_sum_assignment as scipy_linear_sum_assignment


@dataclass(slots=True)
class AssignmentResult:
    """一次关联求解的匹配、未匹配集合与有效总代价。"""

    matches: list[tuple[int, int]]
    unmatched_rows: list[int]
    unmatched_cols: list[int]
    total_cost: float

    def __iter__(self) -> Iterator[list]:
        # 方便旧风格 ``matches, unmatched_rows, unmatched_cols = ...`` 解包。
        yield self.matches
        yield self.unmatched_rows
        yield self.unmatched_cols


def linear_assignment(
    cost_matrix: Any,
    *,
    max_cost: float | None = None,
) -> AssignmentResult:
    """求解二维代价矩阵的 Hungarian 最优分配。

    ``np.inf`` 表示禁止匹配。SciPy 求解时先用足够大的有限惩罚替换禁止项，
    求解后再用原始代价和 ``max_cost`` 严格过滤，绝不接受被门控拒绝的关联。
    """

    matrix = np.asarray(cost_matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("cost_matrix 必须是二维矩阵")
    if np.isnan(matrix).any() or np.isneginf(matrix).any():
        raise ValueError("cost_matrix 不能包含 NaN 或 -Inf")
    if max_cost is not None:
        if (
            isinstance(max_cost, bool)
            or not isinstance(max_cost, (int, float))
            or not math.isfinite(float(max_cost))
        ):
            raise ValueError("max_cost 必须是有限数值或 None")
        max_cost = float(max_cost)

    rows, cols = matrix.shape
    if rows == 0 or cols == 0:
        return AssignmentResult([], list(range(rows)), list(range(cols)), 0.0)

    finite_values = matrix[np.isfinite(matrix)]
    finite_scale = (
        max(1.0, float(np.max(np.abs(finite_values))))
        if finite_values.size
        else 1.0
    )
    if max_cost is not None:
        finite_scale = max(finite_scale, abs(max_cost))
    forbidden_cost = finite_scale * float(rows + cols + 1) * 1000.0
    working = np.where(np.isfinite(matrix), matrix, forbidden_cost)
    row_indices, col_indices = scipy_linear_sum_assignment(working)

    matches: list[tuple[int, int]] = []
    total_cost = 0.0
    for row, col in zip(row_indices.tolist(), col_indices.tolist()):
        original = float(matrix[row, col])
        if not math.isfinite(original):
            continue
        if max_cost is not None and original > max_cost:
            continue
        matches.append((row, col))
        total_cost += original
    matched_rows = {row for row, _ in matches}
    matched_cols = {col for _, col in matches}
    return AssignmentResult(
        matches=matches,
        unmatched_rows=[row for row in range(rows) if row not in matched_rows],
        unmatched_cols=[col for col in range(cols) if col not in matched_cols],
        total_cost=float(total_cost),
    )


hungarian_match = linear_assignment
