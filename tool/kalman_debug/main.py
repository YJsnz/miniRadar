"""Kalman 调试数据生成和 WorldKalman 结果审阅。"""

from __future__ import annotations

import argparse
import json
import sys

from core.config import WorldKalmanConfig
from tool.kalman_debug.simulator import apply_world_filter
from tool.common.paths import project_path
from tool.kalman_debug.plotter import load_csv, render
from tool.kalman_debug.simulator import simulate, write_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="生成卡尔曼调试数据或审阅轨迹 CSV")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--simulate", action="store_true", help="生成确定性轨迹，注入噪声/遮挡/异常值")
    mode.add_argument("--input", help="审阅已有 CSV（可包含 estimated_x_m/estimated_y_m）")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--noise-m", type=float, default=0.10)
    parser.add_argument("--outlier-every", type=int, default=0)
    parser.add_argument("--occlusion-every", type=int, default=0)
    parser.add_argument("--occlusion-length", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--q-sigma-accel", type=float, default=2.0)
    parser.add_argument("--r-sigma-measurement", type=float, default=0.1)
    parser.add_argument("--p0-sigma-position", type=float, default=0.2)
    parser.add_argument("--gate-mahalanobis-sq", type=float, default=9.21)
    parser.add_argument("--max-predict-s", type=float, default=0.5)
    parser.add_argument("--output", default="data/results/kalman-debug.csv")
    parser.add_argument("--plot", default="data/results/kalman-debug.png")
    parser.add_argument(
        "--run-filter",
        action="store_true",
        help="对输入 CSV 应用 WorldKalman 或重复执行模拟滤波",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if min(args.q_sigma_accel, args.r_sigma_measurement, args.p0_sigma_position) <= 0:
            raise ValueError("Q/R/P0 标准差必须大于 0")
        if args.gate_mahalanobis_sq < 0 or args.max_predict_s < 0:
            raise ValueError("马氏门限和最大预测时间不能小于 0")
        filter_config = WorldKalmanConfig(
            sigma_accel_mps2=(
                args.q_sigma_accel,
                args.q_sigma_accel,
            ),
            sigma_measurement_m=(
                args.r_sigma_measurement,
                args.r_sigma_measurement,
            ),
            initial_position_std_m=args.p0_sigma_position,
            gate_mahalanobis_sq=args.gate_mahalanobis_sq,
            max_predict_s=args.max_predict_s,
        )
        if args.simulate:
            records = simulate(args.frames, args.dt, args.noise_m,
                               args.outlier_every, args.occlusion_every, args.seed,
                               args.occlusion_length)
            records = apply_world_filter(records, filter_config)
            data_path = project_path(args.output)
            write_csv(data_path, records)
            parameter_path = data_path.with_suffix(".parameters.json")
            parameter_path.write_text(json.dumps({
                "q_sigma_accel_mps2": args.q_sigma_accel,
                "r_sigma_measurement_m": args.r_sigma_measurement,
                "p0_sigma_position_m": args.p0_sigma_position,
                "seed": args.seed,
                "outlier_every": args.outlier_every,
                "occlusion_every": args.occlusion_every,
                "occlusion_length": args.occlusion_length,
                "gate_mahalanobis_sq": filter_config.gate_mahalanobis_sq,
                "max_predict_s": filter_config.max_predict_s,
                "filter_applied": True,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"调试数据：{data_path}\n参数记录：{parameter_path}")
        else:
            data_path = project_path(args.input)
            records = load_csv(data_path)
            if not records:
                raise ValueError("输入 CSV 没有数据行")
            if args.run_filter:
                records = apply_world_filter(records, filter_config)
        plot_path = project_path(args.plot)
        render(records, plot_path, args.q_sigma_accel, args.r_sigma_measurement,
               args.p0_sigma_position)
        print(f"图表：{plot_path}")
        if args.simulate:
            rejected = sum(str(row.get("gate_rejected")) == "True" for row in records)
            predicted = sum(str(row.get("is_predicted")) == "True" for row in records)
            reinitialized = sum(
                str(row.get("reinitialized")) == "True" for row in records
            )
            print(
                f"WorldKalman 已应用：Gate 拒绝 {rejected} 帧，"
                f"仅预测 {predicted} 帧，恢复重初始化 {reinitialized} 帧。"
            )
        return 0
    except (OSError, ValueError, RuntimeError, FloatingPointError) as error:
        print(f"Kalman 调试工具：{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
