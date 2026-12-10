"""Kalman 调试数据生成和 WorldKalman 结果审阅。"""

from __future__ import annotations

import argparse
import json
import sys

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
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--q-sigma-accel", type=float, default=2.0)
    parser.add_argument("--r-sigma-measurement", type=float, default=0.1)
    parser.add_argument("--p0-sigma-position", type=float, default=0.2)
    parser.add_argument("--output", default="data/results/kalman-debug.csv")
    parser.add_argument("--plot", default="data/results/kalman-debug.png")
    parser.add_argument("--run-filter", action="store_true", help="调用 core.WorldKalman（核心目录尚未实现）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if min(args.q_sigma_accel, args.r_sigma_measurement, args.p0_sigma_position) <= 0:
            raise ValueError("Q/R/P0 标准差必须大于 0")
        if args.simulate:
            records = simulate(args.frames, args.dt, args.noise_m,
                               args.outlier_every, args.occlusion_every, args.seed)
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
                "filter_applied": False,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"调试数据：{data_path}\n参数记录：{parameter_path}")
        else:
            data_path = project_path(args.input)
            records = load_csv(data_path)
            if not records:
                raise ValueError("输入 CSV 没有数据行")
        plot_path = project_path(args.plot)
        render(records, plot_path, args.q_sigma_accel, args.r_sigma_measurement,
               args.p0_sigma_position)
        print(f"图表：{plot_path}")
        if args.run_filter:
            raise RuntimeError(
                "WorldKalman 仍由 estimation/world_kalman.py 提供；该主体文件按要求保持空白，"
                "因此本次只生成输入和审阅图，没有伪造滤波结果。"
            )
        if args.simulate:
            print("当前图表显示真值和原始测量；Q/R/P0 已记录但未应用滤波。")
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Kalman 调试工具：{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
