"""Kalman 调试数据生成、WorldKalman 审阅与参数确认保存。"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
import sys
from typing import Any, Mapping, Sequence

from estimation.world_kalman import (
    WorldKalmanConfig,
    WorldKalmanError,
    WorldKalmanFilter,
)
from tool.common.paths import load_yaml, project_path, write_yaml_atomic
from tool.kalman_debug.plotter import load_csv, render
from tool.kalman_debug.simulator import simulate, write_csv


FILTER_COLUMNS = (
    "estimated_x_m",
    "estimated_y_m",
    "velocity_x_mps",
    "velocity_y_mps",
    "gain_x",
    "gain_y",
    "covariance_xx",
    "covariance_yy",
    "innovation_mahalanobis_sq",
    "measurement_accepted",
    "is_predicted",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="用实际 WorldKalman 生成/审阅轨迹，并调试 Q、R、P0 参数"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--simulate",
        action="store_true",
        help="生成确定性轨迹，注入噪声/遮挡/异常值并运行 WorldKalman",
    )
    mode.add_argument(
        "--input",
        help="读取已有 CSV；可配合 --run-filter 应用 WorldKalman",
    )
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
    parser.add_argument(
        "--run-filter",
        action="store_true",
        help="对 --input CSV 应用实际 WorldKalman（--simulate 默认已应用）",
    )
    parser.add_argument(
        "--save-config",
        help="经人工确认后保存 Q/R/P0 到 kalman YAML（保留 .bak）",
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="确认将本次调参写入 --save-config 指定的配置",
    )
    return parser


def _maybe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _build_filter_config(args: argparse.Namespace) -> WorldKalmanConfig:
    base_path = project_path("config/kalman.yaml")
    base = (
        WorldKalmanConfig.from_yaml(base_path)
        if base_path.is_file()
        else WorldKalmanConfig()
    )
    # 调试工具允许指定更大的 dt；其余噪声参数仍来自配置或命令行。
    max_dt = max(base.max_dt_s, float(args.dt) * 1.01)
    reset_gap = max(base.reset_after_gap_s, float(args.dt) * 1.01)
    return replace(
        base,
        sigma_accel_mps2=(
            float(args.q_sigma_accel),
            float(args.q_sigma_accel),
        ),
        sigma_measurement_m=(
            float(args.r_sigma_measurement),
            float(args.r_sigma_measurement),
        ),
        initial_position_std_m=float(args.p0_sigma_position),
        max_dt_s=max_dt,
        reset_after_gap_s=reset_gap,
    )


def apply_world_kalman(
    records: list[dict[str, Any]],
    config: WorldKalmanConfig,
) -> dict[str, Any]:
    """按时间顺序调用 WorldKalmanFilter，不复制第二套滤波实现。"""
    for row in records:
        for column in FILTER_COLUMNS:
            row.setdefault(column, "")

    filter_obj = WorldKalmanFilter(config)
    accepted = 0
    gated = 0
    missing = 0
    initialized_at: float | None = None
    final_position: tuple[float, float] | None = None
    final_velocity: tuple[float, float] | None = None

    for row in records:
        timestamp = _maybe_float(row.get("timestamp_s"))
        if timestamp is None:
            raise ValueError("CSV 缺少有效的 timestamp_s 列，无法运行 WorldKalman")
        raw_x = _maybe_float(row.get("raw_x_m"))
        raw_y = _maybe_float(row.get("raw_y_m"))
        measurement = (
            (raw_x, raw_y) if raw_x is not None and raw_y is not None else None
        )
        if not filter_obj.initialized:
            if measurement is None:
                missing += 1
                continue
            filter_obj.initialize(timestamp, measurement)
            initialized_at = timestamp
            state = filter_obj.state
            covariance = filter_obj.covariance
            row.update(
                {
                    "estimated_x_m": float(state[0]),
                    "estimated_y_m": float(state[1]),
                    "velocity_x_mps": float(state[2]),
                    "velocity_y_mps": float(state[3]),
                    "gain_x": "",
                    "gain_y": "",
                    "covariance_xx": float(covariance[0, 0]),
                    "covariance_yy": float(covariance[1, 1]),
                    "innovation_mahalanobis_sq": "",
                    "measurement_accepted": True,
                    "is_predicted": False,
                }
            )
            accepted += 1
            final_position = (float(state[0]), float(state[1]))
            final_velocity = (float(state[2]), float(state[3]))
            continue

        update = filter_obj.step(timestamp, measurement, gate=True)
        state = update.state
        covariance = update.covariance
        row.update(
            {
                "estimated_x_m": float(state[0]),
                "estimated_y_m": float(state[1]),
                "velocity_x_mps": float(state[2]),
                "velocity_y_mps": float(state[3]),
                "covariance_xx": float(covariance[0, 0]),
                "covariance_yy": float(covariance[1, 1]),
                "measurement_accepted": bool(update.accepted),
                "is_predicted": bool(update.predicted_only or not update.accepted),
            }
        )
        if update.gain is not None:
            row["gain_x"] = float(update.gain[0, 0])
            row["gain_y"] = float(update.gain[1, 1])
        else:
            row["gain_x"] = ""
            row["gain_y"] = ""
        if update.mahalanobis_sq is not None:
            row["innovation_mahalanobis_sq"] = float(update.mahalanobis_sq)
        else:
            row["innovation_mahalanobis_sq"] = ""

        if update.accepted:
            accepted += 1
        elif update.reason == "mahalanobis_gate":
            gated += 1
        else:
            missing += 1
        final_position = (float(state[0]), float(state[1]))
        final_velocity = (float(state[2]), float(state[3]))

    return {
        "filter_applied": True,
        "filter_class": "estimation.world_kalman.WorldKalmanFilter",
        "sample_count": len(records),
        "initialized_at_s": initialized_at,
        "accepted_updates": accepted,
        "gated_outliers": gated,
        "missing_or_predicted_frames": missing,
        "final_xy_m": list(final_position) if final_position is not None else None,
        "final_velocity_mps": list(final_velocity) if final_velocity is not None else None,
        "gate_mahalanobis_sq": config.gate_mahalanobis_sq,
        "max_predict_s": config.max_predict_s,
    }


def _save_world_config(
    path: str,
    args: argparse.Namespace,
    config: WorldKalmanConfig,
) -> None:
    target = project_path(path)
    existing: dict[str, Any] = {}
    if target.is_file():
        loaded = load_yaml(target)
        if isinstance(loaded, Mapping):
            existing = dict(loaded)
    world = (
        dict(existing.get("world", {}))
        if isinstance(existing.get("world"), Mapping)
        else {}
    )
    world.update(
        {
            "sigma_accel_mps2": [
                float(args.q_sigma_accel),
                float(args.q_sigma_accel),
            ],
            "sigma_measurement_m": [
                float(args.r_sigma_measurement),
                float(args.r_sigma_measurement),
            ],
            "initial_position_std_m": float(args.p0_sigma_position),
        }
    )
    output_defaults = {
        "keep_raw_measurement": config.keep_raw_measurement,
        "publish_covariance": config.publish_covariance,
        "clamp_in_field": config.clamp_in_field,
    }
    output = (
        dict(existing.get("output", {}))
        if isinstance(existing.get("output"), Mapping)
        else output_defaults
    )
    document = {
        "schema": existing.get("schema", "miniradar.world_kalman.v1"),
        "world": world,
        "output": output,
    }
    write_yaml_atomic(target, document, backup=True)
    print(f"WorldKalman 参数已保存：{target}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if min(args.q_sigma_accel, args.r_sigma_measurement, args.p0_sigma_position) <= 0:
            raise ValueError("Q/R/P0 标准差必须大于 0")
        if args.save_config and not args.confirm:
            raise ValueError("保存 kalman 配置需要显式指定 --confirm")

        filter_config = _build_filter_config(args)
        filter_applied = False
        filter_summary: dict[str, Any] | None = None
        output_path = project_path(args.output)

        if args.simulate:
            records = simulate(
                args.frames,
                args.dt,
                args.noise_m,
                args.outlier_every,
                args.occlusion_every,
                args.seed,
            )
            filter_summary = apply_world_kalman(records, filter_config)
            filter_applied = True
            write_csv(output_path, records)
            data_path = output_path
        else:
            data_path = project_path(args.input)
            records = load_csv(data_path)
            if not records:
                raise ValueError("输入 CSV 没有数据行")
            if args.run_filter:
                filter_summary = apply_world_kalman(records, filter_config)
                filter_applied = True
                write_csv(output_path, records)
                data_path = output_path

        parameter_path = (
            project_path(args.output).with_suffix(".parameters.json")
            if (args.simulate or args.run_filter)
            else None
        )
        if parameter_path is not None:
            parameter_path.write_text(
                json.dumps(
                    {
                        "q_sigma_accel_mps2": args.q_sigma_accel,
                        "r_sigma_measurement_m": args.r_sigma_measurement,
                        "p0_sigma_position_m": args.p0_sigma_position,
                        "seed": args.seed,
                        "outlier_every": args.outlier_every,
                        "occlusion_every": args.occlusion_every,
                        "filter_applied": filter_applied,
                        "filter_summary": filter_summary,
                        "world": asdict(filter_config),
                    },
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
                + "\n",
                encoding="utf-8",
            )

        plot_path = project_path(args.plot)
        render(
            records,
            plot_path,
            args.q_sigma_accel,
            args.r_sigma_measurement,
            args.p0_sigma_position,
        )
        if filter_applied:
            print(f"WorldKalman 已应用：{filter_summary}")
            if args.simulate or args.run_filter:
                print(f"滤波后数据：{data_path}")
                print(f"参数记录：{parameter_path}")
        else:
            print("未应用滤波；仅绘制输入 CSV 中已有轨迹列。")
        print(f"图表：{plot_path}")

        if args.save_config:
            _save_world_config(args.save_config, args, filter_config)
        return 0
    except (
        OSError,
        ValueError,
        WorldKalmanError,
        RuntimeError,
    ) as error:
        print(f"Kalman 调试工具：{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
