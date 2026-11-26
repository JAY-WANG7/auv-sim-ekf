"""闭环演示：直线 / 圆弧 / S 形三条路径，EKF 感知 + LOS/PID 跟踪。

跑法：
    python3 scripts/run_demo.py               # 三条路径全跑
    python3 scripts/run_demo.py --truth       # 控制器用真值（理想感知上界）
    python3 scripts/run_demo.py --seed 3      # 换传感器噪声种子
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from auvsim.guidance import arc_path, line_path, sine_path  # noqa: E402
from auvsim.metrics import (estimation_metrics, format_report,  # noqa: E402
                            tracking_metrics)
from auvsim.plotting import plot_estimation, plot_overview  # noqa: E402
from auvsim.sensors import SensorConfig  # noqa: E402
from auvsim.sim import ClosedLoopSim, SimConfig  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")


def build_paths():
    return {
        "line": line_path((0.0, 0.0), (150.0, 0.0)),
        "arc": arc_path(center=(0.0, 20.0), radius=20.0,
                        theta0=-np.pi / 2, theta1=0.0, ccw=True),
        "sine": sine_path(p0=(0.0, 0.0), heading=0.0, length=140.0,
                          amplitude=8.0, wavelength=70.0),
    }


def run_one(name, path, args):
    cfg = SimConfig(T_task=args.t, dt=0.01, control_rate=20.0,
                    init_lateral_offset=args.offset,
                    init_heading_offset_deg=args.heading_offset,
                    u_cruise=args.speed, use_truth=args.truth,
                    depth=20.0, seabed_depth=30.0)
    sensors = SensorConfig(seed=args.seed)
    sim = ClosedLoopSim(path, sensor_cfg=sensors, cfg=cfg)
    log = sim.run()
    tm = tracking_metrics(log)
    em = estimation_metrics(log)
    print(f"\n{'=' * 62}\n路径: {name}   (L={path.length:.0f} m, 期望速度 {args.speed} m/s)\n{'=' * 62}")
    print(format_report(tm, em, log["nis"]))
    suffix = "_truth" if args.truth else ""
    plot_overview(log, os.path.join(FIG, f"demo_{name}{suffix}.png"),
                  title=f"{name} path — EKF + LOS/PID")
    plot_estimation(log, os.path.join(FIG, f"est_{name}{suffix}.png"),
                    title=f"{name} path")
    return log, tm, em


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", action="store_true", help="控制器使用真值")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--t", type=float, default=150.0)
    ap.add_argument("--speed", type=float, default=1.2)
    ap.add_argument("--offset", type=float, default=3.0)
    ap.add_argument("--heading-offset", type=float, default=8.0, dest="heading_offset")
    ap.add_argument("--only", default=None, help="只跑某条路径：line/arc/sine")
    args = ap.parse_args()

    os.makedirs(FIG, exist_ok=True)
    paths = build_paths()
    if args.only:
        paths = {k: v for k, v in paths.items() if k == args.only}

    summary = []
    for name, path in paths.items():
        log, tm, em = run_one(name, path, args)
        summary.append((name, tm, em))

    print(f"\n{'=' * 62}\n汇总\n{'=' * 62}")
    print(f"{'路径':<8}{'横向RMS':>10}{'横向max':>10}{'航向RMS':>10}{'完成度':>9}{'位置RMSE':>10}")
    for name, tm, em in summary:
        print(f"{name:<8}{tm['xtrack_rmse']:>10.3f}{tm['xtrack_max']:>10.3f}"
              f"{tm['heading_rmse']:>10.2f}{tm['progress'] * 100:>8.1f}%{em['pos_rmse']:>10.3f}")
    print(f"\n图已保存到 {FIG}/")


if __name__ == "__main__":
    main()
