"""观测质量对比实验：从“好传感器”到“退化传感器”，看跟踪与估计怎么变差。

这是任务书里“两类观测质量工况对比”的实验骨架：每换一组 SensorConfig，
就相当于换了一种感知条件；强化学习那边只需要把 sensor_cfg 换成同一个对象，
就能在完全相同的条件下训练/评估，保证对比公平。

跑法：
    python3 scripts/run_quality_grid.py
    python3 scripts/run_quality_grid.py --path sine
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from auvsim.ekf import EKF  # noqa: E402
from auvsim.guidance import line_path, sine_path  # noqa: E402
from auvsim.metrics import estimation_metrics, tracking_metrics  # noqa: E402
from auvsim.sensors import SensorConfig  # noqa: E402
from auvsim.sim import ClosedLoopSim, SimConfig  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")


def quality_conditions() -> dict[str, SensorConfig]:
    """四档观测质量。差异都来自真实会退化的物理因素：

    * 高：量测噪声小、DVL 几乎不丢、USBL 1 Hz；
    * 中：基线；
    * 退化：DVL 噪声大 + 丢帧多 + 罗盘变差 + USBL 掉到 0.2 Hz 并整段中断；
    * 严苛：USBL 长时间中断（只能靠 DVL 航位推算）+ DVL 大量丢帧。
    """
    return {
        "high": SensorConfig(
            gyro_noise=0.003, compass_noise_deg=0.5, compass_bias_deg=0.5,
            dvl_noise=0.005, dvl_scale=0.002, dvl_dropout=0.01,
            usbl_noise=0.8, seed=1),
        "baseline": SensorConfig(seed=1),
        "degraded": SensorConfig(
            gyro_noise=0.02, compass_noise_deg=3.5, compass_bias_deg=6.0,
            dvl_noise=0.06, dvl_scale=0.02, dvl_dropout=0.15, dvl_rate=5.0,
            usbl_noise=4.0, usbl_rate=0.2, usbl_blackout=((30.0, 60.0),), seed=1),
        "severe": SensorConfig(
            gyro_noise=0.04, compass_noise_deg=6.0, compass_bias_deg=10.0,
            dvl_noise=0.10, dvl_scale=0.03, dvl_dropout=0.40, dvl_rate=4.0,
            usbl_noise=6.0, usbl_rate=0.1, usbl_blackout=((20.0, 100.0),), seed=1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="line", choices=["line", "sine"])
    args = ap.parse_args()

    path = (line_path((0.0, 0.0), (150.0, 0.0)) if args.path == "line"
            else sine_path((0.0, 0.0), 0.0, 140.0, 8.0, 70.0))
    cfg = SimConfig(T_task=150.0)

    rows, logs = [], {}
    for name, sc in quality_conditions().items():
        sim = ClosedLoopSim(path, sensor_cfg=sc, cfg=cfg, ekf=EKF.for_sensors(sc))
        log = sim.run()
        logs[name] = log
        tm, em = tracking_metrics(log), estimation_metrics(log)
        rows.append((name, tm, em))

    print(f"\n路径 = {args.path}（L={path.length:.0f} m）")
    print(f"{'工况':<10}{'横向RMS':>10}{'横向max':>10}{'航向RMS':>10}{'完成度':>9}"
          f"{'位置RMSE':>10}{'3σ覆盖':>9}{'NIS_pos':>9}")
    for name, tm, em in rows:
        print(f"{name:<10}{tm['xtrack_rmse']:>10.3f}{tm['xtrack_max']:>10.3f}"
              f"{tm['heading_rmse']:>10.2f}{tm['progress'] * 100:>8.1f}%"
              f"{em['pos_rmse']:>10.3f}{em['within_3sigma'] * 100:>8.1f}%"
              f"{logs[name]['nis']['pos']:>9.2f}")

    # ---- 图 1：轨迹叠加 ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)
    for name, log in logs.items():
        ax[0].plot(log["path_pts"][:, 0], log["path_pts"][:, 1], "k--", lw=1.0)
        ax[0].plot(log["x"], log["y"], lw=1.2, label=name)
        ax[1].plot(log["t"], log["e"], lw=0.9, label=name)
    ax[0].plot([], [], "k--", lw=1.0, label="desired")
    ax[0].set(xlabel="x [m]", ylabel="y [m]", title="(a) trajectory under different sensing quality")
    ax[0].set_aspect("equal", adjustable="datalim"); ax[0].legend(fontsize=7)
    ax[1].set(xlabel="t [s]", ylabel="cross-track e [m]", title="(b) cross-track error")
    ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    f1 = os.path.join(FIG, f"quality_{args.path}_traj.png")
    fig.savefig(f1); plt.close(fig)

    # ---- 图 2：指标柱状图 ----
    names = [r[0] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), dpi=140)
    ax[0].bar(names, [r[1]["xtrack_rmse"] for r in rows], color="C0")
    ax[0].set(title="cross-track RMSE [m]", ylabel="m")
    ax[1].bar(names, [r[2]["pos_rmse"] for r in rows], color="C1")
    ax[1].set(title="position RMSE [m]", ylabel="m")
    ax[2].bar(names, [r[2]["within_3sigma"] * 100 for r in rows], color="C2")
    ax[2].axhline(99.7, color="k", ls="--", lw=0.8)
    ax[2].set(title="3σ coverage [%]", ylabel="%", ylim=(0, 105))
    for a in ax:
        a.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    f2 = os.path.join(FIG, f"quality_{args.path}_bars.png")
    fig.savefig(f2); plt.close(fig)
    print(f"\n图已保存: {f1}\n          {f2}")


if __name__ == "__main__":
    main()
