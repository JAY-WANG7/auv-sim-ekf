"""R 失配敏感性实验：如果滤波器对传感器噪声的估计不准，会发生什么？

背景
----
仿真里我们“知道真值”，于是 `EKF.for_sensors()` 直接用真实噪声方差当 R ——
这是**理想假设**（真实系统里 R 只能从 datasheet 估、或者在线自适应）。
这个脚本把 R 整体乘上 0.25 / 1 / 4 / 16，看三件事怎么变：

    * 位置 RMSE      —— 估计准不准
    * 3σ 覆盖率      —— 滤波器“诚不诚实”（理想 99.7%）
    * NIS            —— 一致性（理想 ≈ 1）
    * 横向误差 RMS    —— 最终影响到控制

结论（实测）：R 偏小 → 过度自信（覆盖率崩到 31%，NIS 5.4），控制器会“以为自己在航线上”；
R 偏大 → 保守但可用（覆盖率 100%，但位置 RMSE 涨到 1.7 m，横向误差翻倍）。
所以论文里“R 由真值标定”这个假设必须写明，并最好补一组失配实验。

跑法：
    python3 scripts/check_ekf_mismatch.py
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
from auvsim.guidance import line_path  # noqa: E402
from auvsim.metrics import estimation_metrics, tracking_metrics  # noqa: E402
from auvsim.sensors import SensorConfig  # noqa: E402
from auvsim.sim import ClosedLoopSim, SimConfig  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--scales", nargs="+", type=float,
                    default=[0.25, 0.5, 1.0, 2.0, 4.0, 16.0])
    args = ap.parse_args()

    path = line_path((0.0, 0.0), (150.0, 0.0))
    sc = SensorConfig(seed=args.seed)
    r_true = EKF.for_sensors(sc).r          # “完美标定”的 R（用真值噪声方差）

    print(f"R 整体倍率扫描（line 150 m, seed={args.seed}）")
    print(f"{'R倍率':>6}{'位置RMSE':>10}{'3σ覆盖':>9}{'NIS_pos':>9}"
          f"{'横向RMS':>10}{'完成度':>8}")
    rows = []
    for k in args.scales:
        ekf = EKF(r={name: val * k for name, val in r_true.items()})
        log = ClosedLoopSim(path, sensor_cfg=sc,
                            cfg=SimConfig(T_task=150.0), ekf=ekf).run()
        tm, em = tracking_metrics(log), estimation_metrics(log)
        rows.append(dict(k=k, pos=em["pos_rmse"], cover=em["within_3sigma"] * 100,
                         nis=log["nis"]["pos"], xt=tm["xtrack_rmse"],
                         prog=tm["progress"] * 100))
        print(f"{k:>6.2f}{em['pos_rmse']:>10.3f}{em['within_3sigma'] * 100:>8.1f}%"
              f"{log['nis']['pos']:>9.2f}{tm['xtrack_rmse']:>10.3f}"
              f"{tm['progress'] * 100:>7.1f}%")

    # ---- 图 ----
    ks = [r["k"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), dpi=140)
    ax[0].plot(ks, [r["pos"] for r in rows], "o-", color="C1")
    ax[0].set(title="position RMSE", xlabel="R scale", ylabel="m")
    ax[1].plot(ks, [r["cover"] for r in rows], "o-", color="C2")
    ax[1].axhline(99.7, color="k", ls="--", lw=0.8, label="ideal 99.7%")
    ax[1].set(title="3σ coverage", xlabel="R scale", ylabel="%", ylim=(0, 105))
    ax[1].legend(fontsize=8)
    ax[2].plot(ks, [r["xt"] for r in rows], "o-", color="C0")
    ax[2].set(title="cross-track RMSE", xlabel="R scale", ylabel="m")
    for a in ax:
        a.set_xscale("log"); a.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(FIG, "ekf_r_mismatch.png")
    fig.savefig(out)
    print(f"\n图已保存: {out}")


if __name__ == "__main__":
    main()
