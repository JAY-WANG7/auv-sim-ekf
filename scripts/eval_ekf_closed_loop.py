"""评估"真值定位 vs EKF 定位"两组闭环实验，出表 + 出图。

输入（由 ros2/run_ekf_eval.sh 产出）
------------------------------------
    data/<shape>_<mode>_track.csv    跟踪节点的轨迹（列：t,x,y,course_deg,psi_d_deg,e,s,u,r,depth,...）
    data/ekf_<shape>_<mode>.csv      EKF 日志（真值 x_true/y_true、估计 x_est/y_est、误差列）

其中 <mode> = truth（跟踪节点用 /girona500/odometry 真值）或 ekf（用 /auv/ekf/odometry）。

为什么要"重建航线"再算横向误差
----------------------------
跟踪节点 CSV 里的 `e` 是**它自己以为**的横向误差（EKF 模式下用的是估计位置），
直接平均会把"估计误差"算成"控制误差"。所以这里用每一步的起点与航迹向把同一条
几何航线重建出来，再把 **EKF 日志里的真值轨迹**投影上去，得到真值口径的横向误差——
两组实验在同一口径下才可比。

用法
----
    python3 scripts/eval_ekf_closed_loop.py
    python3 scripts/eval_ekf_closed_loop.py --out figures/ekf_closed_loop.png
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from auvsim.guidance import arc_path, line_path, sine_path  # noqa: E402

SHAPES = {
    "line": dict(length=40.0),
    "arc": dict(radius=12.0),
    "circle": dict(radius=15.0),
    "sine": dict(length=70.0, amplitude=6.0, wavelength=40.0),
}
MODES = ("truth", "ekf")


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def build_path(shape, p0, psi0):
    """按与会话脚本相同的参数重建航线（起点/航向取自该次实验的首帧）。"""
    cfg = SHAPES[shape]
    if shape == "line":
        d = (math.cos(psi0), math.sin(psi0))
        return line_path(p0, (p0[0] + d[0] * cfg["length"], p0[1] + d[1] * cfg["length"]))
    if shape == "arc":
        t, R = 1.0, cfg["radius"]
        c = (p0[0] + t * R * (-math.sin(psi0)), p0[1] + t * R * math.cos(psi0))
        return arc_path(c, R, psi0 - 0.5 * math.pi,
                        psi0 - 0.5 * math.pi + t * math.radians(120.0), ccw=True)
    if shape == "circle":
        t, R = 1.0, cfg["radius"]
        c = (p0[0] + t * R * (-math.sin(psi0)), p0[1] + t * R * math.cos(psi0))
        return arc_path(c, R, psi0 - 0.5 * math.pi, psi0 - 0.5 * math.pi + 2 * math.pi, ccw=True)
    return sine_path(p0, psi0, cfg["length"], cfg["amplitude"], cfg["wavelength"])


def analyse(shape, mode, data_dir="data"):
    track_p = os.path.join(data_dir, f"{shape}_{mode}_track.csv")
    ekf_p = os.path.join(data_dir, f"ekf_{shape}_{mode}.csv")
    if not (os.path.isfile(track_p) and os.path.isfile(ekf_p)):
        return None

    track = read_csv(track_p)
    ekf = read_csv(ekf_p)
    if not track or not ekf:
        return None

    # ① 重建航线：起点与航迹向取该次实验首帧
    t0 = float(track[0]["t"])
    p0 = (float(track[0]["x"]), float(track[0]["y"]))
    psi0 = math.radians(float(track[0]["course_deg"]))
    path = build_path(shape, p0, psi0)

    # ② 真值轨迹（EKF 日志里的 x_true/y_true），按时间对齐到跟踪节点采样
    te = np.array([float(r["t"]) for r in ekf])
    xt = np.array([float(r["x_true"]) for r in ekf])
    yt = np.array([float(r["y_true"]) for r in ekf])
    xe = np.array([float(r["x_est"]) for r in ekf])
    ye = np.array([float(r["y_est"]) for r in ekf])

    tt = np.array([float(r["t"]) for r in track])
    ss = np.array([float(r["s"]) for r in track])
    uu = np.array([float(r["u"]) for r in track])
    zz = np.array([float(r["depth"]) for r in track])

    proj = []
    s_prev = 0.0
    for t in tt:
        i = int(np.argmin(np.abs(te - t)))
        r = path.project((xt[i], yt[i]), s_prev)
        s_prev = r["s"]
        proj.append(r["e"])
    e_true = np.array(proj)

    # 只统计到航线终点之前（走完后的滑行不算）
    keep = ss <= path.length + 0.5
    e_use = e_true[keep] if keep.any() else e_true

    # ③ 定位精度（同一段时间）
    pos_err = np.hypot(xe - xt, ye - yt)
    # 一致性：把每帧的位置误差用滤波器自己报的 σ 归一化，落在 3σ 椭圆内的比例。
    # 正常应接近 98.9%（2 自由度 3σ）；明显偏低说明滤波器"过自信"，
    # 高说明"过保守"。这个数比 RMSE 更能说明滤波器自洽与否。
    sx = np.array([float(r["sx"]) for r in ekf])
    sy = np.array([float(r["sy"]) for r in ekf])
    m2 = (xe - xt) ** 2 / np.maximum(sx, 1e-6) ** 2 + (ye - yt) ** 2 / np.maximum(sy, 1e-6) ** 2
    coverage = float(np.mean(m2 <= 9.21))

    return dict(
        n=len(track),
        duration=tt[-1] - t0,
        e_rms=float(np.sqrt(np.mean(e_use ** 2))),
        e_max=float(np.max(np.abs(e_use))),
        speed=float(np.mean(uu[keep])) if keep.any() else float(np.mean(uu)),
        # 开头几行压力话题还没到，depth 是 nan；统计时忽略（否则整段变 nan）
        depth_mean=float(np.nanmean(zz)) if np.isfinite(zz).any() else float("nan"),
        depth_std=float(np.nanstd(zz)) if np.isfinite(zz).any() else float("nan"),
        pos_rmse=float(np.sqrt(np.mean(pos_err ** 2))),
        pos_max=float(np.max(pos_err)),
        coverage=coverage,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="figures/ekf_closed_loop.png")
    a = ap.parse_args()
    os.makedirs("figures", exist_ok=True)

    res = {}
    for shape in SHAPES:
        for mode in MODES:
            r = analyse(shape, mode, a.data)
            if r:
                res[(shape, mode)] = r

    if not res:
        raise SystemExit("data/ 里没有 <shape>_<mode>_track.csv + ekf_<shape>_<mode>.csv 配对")

    print("| 航线 | 定位源 | 横向 RMS [m] | 横向 max [m] | 均速 [m/s] | 定深 [m] | 定位 RMS [m] | 3σ 覆盖 |")
    print("|---|---|---|---|---|---|---|---|")
    for shape in SHAPES:
        for mode in MODES:
            r = res.get((shape, mode))
            if not r:
                continue
            name = {"truth": "真值 odometry", "ekf": "EKF"}[mode]
            print(f"| {shape} | {name} | {r['e_rms']:.3f} | {r['e_max']:.3f} | "
                  f"{r['speed']:.3f} | {r['depth_mean']:.2f}±{r['depth_std']:.2f} | "
                  f"{r['pos_rmse']:.3f} | {r['coverage'] * 100:.1f}% |")

    # 图：四条航线，真值 vs EKF 的轨迹对比
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, shape in zip(axes, SHAPES):
        # 参考航线（从真值组首帧重建），画成灰虚线做参照
        pref = os.path.join(a.data, f"{shape}_truth_track.csv")
        if os.path.isfile(pref):
            rows0 = read_csv(pref)
            path0 = build_path(shape, (float(rows0[0]["x"]), float(rows0[0]["y"])),
                               math.radians(float(rows0[0]["course_deg"])))
            ax.plot(path0.pts[:, 0], path0.pts[:, 1], ls="--", lw=0.9,
                    color="0.65", label="reference")
        for mode, colour, label in (("truth", "#1f77b4", "truth odometry"),
                                    ("ekf", "#d62728", "EKF estimate")):
            p = os.path.join(a.data, f"{shape}_{mode}_track.csv")
            if not os.path.isfile(p):
                continue
            rows = read_csv(p)
            xs = [float(r["x"]) for r in rows]
            ys = [float(r["y"]) for r in rows]
            ax.plot(xs, ys, lw=1.1, color=colour, label=label)
        r = res.get((shape, "ekf"))
        title = shape if not r else f"{shape}  (EKF xtrack {r['e_rms']:.2f} m)"
        ax.set_title(title, fontsize=10)
        # 细长航线（直线 40 m、S 形 70 m）强制等比例会把面板压成一条缝，
        # 所以只在长宽比不夸张时才用 equal
        xr = ax.get_xlim()
        yr = ax.get_ylim()
        rx, ry = xr[1] - xr[0], yr[1] - yr[0]
        if min(rx, ry) > 0 and max(rx, ry) / min(rx, ry) < 2.5:
            ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_xlabel("north x [m]", fontsize=8)
        ax.set_ylabel("east y [m]", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, loc="best")
    fig.suptitle("closed loop: truth localisation vs EKF localisation", fontsize=11)
    fig.tight_layout()
    fig.savefig(a.out, dpi=140)
    print(f"\nsaved {a.out}")

    # 第二张图：横向误差对照柱状图（论文里比表更好看）
    shapes = [s for s in SHAPES if (s, "truth") in res and (s, "ekf") in res]
    if shapes:
        x = np.arange(len(shapes))
        et = [res[(s, "truth")]["e_rms"] for s in shapes]
        ee = [res[(s, "ekf")]["e_rms"] for s in shapes]
        fig2, ax2 = plt.subplots(figsize=(7.0, 3.4))
        ax2.bar(x - 0.19, et, 0.38, label="truth odometry", color="#1f77b4")
        ax2.bar(x + 0.19, ee, 0.38, label="EKF localisation", color="#d62728")
        for xi, (a_, b_) in enumerate(zip(et, ee)):
            ax2.text(xi - 0.19, a_ + 0.02, f"{a_:.2f}", ha="center", fontsize=7)
            ax2.text(xi + 0.19, b_ + 0.02, f"{b_:.2f}", ha="center", fontsize=7)
        ax2.set_xticks(x)
        ax2.set_xticklabels(shapes)
        ax2.set_ylabel("cross-track RMS [m]")
        ax2.set_title("effect of localisation error on path-following accuracy", fontsize=10)
        ax2.grid(axis="y", alpha=0.3)
        ax2.legend(fontsize=8)
        fig2.tight_layout()
        bars = a.out.replace(".png", "_bars.png")
        fig2.savefig(bars, dpi=140)
        print(f"saved {bars}")


if __name__ == "__main__":
    main()
