"""出图：轨迹 + 跟踪误差 + 控制量 + 估计误差。全部英文标签（避免中文字体缺失）。"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STYLE = dict(figsize=(11, 7), dpi=140)
plt.rcParams.update({
    "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
    "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.axisbelow": True, "savefig.bbox": "tight",
})


def plot_overview(log: dict, path: str, title: str = "AUV path following") -> str:
    t = np.asarray(log["t"])
    fig, ax = plt.subplots(2, 2, **STYLE)

    # (a) 轨迹
    a = ax[0, 0]
    a.plot(log["path_pts"][:, 0], log["path_pts"][:, 1], "k--", lw=1.2, label="desired path")
    a.plot(log["x"], log["y"], lw=1.4, label="true trajectory")
    a.plot(log["px"], log["py"], lw=0.8, alpha=0.75, label="EKF estimate")
    a.plot(log["x"][0], log["y"][0], "go", ms=5, label="start")
    a.set_xlabel("x [m]"); a.set_ylabel("y [m]"); a.set_aspect("equal", adjustable="datalim")
    a.set_title("(a) Top view trajectory"); a.legend(loc="best")

    # (b) 横向误差
    a = ax[0, 1]
    a.plot(t, log["e"], lw=1.1)
    a.axhline(0, color="k", lw=0.6)
    a.set_xlabel("t [s]"); a.set_ylabel("cross-track e [m]")
    a.set_title("(b) Cross-track error")

    # (c) 航向角
    a = ax[1, 0]
    epsi = np.rad2deg((np.asarray(log["psi_d"]) - np.asarray(log["psi"]) + np.pi) % (2 * np.pi) - np.pi)
    a.plot(t, epsi, lw=1.0, label="heading error")
    a.plot(t, np.rad2deg(log["psi"]), lw=0.8, alpha=0.7, label="psi (true)")
    a.set_xlabel("t [s]"); a.set_ylabel("deg"); a.set_title("(c) Heading")
    a.legend(loc="best")

    # (d) 控制量
    a = ax[1, 1]
    a.plot(t, log["T_cmd"], lw=1.0, label="thrust T [N]")
    a.set_xlabel("t [s]"); a.set_ylabel("T [N]")
    a2 = a.twinx(); a2.plot(t, log["N_cmd"], "C1", lw=0.9, label="moment N [Nm]")
    a2.set_ylabel("N [N·m]"); a.grid(False)
    a.set_title("(d) Control effort")
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="best")

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_estimation(log: dict, path: str, title: str = "State estimation (EKF)") -> str:
    t = np.asarray(log["t"])
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), dpi=140, sharex=True)

    # 位置误差 + 3σ
    err = np.hypot(log["ex"], log["ey"])
    sig = np.hypot(log["sx"], log["sy"])
    a = ax[0]
    a.plot(t, err, lw=1.0, label="position error")
    a.plot(t, 3 * sig, "r--", lw=0.9, label=r"$3\sigma$ bound")
    a.set_ylabel("pos error [m]"); a.set_title(f"(a) {title}: position"); a.legend(loc="best")

    # 航向误差 + 3σ
    a = ax[1]
    a.plot(t, np.rad2deg(log["epsi"]), lw=1.0, label="heading error")
    a.plot(t, np.rad2deg(3 * log["spsi"]), "r--", lw=0.9, label=r"$3\sigma$")
    a.set_ylabel("heading [deg]"); a.set_title("(b) heading"); a.legend(loc="best")

    # 速度误差
    a = ax[2]
    a.plot(t, log["eu"], lw=0.9, label="u error")
    a.plot(t, log["ev"], lw=0.9, label="v error")
    a.plot(t, 3 * log["su"], "r--", lw=0.7)
    a.set_xlabel("t [s]"); a.set_ylabel("velocity [m/s]")
    a.set_title("(c) surge / sway"); a.legend(loc="best")

    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return path


def plot_quality_grid(results: dict, path: str) -> str:
    """results: {工况名: log}，对比不同观测质量下的跟踪误差。"""
    n = len(results)
    fig, ax = plt.subplots(1, max(n, 1), figsize=(4.2 * max(n, 1), 3.4), dpi=140,
                           sharey=True, squeeze=False)
    for k, (name, log) in enumerate(results.items()):
        a = ax[0, k]
        a.plot(log["path_pts"][:, 0], log["path_pts"][:, 1], "k--", lw=0.9)
        a.plot(log["x"], log["y"], lw=1.1)
        a.set_title(name); a.set_xlabel("x [m]")
        if k == 0:
            a.set_ylabel("y [m]")
        a.set_aspect("equal", adjustable="datalim")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return path
