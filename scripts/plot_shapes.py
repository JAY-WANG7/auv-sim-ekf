"""把多次 Stonefish 航线实验的 CSV 画成一张对比图（俯视轨迹并排）。

用法
----
    python3 scripts/plot_shapes.py                                     # 默认画 data/ 下的三种航线
    python3 scripts/plot_shapes.py data/arc_track.csv data/sine_track.csv

每个 CSV 由 ros2/path_follower_node.py --record 生成，列：
    t, x, y, course_deg, psi_d_deg, e, s, u, r, depth, port, starboard, heave

图里只画"走到航线终点之前"的部分（s ≤ 该次航线的总弧长），
因为走完终点后控制器没有航线可跟，误差会自然变大，混进去会污染指标。
"""
from __future__ import annotations

import csv
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT = [
    ("line 40 m", "data/stonefish_track.csv", 40.0),
    ("arc R=12 / 120deg", "data/arc_track.csv", 25.1),
    ("circle R=15", "data/circle_track.csv", 94.2),
    ("sine 80 m", "data/sine_track.csv", 80.0),
]


def load(path, s_max):
    rows = list(csv.DictReader(open(path)))
    rows = [r for r in rows if float(r["s"]) <= s_max]
    x = [float(r["y"]) for r in rows]      # 罗盘系 y（东）→ 横轴
    y = [float(r["x"]) for r in rows]      # 罗盘系 x（北）→ 纵轴
    e = [float(r["e"]) for r in rows]
    u = [float(r["u"]) for r in rows]
    return x, y, e, u


def main():
    args = sys.argv[1:]
    if args:
        items = [(os.path.basename(p), p, 1e9) for p in args]
    else:
        items = [it for it in DEFAULT if os.path.exists(it[1])]

    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=(5.0 * n, 4.6), squeeze=False)
    for ax, (title, path, s_max) in zip(axes[0], items):
        x, y, e, u = load(path, s_max)
        ax.plot(x, y, lw=1.4, color="#3b7dd8")
        ax.plot(x[0], y[0], "o", ms=6, color="#2ca02c", label="start")
        ax.plot(x[-1], y[-1], "s", ms=6, color="#d62728", label="end")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("east y [m]")
        ax.set_ylabel("north x [m]")
        rms = math.sqrt(sum(v * v for v in e) / len(e))
        ax.set_title(f"{title}\nRMS {rms:.3f} m, mean u {sum(u)/len(u):.2f} m/s")
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    fig.suptitle("Stonefish closed-loop path following (truth odometry)", fontsize=12)
    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    out = "figures/stonefish_shapes.png"
    fig.savefig(out, dpi=140)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
