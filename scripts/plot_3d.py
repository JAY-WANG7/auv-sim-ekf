"""把一次 Stonefish 航线实验画成真三维图（含深度），离线出图用。

为什么需要它
------------
RViz 的顶视图（TopDownOrtho）会把深度投影掉，只看得到"平面上走了个什么形状"。
这个脚本把 CSV 里的 depth 还原成 z，加上海底平面和深度-时间曲线，
适合放进论文的"三维轨迹"那一节——不需要开仿真器，纯离线。

用法
----
    python3 scripts/plot_3d.py                                  # 默认 data/circle_track.csv
    python3 scripts/plot_3d.py data/circle_track.csv --seabed 30 --downsample 30
    python3 scripts/plot_3d.py circle_track.csv                 # 省掉 data/ 也能找到
    python3 scripts/plot_3d.py                                  # 找不到文件时会列出 data/ 里现成的

CSV 由 ros2/path_follower_node.py --record 生成，只需要 t / x / y / depth 四列。
坐标：x=北、y=东、z=−depth（水面 0、向下为负），和 RViz 的 auv_viz 坐标系一致。
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def resolve(path):
    """把用户给的 CSV 路径解析成一个真实存在的文件。

    允许省略 data/ 前缀（写 circle_track.csv 就自动找 data/circle_track.csv），
    找不到时列出 data/ 里现有的记录，而不是抛一个只有一行信息的 FileNotFoundError。
    """
    p = pathlib.Path(path)
    if p.is_file():
        return p
    alt = pathlib.Path("data") / p.name
    if alt.is_file():
        print(f"[提示] {path} 不存在，改用 {alt}")
        return alt
    have = sorted(pathlib.Path("data").glob("*.csv")) if pathlib.Path("data").is_dir() else []
    lines = [f"找不到 CSV 文件：{path}"]
    if have:
        lines.append("data/ 目录里现有的实验记录：")
        lines += [f"    {h}" for h in have]
        lines.append("照这样写：python3 scripts/plot_3d.py data/<文件名>.csv")
    else:
        lines.append("data/ 目录也是空的 —— 先跑一次实验生成记录：")
        lines.append("    ./ros2/start_demo.sh line 25     # 会写 data/demo_line_track.csv")
    raise SystemExit("\n".join(lines))


def load(path):
    t, x, y, z = [], [], [], []
    for r in csv.DictReader(open(path)):
        if r.get("depth") in (None, "", "nan"):
            continue
        t.append(float(r["t"]))
        x.append(float(r["x"]))
        y.append(float(r["y"]))
        z.append(-float(r["depth"]))
    return np.array(t), np.array(x), np.array(y), np.array(z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="data/circle_track.csv",
                    help="跟踪节点 --record 写出的 CSV（可省略 data/ 前缀）")
    ap.add_argument("--seabed", type=float, default=30.0, help="海底深度 [m]")
    ap.add_argument("--downsample", type=int, default=20, help="每隔几个点取一个画")
    ap.add_argument("--out", default="figures/track_3d.png")
    a = ap.parse_args()

    src = resolve(a.csv)
    t, x, y, z = load(src)
    t = t - t[0]
    k = max(a.downsample, 1)
    xs, ys, zs = x[::k], y[::k], z[::k]

    fig = plt.figure(figsize=(11, 5.2))
    ax = fig.add_subplot(1, 2, 1, projection="3d")

    # 海底平面（半透明，当空间参照）
    m = 1.7 * max(np.ptp(xs), np.ptp(ys), 12.0)
    cx, cy = float(np.mean(xs)), float(np.mean(ys))
    gx, gy = np.meshgrid([cx - m, cx + m], [cy - m, cy + m])
    ax.plot_surface(gx, gy, np.full_like(gx, -a.seabed), color="#6b5b45", alpha=0.25,
                    linewidth=0)
    # 水面
    ax.plot_surface(gx, gy, np.zeros_like(gx), color="#2b6cb0", alpha=0.12, linewidth=0)

    ax.plot(xs, ys, zs, lw=2.0, color="#1f77b4", label="AUV track")
    ax.scatter([xs[0]], [ys[0]], [zs[0]], color="#2ca02c", s=45, label="start")
    ax.scatter([xs[-1]], [ys[-1]], [zs[-1]], color="#d62728", s=45, marker="s", label="end")
    # 每隔一段画一条"水面→艇体"的深度竖线
    for i in range(0, len(xs), max(len(xs) // 8, 1)):
        ax.plot([xs[i], xs[i]], [ys[i], ys[i]], [0.0, zs[i]], color="#17becf",
                lw=0.8, alpha=0.6)

    ax.set_xlabel("north x [m]")
    ax.set_ylabel("east y [m]")
    ax.set_zlabel("z [m]  (down < 0)")
    ax.set_title(f"3D track: {src}")
    ax.view_init(elev=22, azim=-58)
    ax.legend(loc="upper left", fontsize=8)

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(t[::k], -zs, lw=1.4, color="#2ca02c")
    ax2.axhline(-a.seabed, color="#6b5b45", ls="--", lw=1.0, label=f"seabed {-a.seabed:.0f} m")
    ax2.set_xlabel("t [s]")
    ax2.set_ylabel("depth [m]")
    ax2.set_title("depth versus time")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    fig.savefig(a.out, dpi=140)
    print(f"saved {a.out}")
    print(f"depth mean {(-z).mean():.2f} m, std {z.std():.2f} m, "
          f"range [{(-z).max():.1f}, {(-z).min():.1f}] m, pts {len(t)}")


if __name__ == "__main__":
    main()
