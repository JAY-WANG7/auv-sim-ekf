"""把 ros2/path_follower_node.py --record 生成的 CSV 画成 Stonefish 闭环复核图。"""
from __future__ import annotations
import argparse, csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(ROOT, "data", "stonefish_track.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "figures", "stonefish_track.png"))
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.csv)))
    d = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    t = d["t"] - d["t"][0]

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8), dpi=140)
    ax[0].plot(d["x"], d["y"], lw=1.6, label="AUV trajectory (Stonefish)")
    ax[0].plot(d["x"][:1], d["y"][:1], "go", ms=6, label="start")
    ax[0].plot(d["x"][-1:], d["y"][-1:], "rs", ms=6, label="end")
    ax[0].set(xlabel="x [m]", ylabel="y [m]", title="(a) top view (compass frame)")
    ax[0].axis("equal"); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)

    ax[1].plot(t, d["e"], lw=1.2, color="C3")
    ax[1].axhline(0, color="k", lw=.6)
    ax[1].set(xlabel="t [s]", ylabel="cross-track error e [m]",
              title="(b) cross-track error (true projection)")
    ax[1].grid(alpha=.3)

    ax[2].plot(t, d["u"], lw=1.2, label="surge speed u [m/s]", color="C0")
    ax[2].plot(t, d["depth"], lw=1.2, label="depth [m]", color="C2")
    ax[2].set(xlabel="t [s]", title="(c) speed and depth hold")
    ax[2].grid(alpha=.3); ax[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(args.out)
    # 打印指标
    print(f"cross-track RMS = {np.sqrt(np.mean(d['e']**2)):.3f} m, "
          f"max |e| = {np.max(np.abs(d['e'])):.3f} m")
    print(f"mean speed = {np.nanmean(d['u']):.3f} m/s, "
          f"depth = {np.nanmean(d['depth']):.2f} ± {np.nanstd(d['depth']):.2f} m")
    print(f"图已保存: {args.out}")


if __name__ == "__main__":
    main()
