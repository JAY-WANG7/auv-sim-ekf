"""把 train_sac.py 的 train_log.csv 画成训练曲线（回报 / 成功率 / 回合长度）。"""
from __future__ import annotations

import argparse
import csv
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")


def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items() if k != "fail"})
    return rows


def smooth(x, k=20):
    if len(x) < k:
        return np.asarray(x, float)
    return np.convolve(x, np.ones(k) / k, mode="valid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="*", default=glob.glob(os.path.join(ROOT, "runs/*/train_log.csv")))
    ap.add_argument("--out", default=os.path.join(FIG, "sac_training.png"))
    args = ap.parse_args()
    if not args.logs:
        print("没有找到 train_log.csv，先跑 scripts/train_sac.py")
        return

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), dpi=140)
    for path in args.logs:
        rows = load(path)
        if not rows:
            continue
        name = os.path.basename(os.path.dirname(path))
        st = np.array([r["step"] for r in rows])
        ret = np.array([r["ret"] for r in rows])
        ln = np.array([r["len"] for r in rows])
        succ = np.array([r["success"] for r in rows])
        ax[0].plot(st, ret, lw=0.6, alpha=0.35, color="C0")
        sm = smooth(ret)
        ax[0].plot(st[len(st) - len(sm):], sm, lw=1.8, label=name)
        ssm = smooth(succ * 100, 10)
        ax[1].plot(st[len(st) - len(ssm):], ssm, lw=1.8, label=name)
        ax[2].plot(st, ln, lw=0.8, alpha=0.6, label=name)
    ax[0].set(xlabel="environment steps", ylabel="episode return", title="(a) return (raw + moving avg)")
    ax[1].set(xlabel="environment steps", ylabel="success rate [%]", title="(b) success rate (moving avg, %)")
    ax[1].set_ylim(-2, 102)
    ax[2].set(xlabel="environment steps", ylabel="episode length [steps]", title="(c) episode length")
    for a in ax:
        a.grid(alpha=0.3); a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"图已保存: {args.out}")


if __name__ == "__main__":
    main()
