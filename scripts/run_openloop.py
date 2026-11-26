"""开环校验：确认动力学模型的物理合理性（速度收敛、转向响应、侧滑）。

跑法：python3 scripts/run_openloop.py
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from auvsim.model import AUVModel, AUVParams, simulate_open_loop  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})


def steady_speed(m, T):
    """由阻尼方程反解稳态速度：T = -(X_u + X_uu|u|)u。"""
    p = m.p
    lo, hi = 0.0, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f = -(p.X_u + p.X_uu * mid) * mid
        if f < T:
            lo = mid
        else:
            hi = mid
    if T == 0.0:
        return 0.0
    return 0.5 * (lo + hi) if T > 0 else -steady_speed(m, -T)


def main():
    params = AUVParams()
    fig, ax = plt.subplots(2, 2, figsize=(10, 6), dpi=140)
    cases = [
        ("T=15 N", 15.0, 0.0),
        ("T=15 N, N=2 N·m", 15.0, 2.0),
        ("T=-5 N (astern)", -5.0, 0.0),
    ]
    for name, T, N in cases:
        log = simulate_open_loop(params=params, T=80.0, T_cmd=T, N_cmd=0.0,
                                 t_switch=0.0, N_after=N)
        t = log["t"]
        ax[0, 0].plot(t, log["u"], label=name)
        ax[0, 1].plot(t, log["r"], label=name)
        ax[1, 0].plot(t, np.rad2deg(log["psi"]), label=name)
        ax[1, 1].plot(t, log["v"], label=name)

    ax[0, 0].set(title="surge speed u", xlabel="t [s]", ylabel="m/s")
    ax[0, 1].set(title="yaw rate r", xlabel="t [s]", ylabel="rad/s")
    ax[1, 0].set(title="heading psi", xlabel="t [s]", ylabel="deg")
    ax[1, 1].set(title="sway speed v (sideslip)", xlabel="t [s]", ylabel="m/s")
    for a in ax.ravel():
        a.legend(fontsize=7)
    fig.tight_layout()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, "figures", "openloop_response.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    print("saved:", out)

    m = AUVModel(params)
    print("\nT [N]   u_ss [m/s]")
    for T in [-5, 0, 5, 10, 15, 20, 25, 30]:
        print(f"{T:6.1f}   {steady_speed(m, T):8.3f}")
    print(f"\ntrim thrust for u=1.2 m/s: {m.trim_thrust(1.2):.2f} N")
    print(f"trim thrust for u=1.5 m/s: {m.trim_thrust(1.5):.2f} N")


if __name__ == "__main__":
    main()
