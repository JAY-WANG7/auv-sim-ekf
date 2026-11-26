"""评价指标：跟踪精度、任务完成率、控制平滑性、估计精度、滤波一致性。"""
from __future__ import annotations

import numpy as np

_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy 2.x 改名


def _rmse(a):
    a = np.asarray(a, float)
    return float(np.sqrt(np.mean(a ** 2)))


def tracking_metrics(log: dict, t_settle: float = 20.0) -> dict:
    e = np.asarray(log["e"], float)
    psi = np.asarray(log["psi"], float)
    psi_d = np.asarray(log["psi_d"], float)
    e_psi = (psi_d - psi + np.pi) % (2 * np.pi) - np.pi

    s = np.asarray(log["s"], float)
    L = float(log["path_len"])
    T = np.asarray(log["T_cmd"], float)
    N = np.asarray(log["N_cmd"], float)
    u = np.asarray(log["u"], float)
    dt = float(np.median(np.diff(log["t"]))) if len(log["t"]) > 2 else 0.01
    ctrl_dt = float(log.get("ctrl_dt", dt))
    n_ctrl = max(int(round(ctrl_dt / dt)), 1)

    t_arr = np.asarray(log["t"], float)
    ss = t_arr >= t_settle          # 稳态段：排除初始 3 m 横向偏差的收敛过程
    e_ss = e[ss] if ss.any() else e
    epsi_ss = e_psi[ss] if ss.any() else e_psi

    m = dict(
        xtrack_rmse=_rmse(e),
        xtrack_rmse_ss=_rmse(e_ss),
        xtrack_max=float(np.max(np.abs(e))),
        xtrack_max_ss=float(np.max(np.abs(e_ss))),
        xtrack_p95=float(np.percentile(np.abs(e), 95)),
        heading_rmse=float(np.rad2deg(_rmse(e_psi))),
        heading_rmse_ss=float(np.rad2deg(_rmse(epsi_ss))),
        heading_max_deg=float(np.rad2deg(np.max(np.abs(e_psi)))),
        progress=float(np.clip(s.max() / max(L, 1e-9), 0, 1.2)),
        length_m=L,
        # 控制平滑性：相邻控制量变化率的 RMS（越小越平滑）
        thrust_rate=_rmse(np.diff(T, n_ctrl) / (n_ctrl * dt)),
        moment_rate=_rmse(np.diff(N, n_ctrl) / (n_ctrl * dt)),
        thrust_rms=_rmse(T),
        moment_rms=_rmse(N),
        energy=float(_trapz(np.abs(T * u), dx=dt)),
        mean_speed=float(np.mean(u)),
    )
    return m


def estimation_metrics(log: dict) -> dict:
    ex, ey = np.asarray(log["ex"]), np.asarray(log["ey"])
    epsi = np.asarray(log["epsi"])
    sx, sy, spsi = np.asarray(log["sx"]), np.asarray(log["sy"]), np.asarray(log["spsi"])
    pos_err = np.hypot(ex, ey)
    cover = np.mean(pos_err <= 3.0 * np.maximum(np.hypot(sx, sy), 1e-6))
    return dict(
        pos_rmse=float(np.sqrt(np.mean(ex ** 2 + ey ** 2))),
        pos_max=float(pos_err.max()),
        yaw_rmse_deg=float(np.rad2deg(np.sqrt(np.mean(epsi ** 2)))),
        vel_rmse=float(np.sqrt(np.mean(np.asarray(log["eu"]) ** 2
                                       + np.asarray(log["ev"]) ** 2))),
        within_3sigma=float(cover),
        mean_sigma_pos=float(np.mean(np.hypot(sx, sy))),
    )


def format_report(tm: dict, em: dict, nis: dict) -> str:
    lines = [
        "── 跟踪性能（全程 / 稳态 t>20 s）───────",
        f"  横向误差 RMS      : {tm['xtrack_rmse']:.3f} / {tm['xtrack_rmse_ss']:.3f} m",
        f"  横向误差 max      : {tm['xtrack_max']:.3f} / {tm['xtrack_max_ss']:.3f} m",
        f"  横向误差 p95      : {tm['xtrack_p95']:.3f} m",
        f"  航向误差 RMS      : {tm['heading_rmse']:.2f} / {tm['heading_rmse_ss']:.2f} deg",
        f"  航程完成度        : {tm['progress'] * 100:.1f} %  ({tm['length_m']:.0f} m)",
        f"  平均航速          : {tm['mean_speed']:.2f} m/s",
        "── 控制平滑性 ───────────────────────────",
        f"  推力变化率 RMS    : {tm['thrust_rate']:.2f} N/s",
        f"  力矩变化率 RMS    : {tm['moment_rate']:.2f} N·m/s",
        f"  推力 RMS          : {tm['thrust_rms']:.2f} N",
        f"  力矩 RMS          : {tm['moment_rms']:.2f} N·m",
        f"  推进能耗          : {tm['energy']:.0f} J",
        "── 状态估计 ─────────────────────────────",
        f"  位置 RMSE         : {em['pos_rmse']:.3f} m",
        f"  航向 RMSE         : {em['yaw_rmse_deg']:.2f} deg",
        f"  速度 RMSE         : {em['vel_rmse']:.3f} m/s",
        f"  3σ 覆盖率         : {em['within_3sigma'] * 100:.1f} %  (理想 ≈ 99.7%)",
        "── 滤波器一致性 (NIS 均值，理想 ≈ 1) ─────",
        "  " + "  ".join(f"{k}={v:.2f}" for k, v in nis.items() if np.isfinite(v)),
    ]
    return "\n".join(lines)
