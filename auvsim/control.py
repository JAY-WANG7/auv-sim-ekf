"""路径跟踪控制器：LOS 制导 + 航向/速度双回路 + 侧滑补偿。

为什么用“级联”而不是单层 PID
----------------------------
欠驱动 AUV 没有横向推力，转弯时必然侧滑 v ≠ 0，导致“艏向 ≠ 航迹角”。
若直接让艏向跟踪 LOS 给出的期望航迹角，稳态下会有一个恒定横向偏差；
再叠加执行器滞后，单层 PID 很容易在 e 较大时饱和振荡（实测确实会）。

因此分成两级：
    外环（制导）：LOS 给出 ψ_d，再加侧滑补偿得到 ψ_ref
    内环（艏向）：r_cmd = k_psi · e_ψ，力矩 N = N_hold(r_cmd) + k_r · (r_cmd − r)

其中 N_hold(r) = (|N_r| + |N_rr|·|r|)·r 是模型里维持偏航角速度所需的力矩，
作为前馈可以显著减小内环的积分负担。r 由陀螺直接测得，噪声小。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ControlGains:
    # 速度环（PI + trim 前馈）
    kp_u: float = 12.0
    ki_u: float = 2.0
    # 外环：航向误差 → 期望偏航角速度
    k_psi: float = 0.9          # [1/s]
    r_max: float = 0.25         # [rad/s] 期望角速度限幅（满舵约 0.26 rad/s）
    # 内环：角速度误差 → 力矩
    k_r: float = 4.0            # [N·m/(rad/s)]
    # 侧滑补偿
    k_beta: float = 1.0
    # 转弯减速
    k_slow: float = 0.3
    # 积分限幅
    i_u_limit: float = 4.0
    # 测量低通（DVL/陀螺有噪声，直接进 PID 会让推力抖，实际系统都会滤波）
    fc_meas: float = 1.2        # [Hz]
    # 控制量速率限制，模拟推进器/舵机的实际响应
    slew_T: float = 12.0        # [N/s]
    slew_N: float = 2.5         # [N·m/s]


def wrap_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class PathFollowingController:
    def __init__(self, gains: ControlGains | None = None,
                 u_cruise: float = 1.2, T_max: float = 30.0,
                 T_min: float = -10.0, N_max: float = 3.0,
                 N_r: float = -6.0, N_rr: float = -4.0, trim_fn=None):
        self.g = gains or ControlGains()
        self.u_cruise = u_cruise
        self.T_max, self.T_min, self.N_max = T_max, T_min, N_max
        self.N_r, self.N_rr = N_r, N_rr
        self.trim_fn = trim_fn or (lambda u: 0.0)
        self.i_u = 0.0
        self._u = self._v = self._r = None
        self._T_prev = self._N_prev = None
        self.last = dict(T=0.0, N=0.0, psi_d=0.0, psi_ref=0.0, e=0.0, beta=0.0,
                         u_d=u_cruise, s=0.0, r_cmd=0.0)

    def reset(self):
        self.i_u = 0.0
        self._u = self._v = self._r = None
        self._T_prev = self._N_prev = None

    def n_hold(self, r: float) -> float:
        """维持偏航角速度 r 所需的力矩（模型阻尼项的逆）。"""
        return (abs(self.N_r) + abs(self.N_rr) * abs(r)) * r

    # ------------------------------------------------------------------ #
    def __call__(self, est: dict, psi_d: float, e: float, s: float,
                 dt: float) -> tuple[float, float]:
        g = self.g

        # ---- 测量低通（一阶，截止 fc_meas）----
        a = 1.0 - np.exp(-2.0 * np.pi * g.fc_meas * dt)
        if self._u is None:
            self._u, self._v, self._r = est["u"], est["v"], est["r"]
        else:
            self._u += a * (est["u"] - self._u)
            self._v += a * (est["v"] - self._v)
            self._r += a * (est["r"] - self._r)
        u, v, r = self._u, self._v, self._r
        psi = est["psi"]

        # ---- 侧滑补偿：把“期望航迹角”换算成“期望艏向” ----
        beta = np.arctan2(v, max(abs(u), 0.1)) if abs(u) > 0.1 else 0.0
        psi_ref = wrap_pi(psi_d - g.k_beta * beta)
        e_psi = wrap_pi(psi_ref - psi)

        # ---- 转弯减速：航向误差大时先降速 ----
        u_d = self.u_cruise * (1.0 - g.k_slow * min(abs(e_psi), 1.0))

        # ---- 速度 PI ----
        e_u = u_d - u
        self.i_u = float(np.clip(self.i_u + e_u * dt, -g.i_u_limit, g.i_u_limit))
        T = self.trim_fn(u_d) + g.kp_u * e_u + g.ki_u * self.i_u

        # ---- 艏向级联：外环给角速度指令，内环给力矩 ----
        r_cmd = float(np.clip(g.k_psi * e_psi, -g.r_max, g.r_max))
        N = self.n_hold(r_cmd) + g.k_r * (r_cmd - r)

        # ---- 速率限制 ----
        if self._T_prev is not None:
            T = float(np.clip(T, self._T_prev - g.slew_T * dt, self._T_prev + g.slew_T * dt))
            N = float(np.clip(N, self._N_prev - g.slew_N * dt, self._N_prev + g.slew_N * dt))

        # ---- 饱和 + 抗积分饱和 ----
        T_sat = float(np.clip(T, self.T_min, self.T_max))
        N_sat = float(np.clip(N, -self.N_max, self.N_max))
        self._T_prev, self._N_prev = T_sat, N_sat
        if T_sat != T:
            self.i_u -= (T - T_sat) / max(g.ki_u, 1e-6) * 0.5

        self.last = dict(T=T_sat, N=N_sat, psi_d=psi_d, psi_ref=psi_ref,
                         e=e, beta=beta, u_d=u_d, s=s, r_cmd=r_cmd)
        return T_sat, N_sat
