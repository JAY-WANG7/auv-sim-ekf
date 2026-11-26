"""水平面三自由度欠驱动 AUV 的参数、状态定义与动力学模型。

约定（与 Fossen《Handbook of Marine Craft》一致）
------------------------------------------------
* 世界系：x 向北（前），y 向东（右），ψ 自北顺时针为正。
* 机体系：x 向前（surge），y 向右（sway），r 绕 z 轴顺时针为正（右转为正）。
* 控制输入只有两个：纵向推力 T ∈ [0, T_max]（N），偏航力矩 N ∈ [-N_max, N_max]（N·m）。
  没有横向（sway）独立执行器 —— 这正是“欠驱动”的含义，横向力只能靠转向产生的
  侧滑（sideslip）间接得到。

动力学（Fossen 6.7 节，去掉横滚/俯仰/升沉）
------------------------------------------------
    η̇ = R(ψ) ν
    M ν̇ + C(ν) ν + D(ν) ν = τ + τ_env

    M = diag(m - X_u̇, m - Y_v̇, I_z - N_ṙ)
    C(ν) = [[0, 0, -m22 v],
            [0, 0,  m11 u],
            [m22 v, -m11 u, 0]]
    D(ν) = -diag(X_u + X_|u|u |u|, Y_v + Y_|v|v |v|, N_r + N_|r|r |r|)

所有水动力系数都取负号（阻力方向与运动相反），M 中的附加质量本身也是负的，
所以要写成 m - X_u̇。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np


@dataclass
class AUVParams:
    """REMUS-100 量级的公开水动力系数（Prestero, 2001），并做了适度调整。

    调整原则：巡航速度 1.2~1.5 m/s 时推力约 10~20 N，最大推力 30 N 对应约 2.1 m/s；
    满舵偏航力矩 3 N·m 对应稳态回转角速度约 0.4 rad/s（回转半径 3~4 m）。
    """

    # ---- 刚体惯性 ----
    m: float = 30.48          # 质量 [kg]
    Iz: float = 3.45          # 绕 z 轴转动惯量 [kg·m²]

    # ---- 附加质量（负值）----
    X_udot: float = -0.93     # [kg]
    Y_vdot: float = -35.5     # [kg]
    N_rdot: float = -4.88     # [kg·m²]

    # ---- 阻尼（线性 + 二次，负值）----
    X_u: float = -3.0         # [kg/s]
    X_uu: float = -5.0        # [kg/m]
    Y_v: float = -80.0        # [kg/s]
    Y_vv: float = -60.0       # [kg/m]
    N_r: float = -6.0         # [kg·m²/s]
    N_rr: float = -4.0        # [kg·m²]
    # 交叉流项：“侧滑角 u·v”引起的水动力/力矩，即风标稳定性（weathercock）。
    # 缺少 N_uv 时，Munk 力矩 (m22−m11)·u·v 会让艇横甩自旋（实测会一直转圈），
    # 因此必须有 N_uv 抵消它。N_uv > (m22−m11) 才能保证横向扰动收敛。
    Y_uv: float = -60.0       # [kg/m]
    N_uv: float = 50.0        # [kg·m]，正值 = 风标恢复力矩

    # ---- 执行器约束 ----
    T_max: float = 30.0       # 最大纵向推力 [N]
    T_min: float = -10.0      # 反向推力（倒车）[N]
    N_max: float = 3.0        # 最大偏航力矩 [N·m]
    tau_thrust: float = 0.20  # 推力一阶滞后时间常数 [s]（螺旋桨/电机响应）

    # ---- 环境 ----
    current_speed: float = 0.0     # 海流速度 [m/s]
    current_dir: float = 0.0       # 海流去向 [rad]，自北顺时针

    # ---- 数值 ----
    dt: float = 0.01          # 积分步长 [s]

    # ---- 派生量 ----
    @property
    def m11(self) -> float:
        return self.m - self.X_udot

    @property
    def m22(self) -> float:
        return self.m - self.Y_vdot

    @property
    def m33(self) -> float:
        return self.Iz - self.N_rdot

    def as_dict(self) -> dict:
        d = asdict(self)
        d.update(m11=self.m11, m22=self.m22, m33=self.m33)
        return d


# 状态向量布局：z = [x, y, psi, u, v, r, T, Nm]
IDX = dict(x=0, y=1, psi=2, u=3, v=4, r=5, T=6, Nm=7)
NX = 8


def wrap_pi(a):
    """把角度折到 (-pi, pi]。"""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class AUVModel:
    """三自由度欠驱动 AUV 的数值模型（RK4 积分 + 一阶推力滞后）。"""

    def __init__(self, params: AUVParams | None = None):
        self.p = params or AUVParams()

    # ------------------------------------------------------------------ #
    # 连续时间导数
    # ------------------------------------------------------------------ #
    def f(self, z: np.ndarray, T_cmd: float, N_cmd: float, current=None) -> np.ndarray:
        p = self.p
        x, y, psi, u, v, r, T, Nm = z

        c, s = np.cos(psi), np.sin(psi)

        # 相对流速（机体系）。海流以世界系给出，转到机体系后从 ν 中减去。
        if current is None:
            uc = vc = 0.0
        else:
            uc_w, vc_w = current
            uc = c * uc_w + s * vc_w
            vc = -s * uc_w + c * vc_w

        ur, vr = u - uc, v - vc

        # 科里奥利-向心力
        Cv = np.array([
            -p.m22 * vr * r,
            p.m11 * ur * r,
            p.m22 * vr * ur - p.m11 * ur * vr,
        ])
        # 阻尼（相对流速）
        Dv = np.array([
            -(p.X_u + p.X_uu * abs(ur)) * ur,
            -(p.Y_v + p.Y_vv * abs(vr)) * vr - p.Y_uv * ur * vr,
            -(p.N_r + p.N_rr * abs(r)) * r - p.N_uv * ur * vr,
        ])
        tau = np.array([T, 0.0, Nm])

        nu_dot = (tau - Cv - Dv) / np.array([p.m11, p.m22, p.m33])

        dz = np.empty(NX)
        dz[IDX["x"]] = c * u - s * v
        dz[IDX["y"]] = s * u + c * v
        dz[IDX["psi"]] = r
        dz[IDX["u"]], dz[IDX["v"]], dz[IDX["r"]] = nu_dot
        # 执行器一阶滞后
        dz[IDX["T"]] = (T_cmd - T) / p.tau_thrust
        dz[IDX["Nm"]] = (N_cmd - Nm) / p.tau_thrust
        return dz

    # ------------------------------------------------------------------ #
    # 一步 RK4
    # ------------------------------------------------------------------ #
    def step(self, z, T_cmd, N_cmd, dt=None, current=None):
        dt = dt or self.p.dt
        k1 = self.f(z, T_cmd, N_cmd, current)
        k2 = self.f(z + 0.5 * dt * k1, T_cmd, N_cmd, current)
        k3 = self.f(z + 0.5 * dt * k2, T_cmd, N_cmd, current)
        k4 = self.f(z + dt * k3, T_cmd, N_cmd, current)
        z = z + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        z[IDX["psi"]] = wrap_pi(z[IDX["psi"]])
        # 执行器饱和（防止数值上冲出物理约束）
        z[IDX["T"]] = np.clip(z[IDX["T"]], self.p.T_min, self.p.T_max)
        z[IDX["Nm"]] = np.clip(z[IDX["Nm"]], -self.p.N_max, self.p.N_max)
        return z

    # ------------------------------------------------------------------ #
    # 工具
    # ------------------------------------------------------------------ #
    def neutral_state(self, x=0.0, y=0.0, psi=0.0, u=0.0) -> np.ndarray:
        z = np.zeros(NX)
        z[IDX["x"]], z[IDX["y"]], z[IDX["psi"]], z[IDX["u"]] = x, y, psi, u
        return z

    def trim_thrust(self, u_des: float) -> float:
        """稳态匀速 u_des 所需的推力（用于初始化，省掉一段加速过程）。"""
        p = self.p
        return -(p.X_u + p.X_uu * abs(u_des)) * u_des


def simulate_open_loop(params=None, T=60.0, T_cmd=15.0, N_cmd=0.0,
                       u0=0.0, dt=0.01, t_switch=30.0, N_after=2.0):
    """基础算例：先直线加速，再满舵转向。返回时间序列。"""
    model = AUVModel(params)
    z = model.neutral_state(u=u0)
    n = int(T / dt)
    log = {k: np.zeros(n) for k in ["t", "x", "y", "psi", "u", "v", "r", "T", "Nm"]}
    for i in range(n):
        t = i * dt
        Tc = T_cmd
        Nc = N_after if t >= t_switch else N_cmd
        for k in ["x", "y", "psi", "u", "v", "r", "T", "Nm"]:
            log[k][i] = z[IDX[k]]
        log["t"][i] = t
        z = model.step(z, Tc, Nc, dt)
    return log
