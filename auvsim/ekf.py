"""9 状态扩展卡尔曼滤波（EKF）：IMU + DVL + 罗盘 + 稀疏位置修正。

为什么是这 9 个状态
------------------
    x = [x, y, ψ, u, v, r, b_g, b_u, b_v]

* (x, y, ψ)  ：位置与航向，航迹跟踪直接要用的量；
* (u, v, r)  ：机体系速度，控制器做推力分配和侧滑补偿要用；
* b_g        ：陀螺零偏（rad/s），缓慢随机游走；
* b_u, b_v   ：DVL 速度偏差（m/s），主要来自标度因数误差和对底失锁。

过程模型用“匀速 + 匀角速度”（CV/CT）近似：
    ψ̇ = r,  ẋ = u cosψ − v sinψ,  ẏ = u sinψ + v cosψ,  u̇ = v̇ = ṙ = 0
速度和角速度靠随机游走过程噪声描述，由 DVL / 陀螺的观测把它们“拉住”。

为什么不用加速度计积分
----------------------
低成本 MEMS 加速度计的零偏（mg 量级）二次积分后位置误差按 t³ 增长，
3 分钟就能漂出几百米，反而比 DVL 航位推算差。所以这里只用陀螺做姿态传播、
DVL 做速度观测，加速度计仅用于后续的姿态/故障诊断扩展。这是低成本 AUV
导航的常规做法，也是论文里需要明确交代的建模假设。

测量
----
    z_gyro = r + b_g              （100 Hz）
    z_dvl  = [u + b_u, v + b_v]   （8 Hz，丢帧时不更新）
    z_comp = ψ                    （10 Hz）
    z_pos  = [x, y]               （1 Hz，USBL/GPS，可能整段中断）

一致性检查
----------
每次更新都算 NIS = νᵀ S⁻¹ ν，超过 χ² 门限就丢弃该帧（野值抑制），
并统计各传感器的 NIS 均值，用来判断 R 给得是否合理（≈1 才一致）。
"""
from __future__ import annotations

import numpy as np

from .model import wrap_pi

# 状态下标
SX, SY, SPSI, SU, SV, SR, SBG, SBU, SBV = range(9)
NS = 9

# χ²(0.999) 门限
_CHI2_999 = {1: 10.83, 2: 13.82, 3: 16.27}


class EKF:
    def __init__(self, x0=None, P0=None, q=None, r=None, gate=True):
        self.x = np.zeros(NS) if x0 is None else np.asarray(x0, float).copy()
        self.P = np.diag([
            4.0, 4.0, np.deg2rad(5.0) ** 2,
            0.09, 0.09, 0.01,
            np.deg2rad(1.0) ** 2, 0.005 ** 2, 0.005 ** 2,
        ]) if P0 is None else np.asarray(P0, float).copy()

        # 过程噪声谱密度（每秒），单位：(状态单位)²/s
        self.q = np.array([
            2e-4, 2e-4, 1e-8,        # x, y, psi
            0.05, 0.05, 0.02,        # u, v, r
            1e-9, 1e-7, 1e-7,        # b_g, b_u, b_v
        ]) if q is None else np.asarray(q, float)

        # 观测噪声（默认中等质量传感器；实际应由 datasheet 标定）
        self.r = dict(
            gyro=(np.deg2rad(0.5)) ** 2,
            compass=(np.deg2rad(2.0)) ** 2,
            dvl=0.02 ** 2,
            pos=1.5 ** 2,
        ) if r is None else r

        self.gate = gate
        self.nis = {k: [] for k in ("gyro", "compass", "dvl", "pos")}
        self.rejected = {k: 0 for k in ("gyro", "compass", "dvl", "pos")}
        self.n_updates = {k: 0 for k in ("gyro", "compass", "dvl", "pos")}

    @classmethod
    def for_sensors(cls, sc, **kw) -> "EKF":
        """按（仿真用的）传感器噪声标定 R：真实系统里这一步就是 datasheet/标定。"""
        r = dict(
            gyro=(np.deg2rad(0.5)) ** 2 if sc.gyro_noise <= 0 else sc.gyro_noise ** 2,
            compass=np.deg2rad(sc.compass_noise_deg) ** 2,
            dvl=sc.dvl_noise ** 2,
            pos=sc.usbl_noise ** 2,
        )
        return cls(r=r, **kw)

    # ------------------------------------------------------------------ #
    def predict(self, dt: float):
        x = self.x
        psi, u, v, r = x[SPSI], x[SU], x[SV], x[SR]
        c, s = np.cos(psi), np.sin(psi)

        # 状态传播
        x[SX] += (c * u - s * v) * dt
        x[SY] += (s * u + c * v) * dt
        x[SPSI] = wrap_pi(psi + r * dt)

        # 雅可比 F = I + A dt
        F = np.eye(NS)
        F[SX, SPSI] = -(s * u + c * v) * dt
        F[SX, SU] = c * dt
        F[SX, SV] = -s * dt
        F[SY, SPSI] = (c * u - s * v) * dt
        F[SY, SU] = s * dt
        F[SY, SV] = c * dt
        F[SPSI, SR] = dt

        Q = np.diag(self.q * dt)
        self.P = F @ self.P @ F.T + Q
        self._symmetrize()
        return self

    # ------------------------------------------------------------------ #
    def _symmetrize(self):
        self.P = 0.5 * (self.P + self.P.T)

    def _update(self, z, H, R, name):
        """通用 EKF 更新（Joseph 形式，保证 P 正定）。"""
        x, P = self.x, self.P
        y = np.atleast_1d(np.asarray(z, float) - H @ x)
        if name == "compass":
            y[0] = wrap_pi(y[0])
        S = H @ P @ H.T + R
        nis = float(y @ np.linalg.solve(S, y))
        n = y.size
        if self.gate and nis > _CHI2_999.get(n, 16.27):
            self.rejected[name] += 1
            return False

        K = P @ H.T @ np.linalg.inv(S)
        self.x = x + K @ y
        I_KH = np.eye(NS) - K @ H
        self.P = I_KH @ P @ I_KH.T + K @ R @ K.T
        self.x[SPSI] = wrap_pi(self.x[SPSI])
        self._symmetrize()

        self.nis[name].append(nis)
        self.n_updates[name] += 1
        return True

    # ------------------------------------------------------------------ #
    def update_gyro(self, gyro_r):
        H = np.zeros((1, NS))
        H[0, SR] = 1.0
        H[0, SBG] = 1.0
        return self._update([gyro_r], H, np.array([[self.r["gyro"]]]), "gyro")

    def update_compass(self, psi):
        H = np.zeros((1, NS))
        H[0, SPSI] = 1.0
        return self._update([psi], H, np.array([[self.r["compass"]]]), "compass")

    def update_dvl(self, u, v):
        H = np.zeros((2, NS))
        H[0, SU] = H[1, SV] = 1.0
        H[0, SBU] = H[1, SBV] = 1.0
        R = np.eye(2) * self.r["dvl"]
        return self._update([u, v], H, R, "dvl")

    def update_position(self, x, y):
        H = np.zeros((2, NS))
        H[0, SX] = H[1, SY] = 1.0
        R = np.eye(2) * self.r["pos"]
        return self._update([x, y], H, R, "pos")

    # ------------------------------------------------------------------ #
    @property
    def state(self) -> dict:
        x = self.x
        return dict(x=float(x[SX]), y=float(x[SY]), psi=float(x[SPSI]),
                    u=float(x[SU]), v=float(x[SV]), r=float(x[SR]),
                    bg=float(x[SBG]), bu=float(x[SBU]), bv=float(x[SBV]))

    @property
    def sigma(self) -> dict:
        d = np.sqrt(np.maximum(np.diag(self.P), 0.0))
        return dict(x=float(d[SX]), y=float(d[SY]), psi=float(d[SPSI]),
                    u=float(d[SU]), v=float(d[SV]), r=float(d[SR]))

    def uncertainty_features(self, t, t_last_fix) -> np.ndarray:
        """给强化学习策略的“不确定性特征”。

        显式把 EKF 协方差、定位中断时长、陀螺零偏估计暴露给策略，
        让策略能学会“估计不可信时保守一点”。
        """
        s = self.sigma
        return np.array([
            s["x"], s["y"], s["psi"], s["u"], s["v"], s["r"],
            min(t - t_last_fix, 60.0),
            float(np.hypot(s["x"], s["y"])),
        ], dtype=np.float32)
