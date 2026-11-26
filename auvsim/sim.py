"""闭环仿真：AUV 真实模型 → 传感器 → EKF → LOS + PID → 推力/力矩。

这个文件是“任务书里那个轻量化 Python 训练环境”的骨架：
* 现在跑的是传统控制器（EKF + LOS + PID），可以直接出图、出指标；
* 把控制器换成策略网络、把观测换成策略需要的观测，就是强化学习环境（见 env.py）；
* 同一套传感器/EKF 也可以对接 Stonefish 的真实传感器话题（见 ros2/ 目录）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .control import PathFollowingController, ControlGains
from .ekf import EKF
from .guidance import LOSGuidance, Path
from .model import AUVModel, AUVParams, IDX, NX, wrap_pi
from .sensors import SensorConfig, SensorModel


@dataclass
class SimConfig:
    T_task: float = 150.0          # 仿真时长 [s]
    dt: float = 0.01               # 物理/滤波步长 [s]
    control_rate: float = 20.0     # 控制器频率 [Hz]
    init_lateral_offset: float = 3.0   # 初始横向偏差 [m]（正 = 路径左侧）
    init_heading_offset_deg: float = 8.0
    u_cruise: float = 1.2          # 期望巡航速度 [m/s]
    use_truth: bool = False        # True = 控制器直接拿真值（作为“理想感知”上界）
    record_every: int = 1
    depth: float = 20.0            # 航行深度 [m]
    seabed_depth: float = 30.0     # 海底深度 [m]
    los_delta: float = 4.0         # LOS 前视距离 [m]，越小越贴线、越容易振荡
    los_ki: float = 0.01           # LOS 积分增益（抗常值侧向流）


class ClosedLoopSim:
    def __init__(self, path: Path, params: AUVParams | None = None,
                 sensor_cfg: SensorConfig | None = None,
                 gains: ControlGains | None = None,
                 cfg: SimConfig | None = None,
                 ekf: EKF | None = None):
        self.path = path
        self.cfg = cfg or SimConfig()
        self.params = params or AUVParams()
        self.sensor_cfg = sensor_cfg or SensorConfig()
        self.model = AUVModel(self.params)
        self.sensors = SensorModel(self.sensor_cfg)
        self.sensors.true_depth = self.cfg.depth
        self.sensors.altitude = self.cfg.seabed_depth - self.cfg.depth

        self.controller = PathFollowingController(
            gains, u_cruise=self.cfg.u_cruise,
            T_max=self.params.T_max, T_min=self.params.T_min,
            N_max=self.params.N_max, N_r=self.params.N_r,
            N_rr=self.params.N_rr, trim_fn=self.model.trim_thrust)
        self.los = LOSGuidance(delta=self.cfg.los_delta, k_i=self.cfg.los_ki)

        self.ekf = ekf or EKF()

    # ------------------------------------------------------------------ #
    def _initial_state(self):
        cfg = self.cfg
        p0 = self.path.pts[0]
        tan = self.path.tan[0]
        nrm = np.array([-tan[1], tan[0]])
        pos = p0 - nrm * cfg.init_lateral_offset if cfg.init_lateral_offset else p0.copy()
        psi = float(np.arctan2(tan[1], tan[0]) + np.deg2rad(cfg.init_heading_offset_deg))
        z = self.model.neutral_state(x=pos[0], y=pos[1], psi=psi, u=cfg.u_cruise)
        z[IDX["T"]] = self.model.trim_thrust(cfg.u_cruise)
        return z

    # ------------------------------------------------------------------ #
    def run(self) -> dict:
        cfg, p = self.cfg, self.params
        dt = cfg.dt
        n = int(cfg.T_task / dt)
        ctrl_every = max(int(round(1.0 / (cfg.control_rate * dt))), 1)

        z = self._initial_state()

        # EKF 初始化：位置未知用 USBL 首帧，航向用罗盘，速度用 DVL 首帧
        s0 = self.sensors.usbl(0.0, z)
        c0 = self.sensors.compass(z)
        d0 = self.sensors.dvl(z)
        self.ekf.x[:] = 0.0
        self.ekf.x[0], self.ekf.x[1] = s0["x"], s0["y"]
        self.ekf.x[2] = c0["psi"]
        self.ekf.x[3] = d0["u"]
        self.ekf.x[4] = d0["v"]

        # 传感器采样时刻
        t_dvl = t_comp = t_usbl = t_depth = 0.0
        t_last_fix = 0.0

        T_cmd = float(self.model.trim_thrust(cfg.u_cruise))
        N_cmd = 0.0
        s_prev = 0.0
        psi_d = float(np.arctan2(self.path.tan[0][1], self.path.tan[0][0]))

        log = {k: [] for k in [
            "t", "x", "y", "psi", "u", "v", "r", "T_act", "N_act",
            "ex", "ey", "epsi", "eu", "ev", "er", "sx", "sy", "spsi", "su",
            "e", "e_est", "psi_d", "s", "T_cmd", "N_cmd", "T_us", "N_us", "px", "py", "ppsi",
            "dvl_valid", "fix_valid",
        ]}

        for i in range(n):
            t = i * dt

            # ---------- 1) 真值推进（用上一拍的控制量）----------
            current = None
            if p.current_speed > 0:
                current = (p.current_speed * np.cos(p.current_dir),
                           p.current_speed * np.sin(p.current_dir))
            nu_dot = None
            z = self.model.step(z, T_cmd, N_cmd, dt, current=current)

            # ---------- 2) 传感器 ----------
            imu = self.sensors.imu(z, nu_dot)
            fix_valid = False
            dvl_valid = False

            self.ekf.predict(dt)
            self.ekf.update_gyro(imu["gyro_r"])

            if t >= t_dvl:
                t_dvl += 1.0 / self.sensor_cfg.dvl_rate
                d = self.sensors.dvl(z)
                dvl_valid = d["valid"]
                if dvl_valid:
                    self.ekf.update_dvl(d["u"], d["v"])
            if t >= t_comp:
                t_comp += 1.0 / self.sensor_cfg.compass_rate
                c = self.sensors.compass(z)
                self.ekf.update_compass(c["psi"])
            if t >= t_usbl:
                t_usbl += 1.0 / self.sensor_cfg.usbl_rate
                u_fix = self.sensors.usbl(t, z)
                fix_valid = u_fix["valid"]
                if fix_valid:
                    ok = self.ekf.update_position(u_fix["x"], u_fix["y"])
                    if ok:
                        t_last_fix = t

            # ---------- 3) 制导 + 控制 ----------
            if i % ctrl_every == 0:
                est = self.ekf.state if not cfg.use_truth else dict(
                    x=float(z[0]), y=float(z[1]), psi=float(z[2]),
                    u=float(z[3]), v=float(z[4]), r=float(z[5]))
                los = self.los.heading_command(self.path, (est["x"], est["y"]), s_prev,
                                               dt * ctrl_every)
                psi_d, e, s_prev = los["psi_d"], los["e"], los["s"]
                T_cmd, N_cmd = self.controller(est, psi_d, e, s_prev, dt * ctrl_every)
                T_used, N_used = T_cmd, N_cmd
            else:
                T_used, N_used = T_cmd, N_cmd

            # ---------- 4) 记录 ----------
            if i % cfg.record_every == 0:
                est = self.ekf.state
                sig = self.ekf.sigma
                log["t"].append(t)
                log["x"].append(z[0]); log["y"].append(z[1]); log["psi"].append(z[2])
                log["u"].append(z[3]); log["v"].append(z[4]); log["r"].append(z[5])
                log["T_act"].append(z[6]); log["N_act"].append(z[7])
                log["ex"].append(est["x"] - z[0]); log["ey"].append(est["y"] - z[1])
                log["epsi"].append(wrap_pi(est["psi"] - z[2]))
                log["eu"].append(est["u"] - z[3]); log["ev"].append(est["v"] - z[4])
                log["er"].append(est["r"] - z[5])
                log["px"].append(est["x"]); log["py"].append(est["y"])
                log["ppsi"].append(est["psi"])
                log["sx"].append(sig["x"]); log["sy"].append(sig["y"])
                log["spsi"].append(sig["psi"]); log["su"].append(sig["u"])
                # 评估用真值横向误差；控制器看到的是估计值，两者分开记
                e_true = float(self.path.project((float(z[0]), float(z[1])), s_prev)["e"])
                log["e"].append(e_true); log["e_est"].append(e)
                log["psi_d"].append(psi_d); log["s"].append(s_prev)
                log["T_cmd"].append(T_used); log["N_cmd"].append(N_used)
                log["T_us"].append(T_cmd); log["N_us"].append(N_cmd)
                log["dvl_valid"].append(dvl_valid); log["fix_valid"].append(fix_valid)

        out = {k: np.asarray(v, float) for k, v in log.items()}
        out.update(
            path_pts=self.path.pts, path_len=self.path.length,
            nis={k: (float(np.mean(v)) if v else np.nan) for k, v in self.ekf.nis.items()},
            nis_count={k: len(v) for k, v in self.ekf.nis.items()},
            rejected=dict(self.ekf.rejected),
            n_updates=dict(self.ekf.n_updates),
            sensor_cfg=self.sensor_cfg, params=self.params, sim_cfg=cfg,
            ctrl_dt=1.0 / cfg.control_rate,
        )
        return out
