"""强化学习环境（gymnasium 接口）：同一套模型/传感器/EKF，把控制器换成策略网络。

设计要点（写论文时可以直接引用这里的取舍）
----------------------------------------
1. **决策频率 10 Hz，物理 100 Hz**：AUV 的推力/力矩响应时间常数 0.2 s，
   10 Hz 已经足够，训练速度比 20 Hz 快一倍。
2. **观测里带“不确定性特征”**：EKF 的位置/航向 1σ、距离上次 USBL 定位的时间、
   本步 DVL 是否有效。这是任务书里“融合感知不确定性”的落点——策略可以据此
   决定“现在还能不能按原航线走”。
3. **同一环境两种观测质量**：`sensor_quality` 只换 SensorConfig，模型、路径、
   奖励完全一致，保证“高质量 vs 退化”的对比是公平的单变量实验。
4. **奖励 = 进度 − 横向误差 − 航向误差 − 控制抖动**，并给越界/完成终止项。
   没有用“离目标点距离”，因为路径跟踪关心的是沿航线走，不是点到点。

跑法（需要 gymnasium，用 rl-sf 环境）：
    /home/jay-wang/anaconda3/envs/rl-sf/bin/python scripts/check_env.py
"""
from __future__ import annotations

import numpy as np

from .ekf import EKF
from .guidance import Path, arc_path, line_path, sine_path
from .model import AUVModel, AUVParams, IDX, wrap_pi
from .sensors import SensorConfig, SensorModel

try:  # gymnasium 只在 rl-sf 环境里装了，导入失败也不影响跑传统控制器
    import gymnasium as gym
    from gymnasium import spaces
    _BASE = gym.Env
except Exception:  # pragma: no cover
    class _Space:
        def __init__(self, low, high, shape, dtype=np.float32):
            self.low, self.high = low, high
            self.shape, self.dtype = shape, dtype

        def sample(self):
            return np.random.uniform(self.low, self.high, self.shape).astype(self.dtype)

    class spaces:  # type: ignore
        Box = _Space

    class gym:  # type: ignore
        Env = object

    _BASE = object


def make_path(kind: str, rng) -> Path:
    if kind == "line":
        y0 = rng.uniform(-10, 10)
        return line_path((0.0, y0), (150.0, y0))
    if kind == "arc":
        r = rng.uniform(15.0, 30.0)
        th0 = rng.choice([-np.pi / 2, np.pi / 2])
        return arc_path((0.0, r), r, th0, 0.0, ccw=th0 < 0)
    if kind == "sine":
        return sine_path((0.0, 0.0), 0.0, 140.0, rng.uniform(5.0, 10.0), 70.0)
    raise ValueError(kind)


QUALITY = {
    "high": dict(gyro_noise=0.003, compass_noise_deg=0.5, compass_bias_deg=0.5,
                 dvl_noise=0.005, dvl_scale=0.002, dvl_dropout=0.01, usbl_noise=0.8),
    "baseline": dict(),
    "degraded": dict(gyro_noise=0.02, compass_noise_deg=3.5, compass_bias_deg=6.0,
                     dvl_noise=0.06, dvl_scale=0.02, dvl_dropout=0.15, dvl_rate=5.0,
                     usbl_noise=4.0, usbl_rate=0.2),
    "severe": dict(gyro_noise=0.04, compass_noise_deg=6.0, compass_bias_deg=10.0,
                   dvl_noise=0.10, dvl_scale=0.03, dvl_dropout=0.40, dvl_rate=4.0,
                   usbl_noise=6.0, usbl_rate=0.1,
                   usbl_blackout=((20.0, 100.0),)),
}


class AUVPathEnv(_BASE):
    """欠驱动 AUV 路径跟踪环境。

    action = [a_T, a_N] ∈ [-1, 1]²
        T = T_min + (a_T+1)/2 · (T_max − T_min)     [N]
        N = a_N · N_max                             [N·m]
    """

    metadata = {"render_modes": []}

    def __init__(self, path_kind: str = "line", sensor_quality: str = "baseline",
                 dt_ctrl: float = 0.1, dt_phys: float = 0.01,
                 max_time: float = 180.0, u_cruise: float = 1.2,
                 random_start: bool = True, use_uncertainty_features: bool = True,
                 path_kinds: tuple = ("line", "arc", "sine"),
                 seed: int | None = None, params: AUVParams | None = None,
                 trim_bias: bool = True, off_track: float = 10.0):
        super().__init__()
        self.params = params or AUVParams()
        self.dt_ctrl, self.dt_phys = dt_ctrl, dt_phys
        self.n_sub = max(int(round(dt_ctrl / dt_phys)), 1)
        self.max_time = max_time
        self.u_cruise = u_cruise
        self.random_start = random_start
        self.use_uncertainty = use_uncertainty_features
        self.trim_bias = trim_bias
        self.off_track = off_track
        self.path_kinds = path_kinds if path_kind == "random" else (path_kind,)
        self.quality = sensor_quality
        self.rng = np.random.default_rng(seed)

        self.model = AUVModel(self.params)
        n_obs = 10 + (3 if use_uncertainty_features else 0)
        self.observation_space = spaces.Box(-10.0, 10.0, (n_obs,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)

        self.path: Path | None = None
        self.sensors: SensorModel | None = None
        self.ekf: EKF | None = None
        self._build_contact()

    # ------------------------------------------------------------------ #
    def _build_contact(self):
        """重置传感器与滤波器（每回合换一次噪声实现，避免过拟合某一组噪声）。"""
        seed = int(self.rng.integers(0, 2 ** 31 - 1))
        self.sensors = SensorModel(SensorConfig(seed=seed, **QUALITY[self.quality]))
        self.ekf = EKF.for_sensors(self.sensors.cfg)
        self.sensors.true_depth = 20.0
        self.sensors.altitude = 10.0

    def _init_ekf(self, z):
        s0 = self.sensors.usbl(0.0, z)
        c0 = self.sensors.compass(z)
        d0 = self.sensors.dvl(z)
        self.ekf.x[:] = 0.0
        self.ekf.x[0], self.ekf.x[1] = s0["x"], s0["y"]
        self.ekf.x[2] = c0["psi"]
        self.ekf.x[3], self.ekf.x[4] = d0["u"], d0["v"]

    # ------------------------------------------------------------------ #
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._build_contact()

        kind = str(self.rng.choice(self.path_kinds))
        self.path = make_path(kind, self.rng)
        L = self.path.length

        # 起点：随机沿路径偏移 + 随机横向/航向偏差
        s0 = float(self.rng.uniform(0.0, 0.25 * L)) if self.random_start else 0.0
        p0 = self.path.point_at(s0)
        tan = self.path.tangent_at(s0)
        nrm = np.array([-tan[1], tan[0]])
        off = float(self.rng.uniform(-4.0, 4.0)) if self.random_start else 3.0
        pos = p0 - nrm * off
        psi = float(np.arctan2(tan[1], tan[0]) + np.deg2rad(
            float(self.rng.uniform(-15.0, 15.0)) if self.random_start else 8.0))

        self.z = self.model.neutral_state(x=pos[0], y=pos[1], psi=psi, u=self.u_cruise)
        self.z[IDX["T"]] = self.model.trim_thrust(self.u_cruise)
        self._init_ekf(self.z)

        self.t = 0.0
        self.s = s0
        self.prev_a = np.zeros(2)
        self.t_dvl = self.t_comp = self.t_usbl = 0.0
        self.t_last_fix = 0.0
        self.n_fix = 0
        self._dvl_ok = 0.0
        self.reward_sum = 0.0
        return self._obs(), {"kind": kind}

    # ------------------------------------------------------------------ #
    def _obs(self):
        est = self.ekf.state
        sig = self.ekf.sigma
        pr = self.path.project((est["x"], est["y"]), self.s)
        e = float(np.clip(pr["e"], -20, 20))
        e_psi = wrap_pi(pr["psi_path"] - est["psi"])
        base = [
            e / 10.0,
            np.sin(e_psi), np.cos(e_psi),
            est["u"] / 2.0, est["v"] / 0.5, est["r"] / 0.5,
            self.s / max(self.path.length, 1e-6),
            min(self.t - self.t_last_fix, 20.0) / 20.0,
            self.prev_a[0], self.prev_a[1],
        ]
        if self.use_uncertainty:
            base += [sig["x"] / 5.0, sig["psi"] / np.deg2rad(20.0), self._dvl_ok]
        return np.asarray(base, np.float32)

    # ------------------------------------------------------------------ #
    def step(self, action):
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        p = self.params
        if self.trim_bias:
            # 以“巡航速度所需推力”为基准做残差控制：a_T=0 就是保持巡航
            t0 = self.model.trim_thrust(self.u_cruise)
            T_cmd = float(t0 + (a[0] * (p.T_max - t0) if a[0] >= 0 else a[0] * (t0 - p.T_min)))
        else:
            T_cmd = float(p.T_min + (a[0] + 1.0) * 0.5 * (p.T_max - p.T_min))
        N_cmd = float(a[1] * p.N_max)

        s_before = self.s
        e_abs = 0.0
        epsi_abs = 0.0
        self._dvl_ok = 0.0
        dvl_count = 0
        pr_est = None

        for _ in range(self.n_sub):
            self.z = self.model.step(self.z, T_cmd, N_cmd, self.dt_phys)

            imu = self.sensors.imu(self.z, None)
            self.ekf.predict(self.dt_phys)
            self.ekf.update_gyro(imu["gyro_r"])

            if self.t >= self.t_dvl:
                self.t_dvl += 1.0 / self.sensors.cfg.dvl_rate
                d = self.sensors.dvl(self.z)
                dvl_count += 1
                if d["valid"]:
                    self.ekf.update_dvl(d["u"], d["v"])
                    self._dvl_ok = 1.0
            if self.t >= self.t_comp:
                self.t_comp += 1.0 / self.sensors.cfg.compass_rate
                self.ekf.update_compass(self.sensors.compass(self.z)["psi"])
            if self.t >= self.t_usbl:
                self.t_usbl += 1.0 / self.sensors.cfg.usbl_rate
                u_fix = self.sensors.usbl(self.t, self.z)
                if u_fix["valid"] and self.ekf.update_position(u_fix["x"], u_fix["y"]):
                    self.t_last_fix = self.t
                    self.n_fix += 1
            self.t += self.dt_phys

        est = self.ekf.state
        pr_est = self.path.project((est["x"], est["y"]), self.s)
        self.s = pr_est["s"]
        e = float(pr_est["e"])
        e_psi = wrap_pi(pr_est["psi_path"] - est["psi"])

        # 真实进度与真实横向误差（只用于终止判断和日志，不进入观测）
        pr_true = self.path.project((self.z[0], self.z[1]), self.s)
        e_true = float(pr_true["e"])

        ds = pr_true["s"] - s_before
        reward = (
            1.0 * ds / (self.u_cruise * self.dt_ctrl)          # 沿航线前进
            - 2.0 * abs(e) / 10.0                              # 横向误差（估计值）
            - 0.5 * abs(e_psi)
            - 0.05 * float(np.sum((a - self.prev_a) ** 2))      # 控制平滑
        )
        self.prev_a = a
        self.reward_sum += reward

        terminated = False
        info = {"e": e_true, "e_est": e, "ds": ds, "s": pr_true["s"],
                "L": self.path.length, "kind": self.path.name}
        if abs(e_true) > self.off_track:
            reward -= 50.0
            terminated = True
            info["fail"] = "off_track"
        elif pr_true["s"] >= self.path.length - 2.0:
            reward += 100.0
            terminated = True
            info["success"] = True
        truncated = (not terminated) and self.t >= self.max_time
        if truncated:
            info["fail"] = "timeout"
        return self._obs(), float(reward), bool(terminated), bool(truncated), info
