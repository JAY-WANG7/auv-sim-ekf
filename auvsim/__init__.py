"""auvsim —— 欠驱动 AUV 的轻量化仿真与状态估计工具箱。

分层：
    model.py     3-DOF 动力学（RK4）
    sensors.py   IMU / DVL / 罗盘 / 深度计 / USBL 噪声与失效模型
    ekf.py       9 状态 EKF（位置、航向、速度、陀螺零偏、DVL 标度误差）
    guidance.py  直线 / 圆弧 / S 形路径 + LOS 制导
    control.py   速度 PI + 航向 PID + 侧滑补偿
    sim.py       闭环仿真
    metrics.py   指标
    plotting.py  出图
"""
from .model import AUVModel, AUVParams, IDX, NX, wrap_pi, simulate_open_loop
from .sensors import SensorConfig, SensorModel
from .ekf import EKF
from .guidance import Path, line_path, arc_path, sine_path, LOSGuidance
from .control import ControlGains, PathFollowingController
from .sim import ClosedLoopSim, SimConfig
from .metrics import tracking_metrics, estimation_metrics, format_report

__all__ = [
    "AUVModel", "AUVParams", "IDX", "NX", "wrap_pi", "simulate_open_loop",
    "SensorConfig", "SensorModel", "EKF",
    "Path", "line_path", "arc_path", "sine_path", "LOSGuidance",
    "ControlGains", "PathFollowingController",
    "ClosedLoopSim", "SimConfig",
    "tracking_metrics", "estimation_metrics", "format_report",
]
