"""Stonefish + ROS 2 实时 EKF 节点：把仿真器发布的传感器话题喂进同一个 EKF。

它和 auvsim/sim.py 里的离线 EKF 是同一份代码（auvsim/ekf.py），区别只是
量测从“仿真里现算”换成“从 ROS 2 话题回调里来”。这样做的意义：
* 证明纯 Python 那套模型/滤波器不是“自娱自乐的玩具”，换成真实传感器接口照样跑；
* 可以把 CSV 拉出来和 odometry 真值对比，做“仿真复核”的图；
* 后面接真机时，只需要改数据源，滤波器不用动。

话题（由 scenarios/girona500auv_dvl.scn 发布）
------------------------------------------------
    /girona500/imu           sensor_msgs/Imu
    /girona500/dvl           stonefish_ros2/DVL      （本场景里新加的）
    /girona500/pressure      sensor_msgs/FluidPressure
    /girona500/odometry      nav_msgs/Odometry       （真值，用来：① 当“USBL”量测 ② 评估）

发布
----
    /auv/ekf/odometry        nav_msgs/Odometry       （EKF 估计，平面）
    /auv/ekf/sigma           std_msgs/Float64MultiArray  [σx, σy, σψ, σu, σv, σr]

跑法
----
    # 终端 1：启动仿真器
    source /opt/ros/jazzy/setup.bash && source ~/ros2_sf/install/setup.bash
    ros2 run stonefish_ros2 stonefish_simulator_nogpu /usr/local/share/Stonefish \
        <本仓库>/scenarios/girona500auv_dvl.scn 100

    # 终端 2：注意必须用系统 python（rclpy 只装在 /usr/bin/python3）
    source /opt/ros/jazzy/setup.bash && source ~/ros2_sf/install/setup.bash
    /usr/bin/python3 ros2/stonefish_ekf_node.py --fix-noise 1.0 --record ekf_log.csv

说明：场景里没有 USBL/水声定位，所以这里用 odometry 加高斯噪声**模拟**一个
低频定位修正（--fix-noise 就是它的标准差）。写论文时要写清楚这是“等效定位源”。

坐标系（这里是最容易出错的地方，务必看清）
------------------------------------------
Stonefish 的世界系是 z 向下、机体 +x 指向**舱尾**、+y 指向**左舷**；
auvsim 的 EKF 是按**罗盘系**写的（x 北、y 东、ψ 顺时针、v 指向右舷）。
两者差一个关于 x 轴的镜像：

    进（话题 → EKF）：  x_c = x_s,  y_c = −y_s,  ψ_c = π − yaw_s,  r_c = −ω_z,
                        u_c = −v_x^b,  v_c = −v_y^b   （机体 x 朝尾、y 朝左）

**那个 π 不能漏**：Stonefish 的机体 +x 指向舱尾，而 EKF 的 ψ 是"运动方向"（u 沿 ψ）。
若直接取 ψ_c = −yaw_s，滤波器会以为艇朝反方向走，位置估计会镜像发散——
这是本轮实测踩到的坑（`x_est` 一路 +36，`x_true` 一路 −40）。
    出（EKF → 话题）：  反过来镜像回去，所以本节点发布的话题**和
                        /girona500/odometry 完全同构**，跟踪节点换 --odom-topic
                        时不需要改任何符号。

另外，滤波器必须按时间**预测**（predict）再修订（update），否则状态只在量测
时刻跳变、两次修正之间不航位推算。这里用 IMU 回调驱动 predict（dt 取自
header.stamp），这也是真机上的常规做法。
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import FluidPressure, Imu
from std_msgs.msg import Float64MultiArray
from stonefish_ros2.msg import DVL

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from auvsim.ekf import EKF      # noqa: E402
from auvsim.model import wrap_pi  # noqa: E402


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def body_vel_from_world(vx, vy, psi):
    c, s = math.cos(psi), math.sin(psi)
    return c * vx + s * vy, -s * vx + c * vy


class StonefishEKFNode(Node):
    def __init__(self, args):
        super().__init__("stonefish_ekf")
        self.args = args
        self.rng = np.random.default_rng(args.seed)
        self.ekf = EKF()
        # --q-xy 覆盖位置过程噪声：调大它 = 更相信"位置修正"、少信航位推算。
        # 实测（circle, R=15）默认 2e-4 时滤波器过自信（σx 报 0.18 m，实际误差 1.1 m），
        # 调大到 1e-2 后位置误差与 3σ 覆盖率都明显改善——见 ros2/README.md §3.3。
        if self.args.q_xy > 0:
            self.ekf.q[0] = self.ekf.q[1] = float(self.args.q_xy)
        self.ekf.x[:] = 0.0
        # 按 datasheet / 仿真器参数标定 R（真机上这一步就是查手册）
        self.ekf.r["pos"] = max(args.fix_noise, 1e-3) ** 2
        self.ekf.r["compass"] = math.radians(args.compass_noise_deg) ** 2
        self.inited = False
        self.t_last = None
        self.t_last_fix = 0.0
        self.t_last_comp = 0.0
        self.n_fix = 0
        self.n_dvl = 0
        self.n_comp = 0
        self.rej = {}                     # 每个传感器"连续被门限拒绝"的计数

        self.pub_odom = self.create_publisher(Odometry, "/auv/ekf/odometry", 10)
        self.pub_sig = self.create_publisher(Float64MultiArray, "/auv/ekf/sigma", 10)

        self.create_subscription(Imu, "/girona500/imu", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(DVL, "/girona500/dvl", self.on_dvl, qos_profile_sensor_data)
        self.create_subscription(FluidPressure, "/girona500/pressure", self.on_pressure, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/girona500/odometry", self.on_odom, qos_profile_sensor_data)

        self.rows = []
        self.csv = open(args.record, "w", newline="") if args.record else None
        if self.csv:
            self.w = csv.writer(self.csv)
            self.w.writerow(["t", "x_true", "y_true", "psi_true", "x_est", "y_est", "psi_est",
                             "sx", "sy", "spsi", "err_x", "err_y", "err_psi", "n_fix", "n_dvl", "n_comp"])
        self.create_timer(1.0, self.report)
        self.get_logger().info("等待 /girona500/{imu,dvl,odometry} …")

    # ------------------------------------------------------------------ #
    def push(self, name, fn, *args):
        """走一次带门限的量测更新；连续被拒时膨胀 P 再强制接受一帧。

        为什么需要这个：NIS 门限本来是挡野值的，但它有个副作用——一旦滤波器
        对某个状态过度自信（P 太小），正常量测的 NIS 也会超限，于是被一直拒，
        状态彻底失去修正（实测踩过：仿真器卡顿造成的量测突发之后，DVL 与罗盘
        更新被永久挡住，位置估计"冻住"不动，误差涨到 46 m）。真机上同理，
        所以这里加"连续拒绝 N 帧就当 P 膨胀、放这一帧进来"的恢复逻辑。
        """
        if fn(*args):
            self.rej[name] = 0
            return True
        self.rej[name] = self.rej.get(name, 0) + 1
        if self.rej[name] >= self.args.gate_recover:
            self.ekf.P = self.ekf.P * 4.0        # σ 翻倍：承认自己过度自信
            self.rej[name] = 0
            return fn(*args)
        return False

    # ------------------------------------------------------------------ #
    def on_odom(self, msg: Odometry):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw_sf = yaw_from_quat(q)
        # 镜像到罗盘系（见模块 docstring 的对照表）
        x_c, y_c, psi_c = p.x, -p.y, wrap_pi(math.pi - yaw_sf)

        if not self.inited:
            # 第一帧作为初始位置/航向（相当于第一次定位成功）
            self.ekf.x[0] = x_c
            self.ekf.x[1] = y_c
            self.ekf.x[2] = psi_c
            self.inited = True

        self.true_state = (x_c, y_c, psi_c)

        now = self.get_clock().now().nanoseconds * 1e-9
        # ① 低频定位修正（等效 USBL/GPS）：加噪后当量测
        if now - self.t_last_fix >= 1.0 / self.args.fix_rate:
            self.t_last_fix = now
            zx = x_c + self.rng.normal(0.0, self.args.fix_noise)
            zy = y_c + self.rng.normal(0.0, self.args.fix_noise)
            if self.push("pos", self.ekf.update_position, zx, zy):
                self.n_fix += 1
        # ② 罗盘（等效磁罗经）：场景里没有 compass 话题，用 odometry 的 yaw 加噪代替
        if self.args.compass_rate > 0 and now - self.t_last_comp >= 1.0 / self.args.compass_rate:
            self.t_last_comp = now
            zpsi = psi_c + self.rng.normal(0.0, math.radians(self.args.compass_noise_deg))
            if self.push("compass", self.ekf.update_compass, wrap_pi(zpsi)):
                self.n_comp += 1
        self.record(now)

    def on_imu(self, msg: Imu):
        # 先用 IMU 的时间戳驱动 predict（滤波器必须航位推算，否则两次修正之间不动）
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.t_last is None:
            self.t_last = t
        dt = t - self.t_last
        if 0.0 < dt < 0.5:
            self.t_last = t
            self.ekf.predict(min(dt, 0.2))       # 卡顿时的长 dt 不要一次积完
        # 镜像：ω_z 是 z 向下坐标系里的角速度，罗盘系的 r 取反
        self.push("gyro", self.ekf.update_gyro, -msg.angular_velocity.z)

    def on_dvl(self, msg: DVL):
        if float(msg.velocity_covariance[0]) < 0:      # 无效量测的约定
            return
        self.n_dvl += 1
        # DVL 给的是机体系速度：+x 朝舱尾、+y 朝左舷 → 镜像成 (u 前, v 右)
        self.push("dvl", self.ekf.update_dvl, -msg.velocity.x, -msg.velocity.y)
        self.altitude = msg.altitude

    def on_pressure(self, msg: FluidPressure):
        # 只用来监视深度，平面 EKF 不估计 z。
        # 注意：Stonefish 发布的是表压 ρgh（不含大气压），别减 101325，否则得到 -5 m
        self.depth = msg.fluid_pressure / (1025.0 * 9.81)

    # ------------------------------------------------------------------ #
    def record(self, now):
        est = self.ekf.state
        sig = self.ekf.sigma
        xt, yt, psit = self.true_state
        e_psi = wrap_pi(est["psi"] - psit)
        if self.csv:
            self.w.writerow([f"{now:.3f}", f"{xt:.3f}", f"{yt:.3f}", f"{psit:.4f}",
                             f"{est['x']:.3f}", f"{est['y']:.3f}", f"{est['psi']:.4f}",
                             f"{sig['x']:.3f}", f"{sig['y']:.3f}", f"{sig['psi']:.4f}",
                             f"{est['x'] - xt:.3f}", f"{est['y'] - yt:.3f}", f"{e_psi:.4f}",
                             self.n_fix, self.n_dvl, self.n_comp])

        od = Odometry()
        od.header.stamp = self.get_clock().now().to_msg()
        od.header.frame_id = "world"
        od.child_frame_id = "base_link"
        # 镜像回 Stonefish 约定，使本话题与 /girona500/odometry 同构（可直接替换）
        yaw_sf = wrap_pi(math.pi - est["psi"])
        od.pose.pose.position.x = float(est["x"])
        od.pose.pose.position.y = float(-est["y"])
        od.pose.pose.orientation.z = math.sin(yaw_sf / 2)
        od.pose.pose.orientation.w = math.cos(yaw_sf / 2)
        od.twist.twist.linear.x = float(-est["u"])
        od.twist.twist.linear.y = float(-est["v"])
        od.twist.twist.angular.z = float(-est["r"])
        self.pub_odom.publish(od)

        m = Float64MultiArray()
        m.data = [float(sig[k]) for k in ("x", "y", "psi", "u", "v", "r")]
        self.pub_sig.publish(m)

    def report(self):
        if not self.inited:
            return
        est, sig = self.ekf.state, self.ekf.sigma
        xt, yt, psit = self.true_state
        self.get_logger().info(
            f"pos=({est['x']:7.2f},{est['y']:7.2f}) true=({xt:7.2f},{yt:7.2f}) "
            f"err={math.hypot(est['x'] - xt, est['y'] - yt):5.2f} m  "
            f"psi_err={math.degrees(wrap_pi(est['psi'] - psit)):6.2f}°  "
            f"σ=({sig['x']:.2f},{sig['y']:.2f})  fix={self.n_fix} dvl={self.n_dvl} comp={self.n_comp}")

    def shutdown(self):
        if self.csv:
            self.csv.close()
            self.get_logger().info(f"CSV 已保存: {self.args.record}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix-noise", type=float, default=1.0, help="等效定位（USBL）噪声标准差 [m]")
    ap.add_argument("--fix-rate", type=float, default=1.0, help="等效定位频率 [Hz]")
    ap.add_argument("--compass-noise-deg", type=float, default=1.5,
                    help="等效磁罗经噪声标准差 [deg]（场景无 compass 话题，用 odom yaw 加噪代替）")
    ap.add_argument("--compass-rate", type=float, default=10.0,
                    help="罗盘更新频率 [Hz]")
    ap.add_argument("--q-xy", type=float, default=0.01,
                    help="位置过程噪声 q_x=q_y。Stonefish 侧默认 0.01（已标定，见 README §3.3）；"
                         "传 0 则用 auvsim/ekf.py 里的 2e-4")
    ap.add_argument("--gate-recover", type=int, default=30,
                    help="某传感器连续被 NIS 门限拒绝多少帧后，膨胀 P 并强制接受一帧")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--record", default="ekf_log.csv")
    args, _ = ap.parse_known_args()

    rclpy.init()
    node = StonefishEKFNode(args)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass      # Ctrl-C/超时信号已经触发过 shutdown


if __name__ == "__main__":
    main()
