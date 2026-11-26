"""在 Stonefish 里跑直线路径跟踪：ROS 2 侧的“闭环复核”。

为什么需要它
------------
纯 Python 模型是自己写的，控制器在自己写的模型上跑通不能证明“映射到真实推进器”也对。
这个节点把 LOS + 级联控制算出来的 (推力, 力矩) 拆成 5 个推进器的归一化指令，
发到 /girona500/thruster_setpoints，让 Stonefish 自己的水动力/推进器模型去响应。
看到艇真的沿着直线走、横向误差收敛，就说明从“控制量”到“执行机构”这条链是通的。

推进器顺序（由 scenarios/girona500auv_dvl.scn 的 <actuator> 声明顺序决定）
------------------------------------------------------------------------
    0 ThrusterSurgePort       x=-0.3297  y=-0.2587
    1 ThrusterSurgeStarboard  x=-0.3297  y=+0.2587
    2 ThrusterHeaveBow        （垂向，平面运动不用）
    3 ThrusterHeaveStern      （垂向，平面运动不用）
    4 ThrusterSway            （横向，本文假设欠驱动不主动用）

纵向：两台尾推同号 —— 推力 ∝ 转速²，但这里直接在**归一化指令域**做 PI，
      把“推进器 + 艇体”当成一个整体对象，省掉推力标定。
偏航：两台尾推差动 —— 一台加速一台减速产生力矩。

**实测出来的符号约定（Girona500 模型，务必按这个来）**
------------------------------------------------------------------
1. 正推力指令让艇沿**机体 −x** 方向前进：`u_body < 0` 却是在往前走。
   所以"航向"要取 `course = yaw + 180°`，速度取 `u_fwd = −u_body`。
2. `yaw` 是绕 +z 的逆时针角；**index0 推力相对 index1 增大 → yaw 减小**。
   想增大 yaw 就得让 index0 小、index1 大，故 `--yaw-sign -1`。
3. 垂推正指令 = 上浮（世界 z 减小）；要下潜就得给负指令，故 `--heave-sign -1`。

支持的航线形状（--shape）
-------------------------
    line    直线：从当前位置沿当前航迹向前 --length 米
    arc     圆弧：从当前位置、与当前航迹相切，转 --arc-deg 度（--turn 决定左右）
    circle  整圆：同 arc，但转 --laps 圈（默认 1 圈）
    sine    S 形：沿当前航迹走 --length 米，横向摆 --amplitude 米、波长 --wavelength

跑法
----
    # 终端 1：仿真器（见 ros2/README.md）
    # 终端 2：
    source /opt/ros/jazzy/setup.bash && source ~/ros2_sf/install/setup.bash
    /usr/bin/python3 ros2/path_follower_node.py --shape line --speed 1.2 --length 60
    /usr/bin/python3 ros2/path_follower_node.py --shape circle --radius 15
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import FluidPressure
from std_msgs.msg import Float64MultiArray

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from auvsim.guidance import LOSGuidance, arc_path, line_path, sine_path  # noqa: E402
from auvsim.model import wrap_pi                      # noqa: E402
from viz_common import VIZ_FRAME, compass_to_viz      # noqa: E402


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class PathFollower(Node):
    def __init__(self, args):
        super().__init__("auv_path_follower")
        self.args = args
        self.path = None
        self.los = LOSGuidance(delta=args.lookahead, k_i=0.01)
        self.s = 0.0
        self.i_u = 0.0
        self.i_psi = 0.0
        self.u_f = self.r_f = None
        self.t_prev = None
        self.started = False
        self.done_at = None

        self.csv = None
        if args.record:
            import csv
            self.csv = open(args.record, "w", newline="")
            self.w = csv.writer(self.csv)
            self.w.writerow(["t", "x", "y", "course_deg", "psi_d_deg", "e", "s",
                             "u", "r", "depth", "port", "starboard", "heave"])

        self.pub = self.create_publisher(Float64MultiArray, "/girona500/thruster_setpoints", 10)
        # 参考航线发布给 RViz（1 Hz 重复发，RViz 后启动也能收到）
        self.pub_ref = self.create_publisher(Path, "/auv/viz/reference", 1)
        self.create_timer(1.0, self.publish_reference)
        self.create_subscription(Odometry, args.odom_topic, self.on_odom, qos_profile_sensor_data)
        self.create_subscription(FluidPressure, "/girona500/pressure", self.on_pressure, qos_profile_sensor_data)
        self.depth = None
        self.i_z = 0.0
        self.create_timer(0.05, self.tick)          # 20 Hz 控制
        self.get_logger().info(f"订阅 {args.odom_topic}，等待第一帧 odometry …")

    # ------------------------------------------------------------------ #
    def on_pressure(self, msg: FluidPressure):
        # Stonefish 的压力传感器输出的是**表压** ρ g h（不含大气压），ρ=1025、g=9.81
        # 传感器装在 z=-0.4 处（相对艇体中心），所以这里减掉安装偏移
        self.depth = msg.fluid_pressure / (1025.0 * 9.81) + self.args.z_offset

    def on_odom(self, msg: Odometry):
        p = msg.pose.pose.position
        yaw_sf = yaw_from_quat(msg.pose.pose.orientation)

        # Stonefish 的位姿是 **右手系（yaw 逆时针为正，y 向左为正）**，
        # 而 auvsim 的制导/误差是按**罗盘系**（yaw 顺时针为正，y 向东为正）写的。
        # 两者差一个关于 x 轴的镜像，所以这里统一换算到罗盘系再做控制。
        self.pos = (p.x, -p.y)
        self.yaw_sf = yaw_sf
        self.psi = -yaw_sf
        self.course_yaw = self.psi + math.radians(self.args.course_offset)

        vx_b, vy_b = msg.twist.twist.linear.x, msg.twist.twist.linear.y
        # 航迹向（course over ground）：用速度方向而不是艏向，天然补偿侧滑角
        c, sn = math.cos(yaw_sf), math.sin(yaw_sf)
        vxw, vyw = c * vx_b - sn * vy_b, sn * vx_b + c * vy_b
        vx_sim, vy_sim = vxw, -vyw                      # 镜像到罗盘系
        spd = math.hypot(vx_sim, vy_sim)
        self.speed_og = spd
        self.u = self.args.u_sign * vx_b          # 前进速度（正 = 沿 course 方向）
        self.v = -self.args.u_sign * vy_b
        self.r = -msg.twist.twist.angular.z       # 罗盘系角速度
        if spd > 0.2:
            self.course = math.atan2(vy_sim, vx_sim)
        else:
            self.course = self.course_yaw
        if not self.started:
            self.path = self._build_path(self.pos, self.course)
            self.started = True
            self.get_logger().info(
                f"起点 ({self.pos[0]:.2f},{self.pos[1]:.2f})，"
                f"航迹向 {math.degrees(self.course):.1f}°，"
                f"航线形状 {self.args.shape}，总长 {self.path.length:.1f} m")

    # ------------------------------------------------------------------ #
    def _build_path(self, p0, psi0):
        """按 --shape 生成路径。p0/psi0 是**罗盘系**下的起点与航迹向。

        圆弧的难点是"与当前航迹相切"，圆心必须落在过起点、垂直于航迹的那条线上：
            turn = +1（右转，ψ 增大）→ 圆心在起点**右侧**法向 (-sinψ, cosψ)
            turn = -1（左转）           → 圆心在起点**左侧**法向 (sinψ, -cosψ)
        切点对应的极角 θ0 = ψ0 ∓ 90°，这样从 θ0 出发的切线方向正好等于 ψ0。
        """
        a = self.args
        sh = a.shape.lower()
        if sh == "line":
            d = (math.cos(psi0), math.sin(psi0))
            p1 = (p0[0] + d[0] * a.length, p0[1] + d[1] * a.length)
            return line_path(p0, p1)

        if sh in ("arc", "circle"):
            t = 1.0 if a.turn >= 0 else -1.0
            R = max(a.radius, 1.0)
            # 罗盘系里垂直于 ψ 的法向：ψ 增大（右转）方向 = (-sinψ, cosψ)
            c = (p0[0] + t * R * (-math.sin(psi0)), p0[1] + t * R * math.cos(psi0))
            theta0 = psi0 - t * 0.5 * math.pi
            dth = math.radians(a.arc_deg) if sh == "arc" else 2.0 * math.pi * a.laps
            return arc_path(c, R, theta0, theta0 + t * dth, ccw=True)

        if sh == "sine":
            return sine_path(p0, psi0, a.length, a.amplitude, a.wavelength)

        raise SystemExit(f"未知 --shape {a.shape}（可选 line / arc / circle / sine）")

    def _curvature(self, s: float) -> float:
        """路径在弧长 s 处的曲率 κ = dψ_path/ds（1/m）。

        用前后各 1.5 m 的切线方向差来估，直线为 0，半径 R 的圆弧为 1/R。
        跟着圆弧走需要持续的转艏角速度 u·κ，靠 PID 的"误差驱动"永远追不上，
        所以必须前馈——这就是圆弧上稳态偏差的直接来源。
        """
        half = 1.5
        s0 = max(s - half, 0.0)
        s1 = min(s + half, self.path.length)
        if s1 - s0 < 1e-6:
            return 0.0
        t0, t1 = self.path.tangent_at(s0), self.path.tangent_at(s1)
        dpsi = wrap_pi(math.atan2(t1[1], t1[0]) - math.atan2(t0[1], t0[0]))
        return dpsi / (s1 - s0)

    def publish_reference(self):
        """把参考航线发到 /auv/viz/reference，供 RViz 画绿色虚线。"""
        if self.path is None:
            return
        pts = self.path.pts
        step = max(len(pts) // 1200, 1)          # 降采样，免得发几万个点
        msg = Path()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = VIZ_FRAME
        for x_c, y_c in pts[::step]:
            ps = PoseStamped()
            ps.header = msg.header
            vx, vy, vz = compass_to_viz(x_c, y_c, self.args.depth if self.args.depth else 0.0)
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = vx, vy, vz
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.pub_ref.publish(msg)

    # ------------------------------------------------------------------ #
    def tick(self):
        if not self.started:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        dt = 0.05 if self.t_prev is None else min(max(now - self.t_prev, 1e-3), 0.5)
        self.t_prev = now

        # 测量低通
        a = 1.0 - math.exp(-2 * math.pi * 1.2 * dt)
        self.u_f = self.u if self.u_f is None else self.u_f + a * (self.u - self.u_f)
        self.r_f = self.r if self.r_f is None else self.r_f + a * (self.r - self.r_f)

        los = self.los.heading_command(self.path, self.pos, self.s, dt)
        psi_d, e, self.s = los["psi_d"], los["e"], los["s"]

        # 走完航线后把推力归零再退出：
        # 推力是"电平"信号，节点一挂仿真器会保持最后一帧指令，艇就继续满推力乱冲。
        if self.args.stop_at_end and self.path.s[-1] - self.s < 0.5:
            if self.done_at is None:
                self.done_at = now
                self.get_logger().info(
                    f"已走完航线（弧长 {self.path.s[-1]:.1f} m），推力归零，2 s 后退出")
            cmd = Float64MultiArray()
            cmd.data = [0.0, 0.0, 0.0, 0.0, 0.0]
            self.pub.publish(cmd)
            if now - self.done_at > 2.0:
                self.get_logger().info("退出跟踪节点")
                rclpy.shutdown()
            return

        e_psi = wrap_pi(psi_d - self.course)

        # 纵向：归一化指令域 PI
        e_u = self.args.speed - self.u_f
        self.i_u = float(np.clip(self.i_u + self.args.ki_u * e_u * dt, -0.5, 0.5))
        s_base = float(np.clip(self.args.kp_u * e_u + self.i_u, -0.5, self.args.base_max))

        # 艏向：曲率前馈 + 比例 + 小积分，再交给内环（差动）
        kappa = self._curvature(self.s)
        r_ff = self.u_f * kappa
        self.i_psi = float(np.clip(self.i_psi + e_psi * dt, -0.2, 0.2))
        r_cmd = float(np.clip(r_ff + self.args.k_psi * e_psi + self.args.k_i * self.i_psi,
                              -self.args.r_max, self.args.r_max))
        dk = float(np.clip(self.args.k_r * (r_cmd - self.r_f), -0.6, 0.6))

        port = float(np.clip(s_base + self.args.yaw_sign * dk, -1.0, 1.0))
        starboard = float(np.clip(s_base - self.args.yaw_sign * dk, -1.0, 1.0))

        # 定深：两台垂推同号（同号 = 垂向合力，反号 = 俯仰力矩）
        if self.depth is None:
            heave = 0.0
        else:
            e_z = self.args.depth - self.depth
            self.i_z = float(np.clip(self.i_z + self.args.ki_z * e_z * dt, -0.4, 0.4))
            heave = float(np.clip(self.args.heave_sign * (self.args.kp_z * e_z + self.i_z), -0.6, 0.6))

        cmd = Float64MultiArray()
        cmd.data = [port, starboard, heave, heave, 0.0]   # [SurgePort, SurgeStar, HeaveBow, HeaveStern, Sway]
        self.pub.publish(cmd)
        if self.csv:
            self.w.writerow([f"{now:.3f}", f"{self.pos[0]:.3f}", f"{self.pos[1]:.3f}",
                             f"{math.degrees(self.course):.2f}", f"{math.degrees(psi_d):.2f}",
                             f"{e:.3f}", f"{self.s:.2f}", f"{self.u_f:.3f}", f"{self.r_f:.3f}",
                             f"{self.depth if self.depth is not None else float('nan'):.2f}",
                             f"{port:.3f}", f"{starboard:.3f}", f"{heave:.3f}"])

        self.get_logger().info(
            f"e={e:6.2f} m  ψd={math.degrees(psi_d):6.1f}°  course={math.degrees(self.course):6.1f}°  "
            f"u={self.u_f:4.2f}  r={self.r_f:+.2f}  z={'-' if self.depth is None else f'{self.depth:4.1f}'}  "
            f"epsi={math.degrees(e_psi):+6.1f}° kap={kappa:+.4f} rff={r_ff:+.3f} rcmd={r_cmd:+.2f} dk={dk:+.2f} "
            f"cmd=[{port:+.2f},{starboard:+.2f},{heave:+.2f}]  s={self.s:5.1f}",
            throttle_duration_sec=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--odom-topic", default="/girona500/odometry")
    ap.add_argument("--speed", type=float, default=1.2)
    ap.add_argument("--shape", default="line", choices=["line", "arc", "circle", "sine"],
                    help="航线形状：line 直线 / arc 圆弧 / circle 整圆 / sine S 形")
    ap.add_argument("--length", type=float, default=60.0, help="line、sine 的航段长度 [m]")
    ap.add_argument("--radius", type=float, default=15.0, help="arc、circle 的半径 [m]")
    ap.add_argument("--arc-deg", type=float, default=180.0, help="arc 转过多少度")
    ap.add_argument("--laps", type=float, default=1.0, help="circle 绕几圈")
    ap.add_argument("--turn", type=float, default=1.0,
                    help="+1 往 ψ 增大方向转，-1 反过来（跑成镜像时改这个）")
    ap.add_argument("--amplitude", type=float, default=6.0, help="sine 的横向幅值 [m]")
    ap.add_argument("--wavelength", type=float, default=40.0, help="sine 的波长 [m]")
    ap.add_argument("--lookahead", type=float, default=4.0)
    ap.add_argument("--kp-u", type=float, default=1.5)
    ap.add_argument("--ki-u", type=float, default=0.3)
    ap.add_argument("--k-psi", type=float, default=0.9)
    ap.add_argument("--k-i", type=float, default=0.3,
                    help="艏向误差积分增益（对 e_psi 积分，限幅 ±0.2 rad·s）")
    ap.add_argument("--k-r", type=float, default=4.0)
    ap.add_argument("--r-max", type=float, default=0.25)
    ap.add_argument("--yaw-sign", type=float, default=1.0,
                    help="差动方向（镜像到罗盘系后取 +1；反了改成 -1）")
    ap.add_argument("--base-max", type=float, default=0.8,
                    help="纵向基础指令上限，给差动留余量")
    ap.add_argument("--heave-sign", type=float, default=-1.0,
                    help="垂推方向：正指令上浮，所以要下潜需 -1")
    ap.add_argument("--u-sign", type=float, default=-1.0,
                    help="机体 x 轴朝向舱尾，前进时 u_body<0，故取 -1")
    ap.add_argument("--course-offset", type=float, default=180.0,
                    help="实际运动方向相对 yaw 的偏移 [deg]")
    ap.add_argument("--depth", type=float, default=10.0, help="目标深度 [m]（世界系 z 向下为正）")
    ap.add_argument("--kp-z", type=float, default=0.8)
    ap.add_argument("--ki-z", type=float, default=0.05)
    ap.add_argument("--stop-at-end", type=int, default=1,
                    help="走完航线后把推力归零并退出（1=是，0=继续跑）")
    ap.add_argument("--record", default=None, help="把轨迹写成 CSV，便于画图")
    ap.add_argument("--z-offset", type=float, default=-0.4,
                    help="压力传感器相对艇体中心的 z 偏移（世界系 z 向下为正）")
    args, _ = ap.parse_known_args()

    rclpy.init()
    node = PathFollower(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
