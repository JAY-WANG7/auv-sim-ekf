#!/usr/bin/python3
"""把 Stonefish 里艇的真实位置画到 RViz：轨迹 + 当前位姿箭头 + 一行状态字。

它做什么
--------
订阅 odometry（默认 /girona500/odometry，也就是真值），做三件事：

    /auv/viz/trace     nav_msgs/Path               走过的轨迹（蓝色折线，越走越长）
    /auv/viz/vehicle   visualization_msgs/Marker   当前位姿（橙色箭头，指向运动方向）
    /auv/viz/hull      visualization_msgs/Marker   艇体长方体（真实深度上，可看 3D）
    /auv/viz/stem      visualization_msgs/Marker   从水面垂到艇体的深度指示线
    /auv/viz/env       visualization_msgs/Marker   海底平面 + 水面（给 3D 视图当参照）
    /auv/viz/label     visualization_msgs/Marker   艇上方一行字：速度 / 深度

参考航线（绿色）由 path_follower_node.py 发到 /auv/viz/reference，
这样"想走的线"和"实际走的线"画在同一张图上，一眼就能看出横向误差。

坐标系：全部发在 auv_viz 里（东=x、北=y、水面 z=0、向下为负），
这样 RViz 的顶视图就是"上北右东"，跟看海图一样。换算见 viz_common.py。
**深度是真的发出去的**（存在 pose 的 z 里），顶视图只是把它投影掉了；
想看见深度就用 3D 视图：rviz2 -d ros2/auv_viz_3d.rviz

跑法
----
    source /opt/ros/jazzy/setup.bash && source ~/ros2_sf/install/setup.bash
    /usr/bin/python3 ros2/path_viz_node.py            # 另开一个终端
    rviz2 -d ros2/auv_viz.rviz                        # 再开一个终端
"""
from __future__ import annotations

import argparse
import math
import sys

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from geometry_msgs.msg import Point, PoseStamped, TransformStamped
from nav_msgs.msg import Odometry, Path
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker

from viz_common import VIZ_FRAME, compass_to_viz, course_to_viz_yaw, yaw_to_quat


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class PathViz(Node):
    def __init__(self, args):
        super().__init__("auv_path_viz")
        self.args = args

        self.trace = Path()
        self.trace.header.frame_id = VIZ_FRAME
        self.last_pt = None
        self.pos_c = (0.0, 0.0)
        self.z = 0.0
        self.speed = 0.0
        self.course = 0.0
        self.have_pose = False

        # 给 auv_viz 一个真正的 TF 根，RViz 的 Fixed Frame 才不会报 "does not exist"
        self.tf = StaticTransformBroadcaster(self)
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id = "map"
        tf.child_frame_id = VIZ_FRAME
        tf.transform.rotation.w = 1.0
        self.tf.sendTransform(tf)

        self.pub_trace = self.create_publisher(Path, "/auv/viz/trace", 1)
        self.pub_veh = self.create_publisher(Marker, "/auv/viz/vehicle", 1)
        self.pub_lbl = self.create_publisher(Marker, "/auv/viz/label", 1)
        self.pub_hull = self.create_publisher(Marker, "/auv/viz/hull", 1)
        self.pub_stem = self.create_publisher(Marker, "/auv/viz/stem", 1)
        self.pub_env = self.create_publisher(Marker, "/auv/viz/env", 1)

        self.create_subscription(Odometry, args.odom_topic, self.on_odom,
                                 qos_profile_sensor_data)
        self.create_timer(0.1, self.publish)          # 10 Hz 足够画图
        self.get_logger().info(
            f"订阅 {args.odom_topic} → 发 /auv/viz/{{trace,vehicle,label}}"
            f"（frame={VIZ_FRAME}），另开 RViz: rviz2 -d ros2/auv_viz.rviz")

    # ------------------------------------------------------------------ #
    def on_odom(self, msg: Odometry):
        p = msg.pose.pose.position
        yaw_sf = yaw_from_quat(msg.pose.pose.orientation)

        # Stonefish 世界系 → 罗盘系（见 path_follower_node.py 的符号说明）
        self.pos_c = (p.x, -p.y)
        self.z = p.z

        vx_b, vy_b = msg.twist.twist.linear.x, msg.twist.twist.linear.y
        c, s = math.cos(yaw_sf), math.sin(yaw_sf)
        vxw, vyw = c * vx_b - s * vy_b, s * vx_b + c * vy_b
        vx_c, vy_c = vxw, -vyw
        self.speed = math.hypot(vx_c, vy_c)
        if self.speed > 0.2:
            self.course = math.atan2(vy_c, vx_c)          # 航迹向（含侧滑）
        else:
            # 静止时用艇体 +x 轴（注意 +x 指向舱尾，所以要 +180°）
            self.course = math.atan2(math.sin(-yaw_sf + math.pi),
                                     math.cos(-yaw_sf + math.pi))
        self.have_pose = True

        xv, yv, zv = compass_to_viz(self.pos_c[0], self.pos_c[1], self.z)
        if self.last_pt is None or math.dist((xv, yv), self.last_pt[:2]) > self.args.min_step:
            ps = PoseStamped()
            ps.header.frame_id = VIZ_FRAME
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = xv, yv, zv
            ps.pose.orientation.w = 1.0
            self.trace.poses.append(ps)
            self.last_pt = (xv, yv, zv)
            if len(self.trace.poses) > self.args.max_points:
                # 点太多会拖慢 RViz，隔一个丢一个（相当于降采样历史轨迹）
                self.trace.poses = self.trace.poses[::2]
                self.args.max_points *= 2

    # ------------------------------------------------------------------ #
    def publish(self):
        if not self.have_pose:
            return
        now = self.get_clock().now().to_msg()

        self.trace.header.stamp = now
        for ps in self.trace.poses[-1:]:
            ps.header.stamp = now
        self.pub_trace.publish(self.trace)

        xv, yv, zv = compass_to_viz(self.pos_c[0], self.pos_c[1], self.z)
        q = yaw_to_quat(course_to_viz_yaw(self.course))

        m = Marker()
        m.header.frame_id = VIZ_FRAME
        m.header.stamp = now
        m.ns = "auv"
        m.id = 0
        m.type = Marker.ARROW
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        # 用两个点给箭头指定首尾，比只给位姿可靠：长度固定 4 m，方向就是航迹向
        ang = course_to_viz_yaw(self.course)
        L = 4.0
        m.points = [Point(x=xv, y=yv, z=zv),
                    Point(x=xv + L * math.cos(ang), y=yv + L * math.sin(ang), z=zv)]
        m.scale.x, m.scale.y, m.scale.z = 0.5, 0.9, 1.1     # 杆径 / 头径 / 头长
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.6, 0.1, 1.0
        self.pub_veh.publish(m)

        # ---- 3D：艇体长方体（跟着位姿走，含真实深度） ----
        hull = Marker()
        hull.header = m.header
        hull.ns = "auv"
        hull.id = 2
        hull.type = Marker.CUBE
        hull.action = Marker.ADD
        hull.pose.position.x, hull.pose.position.y, hull.pose.position.z = xv, yv, zv
        # 注意：不能直接 hull.pose.orientation = q（q 是元组，rclpy 的类型转换会 abort），
        # 必须逐字段赋值
        hull.pose.orientation.x = q[0]
        hull.pose.orientation.y = q[1]
        hull.pose.orientation.z = q[2]
        hull.pose.orientation.w = q[3]
        hull.scale.x, hull.scale.y, hull.scale.z = self.args.hull_length, 0.45, 0.45
        hull.color.r, hull.color.g, hull.color.b, hull.color.a = 0.88, 0.9, 0.95, 1.0
        self.pub_hull.publish(hull)

        # ---- 3D：水面到艇体的一条竖线，直观显示当前深度 ----
        stem = Marker()
        stem.header = m.header
        stem.ns = "auv"
        stem.id = 3
        stem.type = Marker.LINE_LIST
        stem.action = Marker.ADD
        stem.pose.orientation.w = 1.0
        stem.scale.x = 0.08
        stem.color.r, stem.color.g, stem.color.b, stem.color.a = 0.4, 0.85, 1.0, 0.55
        stem.points = [Point(x=xv, y=yv, z=0.0), Point(x=xv, y=yv, z=zv)]
        self.pub_stem.publish(stem)

        self.publish_env(now)

        t = Marker()
        t.header = m.header
        t.ns = "auv"
        t.id = 1
        t.type = Marker.TEXT_VIEW_FACING
        t.action = Marker.ADD
        t.pose.position.x, t.pose.position.y, t.pose.position.z = xv, yv - 2.0, zv + 1.6
        t.pose.orientation.w = 1.0
        t.scale.z = 1.1
        t.color.r, t.color.g, t.color.b, t.color.a = 1.0, 1.0, 1.0, 1.0
        t.text = (f"u {self.speed:.2f} m/s   depth {self.z:.1f} m   "
                  f"course {math.degrees(self.course) % 360:.0f}deg")
        self.pub_lbl.publish(t)


    # ------------------------------------------------------------------ #
    def publish_env(self, stamp):
        """海底 + 水面两个大平面，只在 3D 视图里有意义（当空间参照）。"""
        size = 400.0
        for mid, (zc, color, thick, alpha) in enumerate([
                (-self.args.seabed_depth + 0.25, (0.55, 0.48, 0.36), 0.5, 1.0),   # 海底
                (0.0, (0.25, 0.55, 0.85), 0.05, 0.35)]):                          # 水面
            mk = Marker()
            mk.header.frame_id = VIZ_FRAME
            mk.header.stamp = stamp
            mk.ns = "env"
            mk.id = mid
            mk.type = Marker.CUBE
            mk.action = Marker.ADD
            mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = 0.0, 0.0, zc
            mk.pose.orientation.w = 1.0
            mk.scale.x, mk.scale.y, mk.scale.z = size, size, thick
            mk.color.r, mk.color.g, mk.color.b, mk.color.a = color[0], color[1], color[2], alpha
            self.pub_env.publish(mk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--odom-topic", default="/girona500/odometry")
    ap.add_argument("--min-step", type=float, default=0.15, help="轨迹取点间隔 [m]")
    ap.add_argument("--max-points", type=int, default=20000)
    ap.add_argument("--hull-length", type=float, default=1.5, help="艇体标记的长度 [m]")
    ap.add_argument("--seabed-depth", type=float, default=30.0,
                    help="海底深度 [m]，与场景里 seabed 的 z 一致")
    args, _ = ap.parse_known_args()

    rclpy.init()
    node = PathViz(args)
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
