"""RViz 显示用的坐标换算（被 path_follower_node.py 与 path_viz_node.py 共用）。

为什么要换一个坐标系
--------------------
仿真器（Stonefish）的世界系是 ``world_ned``：x 向北、y 向东、**z 向下为正**。
RViz 习惯的是"z 向上"，而且大家看俯视图时习惯**上北、右东**。

所以这里定义了一个只用于显示的坐标系 ``auv_viz``：

    x_viz =  y_compass   （东 → 屏幕右）
    y_viz =  x_compass   （北 → 屏幕上方）
    z_viz = -z_world     （深度变成负高度，水面是 z=0，艇在下面）

    compass 系（制导用的）：x 北、y 东、ψ 自北顺时针
    Stonefish 的 odometry：  position x=p.x(北), y=p.y(东), z=深度(向下)

注意 auv_viz 是个"左手系"，但它只用来画图，不参与任何物理计算，
所以无所谓——目的是让 RViz 的顶视图看起来跟一张海图一样。
"""
from __future__ import annotations

import math

VIZ_FRAME = "auv_viz"


def compass_to_viz(x_c: float, y_c: float, z_world: float):
    """罗盘系位置 (北, 东) + 世界系深度 → RViz 显示系 (东, 北, -深度)。"""
    return (float(y_c), float(x_c), float(-z_world))


def course_to_viz_yaw(course_c: float) -> float:
    """罗盘航向（自北顺时针）→ auv_viz 里相对 +x 轴的标准逆时针角（弧度）。

    北 = +y_viz、东 = +x_viz，所以朝北（course=0）对应 +y 方向，即 +90°。
    """
    return 0.5 * math.pi - float(course_c)


def yaw_to_quat(yaw: float):
    """绕 z 轴转 yaw 的四元数 (x, y, z, w)。"""
    return (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))
