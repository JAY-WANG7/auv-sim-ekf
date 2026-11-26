#!/bin/bash
# 一键起 Stonefish 演示：仿真器（没在跑才起） + 可视化桥 + 跟踪节点
#
# 用法（在 auv_thesis/ 下，任意位置也行，脚本会自己 cd）：
#   ./ros2/start_demo.sh circle 15      # 半径 15 m 的整圆
#   ./ros2/start_demo.sh line 60        # 60 m 直线
#   ./ros2/start_demo.sh arc 12         # 半径 12 m、120° 圆弧
#   ./ros2/start_demo.sh sine 80        # 80 m、幅值 6 m、波长 40 m 的 S 形
#
# 跑完记得关：见 docs/usage.md 第 7 节（不要用 pkill -f，会杀掉自己）

set +u                     # ROS 的 setup.bash 在 set -u 下会因未绑定变量报错
SHAPE=${1:-circle}
SIZE=${2:-15}

cd "$(dirname "$0")/.." || exit 1
source /opt/ros/jazzy/setup.bash
source ~/ros2_sf/install/setup.bash

if pgrep -af "stonefish_simulator_[n]ogpu" >/dev/null; then
    echo "[1/3] 仿真器已在运行，跳过"
else
    echo "[1/3] 启动仿真器（约 8 s 起来）"
    nohup ros2 run stonefish_ros2 stonefish_simulator_nogpu /usr/local/share/Stonefish \
        scenarios/girona500auv_dvl.scn 100 > /tmp/sf_sim.log 2>&1 &
    sleep 8
fi

echo "[2/3] 启动可视化桥"
nohup /usr/bin/python3 ros2/path_viz_node.py > /tmp/sf_viz.log 2>&1 &
sleep 2

case "$SHAPE" in
    line)   ARGS="--shape line   --length $SIZE" ;;
    arc)    ARGS="--shape arc    --radius $SIZE --arc-deg 120" ;;
    circle) ARGS="--shape circle --radius $SIZE" ;;
    sine)   ARGS="--shape sine   --length $SIZE --amplitude 6 --wavelength 40" ;;
    *)      echo "未知形状：$SHAPE（可选 line / arc / circle / sine）"; exit 1 ;;
esac

echo "[3/3] 启动跟踪节点：$ARGS"
nohup /usr/bin/python3 ros2/path_follower_node.py $ARGS --depth 8 \
    --record "data/demo_${SHAPE}_track.csv" > /tmp/sf_follower.log 2>&1 &

echo
echo "三个后台进程已起。另开一个终端看 RViz："
echo "    rviz2 -d ros2/auv_viz.rviz"
echo "跟踪日志：  tail -f /tmp/sf_follower.log"
echo "CSV 记录：  data/demo_${SHAPE}_track.csv"
