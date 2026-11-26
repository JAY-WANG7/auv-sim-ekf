#!/usr/bin/env bash
# 一次"跑航线 + 记 EKF 日志"的批量实验：起仿真器 → 起 EKF 节点 → 起跟踪节点 → 收尾。
#
#   ./ros2/run_ekf_eval.sh line 40 truth      # 跟踪节点用真值 odometry（对照组）
#   ./ros2/run_ekf_eval.sh line 40 ekf        # 跟踪节点用 /auv/ekf/odometry（实验组）
#   ./ros2/run_ekf_eval.sh circle 15 ekf
#
# 产物：
#   data/ekf_<shape>_<mode>.csv     EKF 估计 vs 真值（每帧一行）
#   data/<shape>_<mode>_track.csv   跟踪节点记录的轨迹（列见 path_follower_node.py）
#   /tmp/sf_<shape>_<mode>_{sim,ekf,fol}.log
#
# 为什么用 `set +u`：ROS 的 setup.bash 里有未绑定变量（AMENT_TRACE_SETUP_FILES），
# 开 `set -u` 会直接失败。为什么不用 pkill -f：命令行里含同样的字符串会把自己杀掉。
set +u

SHAPE="${1:-line}"
PARAM="${2:-40}"
MODE="${3:-truth}"
TAG="${SHAPE}_${MODE}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
cd "$ROOT" || exit 1

source /opt/ros/jazzy/setup.bash
source "$HOME/ros2_sf/install/setup.bash"

if [ "$MODE" = "ekf" ]; then
    ODOM_TOPIC="/auv/ekf/odometry"
else
    ODOM_TOPIC="/girona500/odometry"
fi

# 按形状给跟踪节点配参数
case "$SHAPE" in
    line)   SHAPE_ARGS="--shape line --length $PARAM" ;;
    arc)    SHAPE_ARGS="--shape arc --radius $PARAM --arc-deg 120" ;;
    circle) SHAPE_ARGS="--shape circle --radius $PARAM" ;;
    sine)   SHAPE_ARGS="--shape sine --length $PARAM --amplitude 6 --wavelength 40" ;;
    *) echo "未知形状 $SHAPE（line/arc/circle/sine）"; exit 1 ;;
esac

cleanup() {
    [ -n "$FOLLOWER" ] && kill "$FOLLOWER" 2>/dev/null
    [ -n "$EKF" ] && kill "$EKF" 2>/dev/null
    [ -n "$SIM" ] && kill "$SIM" 2>/dev/null
    sleep 1
}
trap cleanup EXIT

# 上一次没收干净会留下第二个仿真器：两套话题同时在线，推力被两份订阅者各发一遍，
# 艇会跑出两倍距离，EKF 日志里出现几十米的野值。所以先清场、再断言只有一个实例。
pkill -f "stonefish_simulator_[n]ogpu" 2>/dev/null
sleep 2

echo "== 启动仿真器 =="
SIM_BIN="$HOME/ros2_sf/install/stonefish_ros2/lib/stonefish_ros2/stonefish_simulator_nogpu"
# 直接起二进制而不是 `ros2 run`：这样 $! 就是真进程号，kill 得掉
"$SIM_BIN" /usr/local/share/Stonefish scenarios/girona500auv_dvl.scn 100 \
    > "/tmp/sf_${TAG}_sim.log" 2>&1 &
SIM=$!

for i in $(seq 1 40); do
    if ros2 topic list 2>/dev/null | grep -q "/girona500/odometry"; then break; fi
    sleep 0.5
done
sleep 2                      # 让 odometry 真正开始发布
N_SIM=$(pgrep -cf "stonefish_simulator_[n]ogpu")
if [ "$N_SIM" != "1" ]; then
    echo "!! 检测到 $N_SIM 个仿真器实例，先清理再重跑"; exit 1
fi

echo "== 启动 EKF 节点（记录 data/ekf_${TAG}.csv）=="
/usr/bin/python3 ros2/stonefish_ekf_node.py \
    --fix-noise 1.0 --record "data/ekf_${TAG}.csv" $EKF_ARGS \
    > "/tmp/sf_${TAG}_ekf.log" 2>&1 &
EKF=$!
sleep 3

echo "== 启动跟踪节点：$SHAPE=$PARAM，定位源 $ODOM_TOPIC =="
/usr/bin/python3 ros2/path_follower_node.py $SHAPE_ARGS --speed 1.2 --depth 8 \
    --odom-topic "$ODOM_TOPIC" --record "data/${TAG}_track.csv" \
    > "/tmp/sf_${TAG}_fol.log" 2>&1 &
FOLLOWER=$!

wait "$FOLLOWER"
echo "== 跟踪节点结束，收尾 =="
