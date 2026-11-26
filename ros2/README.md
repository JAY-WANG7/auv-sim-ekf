# Stonefish / ROS 2 侧：把仿真器当成"传感器数据源"

这一层不是为了"再写一遍仿真"，而是为了证明**纯 Python 那套东西能接真实接口**：
同一份 `auvsim/ekf.py`，输入从"仿真里现算的噪声量测"换成"ROS 2 话题"，其余不动。

## 0. 关键事实（都是实测过的，别踩）

| 事实 | 说明 |
|---|---|
| **z 轴向下为正** | `odometry.z = 5.5` ↔ `pressure ≈ 49.6 kPa` ↔ 水深 5 m。所有深度符号按这个来 |
| **`rclpy` 只在 `/usr/bin/python3`** | conda 的 python 会报 `No module named 'rclpy._rclpy_pybind11'` |
| **原场景没有 DVL、没有海底** | DVL 靠底跟踪，必须加海底，否则速度一直无效 |
| **`thruster_setpoints` 是 `std_msgs/Float64MultiArray`** | 归一化到 [-1,1]，顺序见下表 |

推进器顺序（由 `.scn` 里 `<actuator>` 的声明顺序决定）：

| index | 名称 | 位置 (x, y, z) | 用途 |
|---|---|---|---|
| 0 | ThrusterSurgePort | −0.3297, −0.2587, −0.021 | 纵向（左）|
| 1 | ThrusterSurgeStarboard | −0.3297, +0.2587, −0.021 | 纵向（右）|
| 2 | ThrusterHeaveBow | +0.5347, 0, −0.3137 | 垂向（首）|
| 3 | ThrusterHeaveStern | −0.5827, 0, −0.3137 | 垂向（尾）|
| 4 | ThrusterSway | −0.0627, +0.0307, −0.021 | 横向（本文按欠驱动假设置 0）|

## 1. 生成带 DVL 的场景

```bash
cd auv_thesis
python3 scenarios/make_dvl_scenario.py
```

改动：加 400×400 海底（z=+30）、加 DVL（8 Hz，`beam_angle=30°`，底跟踪高度 0.5–50 m）、
初始深度改到 10 m。生成 `scenarios/girona500auv_dvl.scn`。

## 2. 启动仿真器

```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_sf/install/setup.bash
ros2 run stonefish_ros2 stonefish_simulator_nogpu /usr/local/share/Stonefish \
    $PWD/scenarios/girona500auv_dvl.scn 100
```

检查话题：

```bash
ros2 topic list | grep girona500
ros2 topic hz  /girona500/dvl            # ≈8 Hz
ros2 topic echo /girona500/dvl --once    # velocity / altitude / velocity_covariance
```

`altitude ≈ 17.8 m` 表示底跟踪有效；`velocity_covariance[0] < 0` 表示该帧无效（滤波器约定）。

## 3. 实时 EKF 节点

```bash
source /opt/ros/jazzy/setup.bash && source ~/ros2_sf/install/setup.bash
/usr/bin/python3 ros2/stonefish_ekf_node.py --fix-noise 1.0 --fix-rate 1.0 --record ekf_log.csv
```

- 订阅：`/girona500/imu`、`/girona500/dvl`、`/girona500/pressure`、`/girona500/odometry`
- 发布：`/auv/ekf/odometry`（`nav_msgs/Odometry`）、`/auv/ekf/sigma`（σx, σy, σψ, σu, σv, σr）
- 落盘：`ekf_log.csv`（真值 vs 估计 vs 误差 vs 累计定位次数）
- 量测：陀螺（IMU 100 Hz 驱动 predict）、DVL 8 Hz、罗盘 10 Hz（`--compass-rate`）、
  位置修正 1 Hz（`--fix-rate`）

> 场景里没有 USBL，所以用 `odometry + 高斯噪声` **模拟**一个 1 Hz 的定位修正，
> 噪声大小由 `--fix-noise` 控制。论文里要写明这是"等效定位源"，不是真水声定位。
> 同理场景里也没有 `compass` 话题，罗盘量测用 `odometry` 的 yaw 加噪代替
> （`--compass-noise-deg`，默认 1.5°）。

退出后可以看到控制台上报的 `err`（米）和 `psi_err`（度），以及 σ 的收敛过程。

### 3.1 三个必须记住的实现细节

1. **坐标系镜像**（最容易错）。Stonefish 世界系 z 向下、机体 **+x 朝舱尾**、+y 朝左舷；
   `auvsim/ekf.py` 是按罗盘系写的（x 北、y 东、ψ 顺时针、v 向右）。换算：

   ```
   进话题 → EKF : x_c = x_s,  y_c = −y_s,  ψ_c = π − yaw_s,  r_c = −ω_z,
                  u_c = −v_x^b,  v_c = −v_y^b
   EKF → 话题   : 反向镜像回去，所以 /auv/ekf/odometry 与 /girona500/odometry **同构**，
                  跟踪节点只想换数据源时不需要改任何符号
   ```

   **那个 `π` 不能漏**：机体 +x 指向舱尾，而 EKF 的 ψ 是"运动方向"（u 沿 ψ）。
   漏掉 π 的后果很直观——滤波器以为艇朝反方向走，`x_est` 一路 +36 m 而 `x_true`
   一路 −40 m，位置估计镜像发散（这个坑是真踩过的，日志还在 `/tmp/sf_line_truth_ekf.log`）。

2. **必须调 `predict()`**。只做 `update()` 的滤波器在两次修正之间不航位推算，
   位置会"卡住"等下一次定位。这里用 IMU 回调的 `header.stamp` 算 dt 驱动 predict，
   DVL/罗盘/定位只负责修订。

3. **SIGTERM 要 flush CSV**。脚本收尾用 `kill` 结束节点，`rclpy.spin` 会抛
   `ExternalShutdownException`，必须捕获后走 `finally` 关文件，否则最后几十行丢在缓冲区里。

### 3.2 一键跑"真值定位 vs EKF 定位"对照组

```bash
./ros2/run_ekf_eval.sh line 40 truth    # 跟踪节点用真值 odometry（对照组）
./ros2/run_ekf_eval.sh line 40 ekf      # 跟踪节点用 /auv/ekf/odometry（实验组）
```

脚本负责：清场（防止残留仿真器造成"两套话题各收一份推力"）→ 起仿真器 → 起 EKF 节点
→ 起跟踪节点 → 跟踪节点自己走完航线后归零推力退出 → 收尾 kill。

产物：`data/ekf_<shape>_<mode>.csv` 与 `data/<shape>_<mode>_track.csv`。
汇总表与对比图：

```bash
/usr/bin/python3 scripts/eval_ekf_closed_loop.py     # → figures/ekf_closed_loop.png + _bars.png
```

跑 8 组（4 航线 × 真值/EKF）别手工来，用带卡顿检查的驱动脚本：

```bash
/usr/bin/python3 scripts/run_ekf_batch.py                  # 8 组全跑，坏记录自动重跑
/usr/bin/python3 scripts/run_ekf_batch.py --shapes circle --modes ekf
```

它每次跑完会检查两件事再决定要不要重跑：
真值轨迹的**隐含速度**（正常巡航 0.45 m/s，p99 超过 3 m/s 或峰值超过 5 m/s 说明仿真器卡过、
时间戳被压缩，这条记录不能进表格），以及跟踪节点是否走完了航线（进度 < 85%）。

### 3.3 过程噪声必须标定：`--q-xy` 的来历

同一个圆（R=15，seed 固定）只改位置过程噪声 `q_x = q_y`：

| `q_xy` | 位置 RMSE | 滤波器自报 σx | 2D 3σ 覆盖率 | 结论 |
|---|---|---|---|---|
| 2e-4（`auvsim/ekf.py` 默认） | 1.07 m | 0.17 m | 34.7% | 报"我很准"，其实差 1 m → **过自信** |
| 1e-2（本节点的默认） | 0.59 m | 0.32 m | 94.7% | 自洽（理想 98.9%） |

机理：位置修正只有 1 Hz、噪声 1 m，而 `q_xy = 2e-4` 让协方差收得极快，
卡尔曼增益只有 3% 左右——**修正几乎改不动状态**，误差就靠未建模的漂移自由游走；
同时 P 很小，滤波器"以为自己很准"，NIS 也更容易判正常量测为野值。

结论：过程噪声不是"越小越准"，它表达的是"你有多信自己的运动模型"。
判断标定是否合理不要只看 RMSE，要看 **3σ 覆盖率**（`scripts/eval_ekf_closed_loop.py`
会把它算进表里）——覆盖率和 RMSE 一起看，才知道滤波器是准还是只是自信。

> 注：`auvsim/` 纯 Python 链路里的 `2e-4` 是按那边的噪声模型调的，不要跟着改；
> 两个平台的可观测性不同（Stonefish 的 DVL 有波束几何、艇体有杠杆臂与侧滑），
> 各调各的才是对的。

### 3.4 NIS 门限会"自锁"：`--gate-recover`

实测踩到过一次很难查的故障：仿真器卡顿 → 量测突发 → 滤波器协方差过小 →
**所有后续更新都被 NIS 门限拒绝** → 状态失去修正，位置估计冻在一个点上
（日志里 `x_est/y_est` 连续几分钟一模一样），ψ 误差涨到 −96°，位置误差 46 m。

修法是 `push()` 里的恢复逻辑：某个传感器连续被拒 `--gate-recover`（默认 30）帧，
就把 `P` 膨胀 4 倍（σ 翻倍）再放这一帧进来，接受后计数清零。
这不是"绕过野值保护"，而是标准做法——野值保护的前提是协方差可信，而自锁恰恰说明它不可信了。

## 4. 闭环路径跟踪节点（可选）

```bash
/usr/bin/python3 ros2/path_follower_node.py --shape circle --radius 15 --depth 8
```

- 用当前位姿建航线（`--shape line|arc|circle|sine`，见下表），LOS + 级联控制算 (T, N)；
- 在**归一化指令域**做 PI（把"推进器+艇体"当整体对象，避免推力标定）；
- 加**曲率前馈** `r_ff = u·κ`：没有它，圆上会出现 u/R 量级的稳态偏差（实测修前 2.1 m、修后 0.2 m）；
- 差动分配到 0/1 号推进器，2/3 号同号做定深，4 号（sway）置 0；
- 走完航线后自动把推力归零再退出（`--stop-at-end 1`，默认开）——推力是电平信号，
  节点直接挂掉会让艇保持满推力继续冲。

| 航线 | 参数 | 例 |
|---|---|---|
| 直线 | `--length` | `--shape line --length 60` |
| 圆弧 | `--radius --arc-deg --turn` | `--shape arc --radius 12 --arc-deg 120` |
| 整圆 | `--radius --laps --turn` | `--shape circle --radius 15 --laps 2` |
| S 形 | `--length --amplitude --wavelength` | `--shape sine --length 80 --amplitude 6 --wavelength 40` |

`--turn +1` 右转（默认，实测 ψd 单调增大）、`-1` 左转。
若艇转向与指令相反，把 `--yaw-sign` 改成 `-1`（`inverted_setpoint="true"` 时正指令=前进，
但差动方向取决于安装朝向，必须实测确认）。

**可视化**：另有 `path_viz_node.py`（轨迹/箭头/文字/艇体/深度竖线/海底水面 → RViz）、
`auv_viz.rviz`（顶视正交，像海图）与 `auv_viz_3d.rviz`（Orbit 三维相机，能看见深度），
完整操作见 `docs/usage.md`；一键起全套用 `./ros2/start_demo.sh circle 15`。

## 4.5 实测出来的符号约定（最容易卡住人的地方）

Girona500 这个模型有几个反直觉的地方，我是逐条测出来的：

| 现象 | 实测结论 | 处理 |
|---|---|---|
| 正推力指令 → 艇却"倒着走" | 模型机体 **+x 指向舱尾**，前进时 `twist.linear.x < 0` | `--u-sign -1` |
| 航向 | `yaw` 是**绕 +z 逆时针**；艇的实际运动方向 = `yaw + 180°` | `--course-offset 180` |
| 世界系 | 位姿是右手系（y 向左为正），而 `auvsim` 的制导按**罗盘系**（y 向东为正）写 | 节点内做 x 轴镜像：`(x, −y)`、`yaw → −yaw`、`r → −r` |
| 差动方向 | index0 推力相对 index1 增大 → yaw 减小（镜像后 r 增大） | `--yaw-sign 1` |
| 垂推 | 正指令 = **上浮**（世界 z 减小） | `--heave-sign -1` |
| 压力 | 发布的是**表压 ρgh**（不含大气压），传感器装在 `z=-0.4` 处 | `depth = p/(ρg) + z_offset` |

验证方法（各 6 s 就够）：

```bash
# 直推对称 → 应该往前走
ros2 topic pub -r 20 /girona500/thruster_setpoints std_msgs/Float64MultiArray \
    "{data: [0.5, 0.5, 0.5, 0.5, 0.0]}"
# 差动 → 看 yaw 往哪边转，反了就把 --yaw-sign 取反
ros2 topic pub -r 20 /girona500/thruster_setpoints std_msgs/Float64MultiArray \
    "{data: [0.6, 0.2, 0.5, 0.5, 0.0]}"
ros2 topic echo /girona500/odometry --once
```

## 4.6 实测结果（40 m 直线，Stonefish 闭环）

`--speed 1.2 --length 40 --depth 8`，记录到 CSV 后画图（`scripts/plot_stonefish_track.py`）：

- 横向误差 RMS **0.218 m**，最大 0.716 m（最大值出现在跑出航线终点之后，属正常超调）；
- 平均速度 0.483 m/s（Stonefish 里推进器饱和在 0.5 m/s 左右，和指令 1.2 无关，属于执行机构限制）；
- 定深 8 m：从 10 m 收敛到 8.0 ± 0.58 m。

图：`figures/stonefish_track.png`。

> 附带结论：**课程向（course over ground）比艏向更适合做 LOS 的反馈量**——
> 艇有侧滑角，用艏向会在航线上留下 5–7° 的固定偏航，用速度方向就没有这个偏差。

## 5. 这一层在论文里怎么用

1. **一致性验证**：纯 Python 模型 vs Stonefish 在同一控制律下的轨迹/误差对比，
   说明"轻量化模型没有丢掉关键动力学"。
2. **接口可行性**：同一份 EKF 代码离线/在线都能跑，说明它不依赖仿真器的内部状态。
3. **不确定性来源**：`/auv/ekf/sigma` 随 DVL 丢帧/定位中断变化，
   这条曲线就是强化学习观测里那 3 维特征的物理依据。
