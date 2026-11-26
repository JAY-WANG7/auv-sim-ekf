# 欠驱动 AUV 仿真平台（毕设用）

一套可跑、可改、可复现的 3 自由度欠驱动 AUV 仿真：**动力学模型 → 传感器噪声 → 9 状态 EKF → LOS 制导 + 级联 PID → 指标与出图**，
以及同源的 **Stonefish/ROS 2 接口** 和 **SAC 训练环境**。目标是让你在"改一行代码就能看到结果"的循环里，
把任务书里的技术指标一条条做出来。

## 1. 先说清楚"这个仓库能干什么"

| 任务书要求 | 本仓库对应 | 现在能不能跑 |
|---|---|---|
| 3-DOF 欠驱动 AUV 动力学模型 | `auvsim/model.py`（REMUS-100 量级参数，含 Munk 力矩/风标稳定项） | ✅ 开环阶跃已验 |
| 传感器模型（IMU/DVL/罗盘/深度/USBL） | `auvsim/sensors.py`（含 DVL 丢帧、底跟踪高度失效、USBL 中断） | ✅ |
| 多传感器融合（EKF） | `auvsim/ekf.py`（9 状态，NIS 卡方检验） | ✅ 位置 RMSE 0.82 m（原始 USBL 2D 约 2.1 m） |
| 传统控制对照（EKF + LOS + PID） | `auvsim/guidance.py` + `control.py` + `sim.py` | ✅ 三类航线完成度 100% |
| 直线 / 圆弧 / S 形航线跟踪 | `auvsim/guidance.py` 的三个构造函数 | ✅ |
| 两类观测质量工况对比 | `scripts/run_quality_grid.py`（4 档质量） | ✅ 横向误差 0.44→16.8 m 单调变差 |
| 观测不确定度作为特征 | `auvsim/env.py`（观测含 σx/σψ/上次定位时间/DVL 有效位） | ✅ |
| SAC 训练 | `scripts/train_sac.py`（单文件，不依赖 CleanRL） | ✅ 环境稳定，训练脚本已跑通 |
| Stonefish / ROS 2 仿真复核 | `scenarios/` + `ros2/` | ✅ 带 DVL 的场景已验证；ROS 2 闭环跟踪横向 RMS 0.218 m |

## 2. 五分钟跑起来

```bash
cd auv_thesis

# ① 开环：确认模型本身讲得通（阶跃响应、稳态速度）
python3 scripts/run_openloop.py            # 出 figures/openloop_response.png

# ② 闭环：三条航线，EKF + LOS + PID
python3 scripts/run_demo.py                # 出 figures/demo_{line,arc,sine}.png + est_*.png

# ③ 观测质量对比（论文里"感知退化"那张图）
python3 scripts/run_quality_grid.py        # 出 figures/quality_line_{traj,bars}.png
```

> **解释器**：②③ 只用 numpy + matplotlib，系统 `python3` 就够。
> 训练脚本需要 gymnasium/torch，用 conda 环境：
> `/home/jay-wang/anaconda3/envs/rl-sf/bin/python scripts/train_sac.py`

```bash
# ④ 强化学习：先自检环境，再训练
/home/jay-wang/anaconda3/envs/rl-sf/bin/python scripts/check_env.py
/home/jay-wang/anaconda3/envs/rl-sf/bin/python scripts/train_sac.py --quality baseline --steps 150000
/home/jay-wang/anaconda3/envs/rl-sf/bin/python scripts/eval_policy.py  # SAC vs EKF+PID 对比表
/home/jay-wang/anaconda3/envs/rl-sf/bin/python scripts/plot_training.py
```

```bash
# ⑤ Stonefish + ROS 2（需要两个终端，详见 ros2/README.md）
# 终端 1：仿真器
source /opt/ros/jazzy/setup.bash && source ~/ros2_sf/install/setup.bash
ros2 run stonefish_ros2 stonefish_simulator_nogpu /usr/local/share/Stonefish \
    $PWD/scenarios/girona500auv_dvl.scn 100
# 终端 2：把传感器话题喂进同一个 EKF（必须用系统 python，rclpy 不在 conda 里）
source /opt/ros/jazzy/setup.bash && source ~/ros2_sf/install/setup.bash
/usr/bin/python3 ros2/stonefish_ekf_node.py --record ekf_log.csv
```

```bash
# ⑥ 在 RViz 里看艇沿直线/圆/S 形跑（一键起三个后台进程）
# 详见 docs/usage.md：四种航线的完整命令、参数含义、出问题怎么查
./ros2/start_demo.sh circle 15        # line 60 / arc 12 / circle 15 / sine 80
rviz2 -d ros2/auv_viz.rviz            # 另开一个终端（顶视，像海图）
# rviz2 -d ros2/auv_viz_3d.rviz       # 想看三维（含真实深度）就用这份
```

## 3. 目录结构

```
auv_thesis/
├── auvsim/                  # 核心库（纯 Python，无 ROS 依赖，可单测）
│   ├── README.md            # ★ 每个模块在做什么、参数含义、为什么这么设计
│   ├── model.py             # 3-DOF 动力学：Munk 力矩、风标稳定、海流、RK4
│   ├── sensors.py           # IMU / DVL / 罗盘 / 深度 / USBL 的噪声与失效模型
│   ├── ekf.py               # 9 状态 EKF（x,y,ψ,u,v,r + 陀螺零偏 + DVL 速度偏差）
│   ├── guidance.py          # Path / 弧长投影 / LOS 制导
│   ├── control.py           # 速度 PI + 艏向级联 + 侧滑补偿 + 速率限制
│   ├── sim.py               # 离线闭环仿真（传统控制器）
│   ├── env.py               # gymnasium 环境（SAC 用，观测含不确定性特征）
│   ├── metrics.py           # 跟踪/估计/控制平滑性指标
│   └── plotting.py          # 出图（全英文标签，避免中文字体缺失）
├── scripts/                 # 可直接执行的实验脚本
│   └── README.md            # ★ 每个脚本怎么跑、参数含义、结果怎么读、报错速查
├── scenarios/               # Stonefish 场景（含 DVL 与海底，由 make_dvl_scenario.py 生成）
├── ros2/                    # ROS 2 节点：实时 EKF、路径跟踪（驱动 5 个推进器）、可视化
│   ├── README.md            # ★ 启动顺序、推进器顺序、实测出的符号约定
│   ├── path_follower_node.py # 跟踪节点：直线/圆弧/圆/S 形，20 Hz 发 5 个归一化推力
│   ├── path_viz_node.py     # 可视化桥：轨迹 + 箭头 + 艇体 + 深度竖线 + 海底/水面 → RViz
│   ├── stonefish_ekf_node.py # 把传感器话题喂进同一份 EKF
│   ├── auv_viz.rviz         # RViz 配置（Fixed Frame=map，顶视正交，像海图）
│   ├── auv_viz_3d.rviz      # 同上但相机是 Orbit，能看见深度（三维）
│   ├── viz_common.py        # 坐标换算：罗盘系(北/东/深) → RViz 显示系
│   └── start_demo.sh        # 一键起 仿真器 + 可视化桥 + 跟踪节点
├── figures/                 # 所有图（脚本自动生成）
├── runs/                    # 训练产物（agent.pt / train_log.csv）
└── docs/
    ├── roadmap.md           # ★ 分阶段路线：每一步做什么、怎么验收
    └── usage.md             # ★ 怎么跑直线/圆/圆弧/S 形 + RViz 里怎么看
```

代码细节看三份说明：`auvsim/README.md`（库怎么用、每个量的物理含义）、
`scripts/README.md`（每个脚本干什么、结果怎么读）、`docs/usage.md`（怎么跑航线、怎么看 RViz）。

## 4. 已经跑出来的结果（可以直接进论文初稿）

**闭环跟踪**（seed=0，150 s，初始横向偏差 3 m、航向偏差 8°）

| 航线 | 横向 RMS（全程/稳态） | 航向 RMS | 完成度 |
|---|---|---|---|
| 直线 | 0.891 / 0.832 m | 2.50° / 1.70° | 100% |
| 圆弧 | 0.913 m | 3.58° | 100% |
| S 形 | 0.861 m | 4.41° | 100% |

**状态估计**：位置 RMSE 0.82 m（USBL 单轴 1.5 m 噪声，二维原始约 2.1 m，相当于降 60%）；航向 2.04°；速度 0.021 m/s；3σ 覆盖率 97.6%，NIS≈1.95（滤波器自洽）。

**Stonefish 闭环复核**（`ros2/path_follower_node.py`，40 m 直线，指令速度 1.2 m/s、定深 8 m）

| 指标 | 结果 |
|---|---|
| 横向误差 RMS / 最大 | **0.218 m / 0.716 m** |
| 平均速度 | 0.483 m/s（受推进器饱和限制） |
| 定深 | 8.0 ± 0.58 m（从 10 m 收敛） |

图：`figures/stonefish_track.png`。同一个 `auvsim/ekf.py` 在 ROS 2 在线节点里也跑通了
（`ros2/stonefish_ekf_node.py`，30 s 记录 1759 行，静止时位置误差 0.08 m）。

**定位源 → 跟踪精度**（Stonefish，同一套 LOS+PID，只把定位源从真值换成 EKF 估计）

| 航线 | 真值定位 横向 RMS | EKF 定位 横向 RMS | EKF 位置 RMSE | 滤波器 2D 3σ 覆盖 |
|---|---|---|---|---|
| 直线 40 m | 0.116 m | 0.235 m | 0.395 m | 100.0% |
| 圆弧 R=12 (120°) | 0.166 m | 0.880 m | 0.867 m | 56.6% |
| 整圆 R=15 | 0.191 m | 0.810 m | 0.657 m | 89.9% |
| S 形 70 m | 0.283 m | 0.878 m | 0.852 m | 65.9% |

图：`figures/ekf_closed_loop_bars.png`（柱状对比）、`figures/ekf_closed_loop.png`（四条航线的真值/EKF 轨迹）。
口径说明：这里只统计到航线终点为止（过冲段不算），所以直线真值组的 0.116 m 比上面那张表的
0.218 m 小——上面是"全程含过冲"的口径，两种都留着，论文里注明用哪种即可。

> 这张表是"感知不确定性限制控制精度"最直接的证据：曲线上 **横向误差 ≈ 定位误差**
> （0.81 vs 0.66、0.88 vs 0.87、0.88 vs 0.85），也就是说控制器再准也没用，
> 它被"看不见自己在哪"卡住了；直线段例外（0.235 vs 0.395），因为控制器能把随机的定位噪声平均掉。
>
> 另一个必须写进论文的坑：这份数据是在 `--q-xy 1e-2` 下标定的。用 `auvsim/ekf.py` 的默认
> `2e-4` 时，整圆的位置 RMSE 是 1.07 m 但滤波器只报 σx=0.17 m、3σ 覆盖率只有 34.7%
> ——**过自信**。调大过程噪声后 RMSE 0.59 m、覆盖率 94.7%。所以"滤波器准不准"必须用
> 覆盖率验证，不能只看 RMSE（细节见 `ros2/README.md` §3.3）。

**观测质量 → 控制精度**（这张表就是论文的核心论据之一）

| 观测质量 | 横向 RMS | 位置 RMSE | 3σ 覆盖 |
|---|---|---|---|
| 高质量 | 0.443 m | 0.307 m | 100% |
| 基线 | 0.883 m | 0.826 m | 89.3% |
| 退化（USBL 0.2 Hz + 30–60 s 中断 + 罗盘 6° 偏置） | 6.813 m | 6.699 m | 40.0% |
| 严苛（USBL 20–100 s 中断 + DVL 40% 丢帧） | 16.787 m | 16.777 m | 23.2% |

> 结论可直接写成："在欠驱动 AUV 上，感知质量不是'精度问题'而是'能不能完成任务'的问题；
> 传统 EKF+LOS+PID 在 USBL 长时间中断时横向误差放大 20–40 倍，这正是引入学习型控制 + 不确定性特征的动机。"

## 4.5 强化学习现在到哪一步了（诚实版）

训练脚本能跑、环境稳定、指标能算，但**策略还没训好**。12 万步的实测：

| 观测质量 | SAC 横向 RMS | SAC 成功率 | EKF+PID 横向 RMS | EKF+PID 成功率 |
|---|---|---|---|---|
| 高质量 | 4.821 m | 0% | **0.446 m** | 100% |
| 基线 | 5.003 m | 0% | **0.894 m** | 100% |
| 退化 | 5.646 m | 0% | 6.772 m | 100% |

（`scripts/eval_policy.py` 生成；SAC 只训了 12 万步，且只测了直线）

读这张表要注意两件事：
1. **SAC 已经学会了速度控制**（均速 1.21 m/s，和传统控制器持平），但没学会贴线；
2. 退化工况下两者差距从 5.6 倍缩小到 1.2 倍——这正是"感知退化时学习型控制更有优势"的**苗头**，
   但以现在的训练量还不足以当作结论。

为什么没训好，以及怎么改（都验证过有效方向）：

| 问题 | 现象 | 改法 |
|---|---|---|
| 动作空间太大 | 推力范围 −10~30 N，随机探索几乎都是"停车" | **已改**：`env.trim_bias=True`，动作以巡航推力为基准做残差（a_T=0 即巡航），学会速度的步数从"学不会"降到 6 万步内 |
| 回合太长 | 150 m 直线要 125 s，一个回合 1800 步，梯度信号稀疏 | 训练初期把 `max_time` 降到 60–80 s，或把直线缩短到 80 m |
| 局部最优"贴边慢速" | 回报长期停在 −3000 左右，回合跑满但不前进 | 加大进度项权重、把越界阈值从 15 m 降到 8–10 m（`env(off_track=...)`），让失败更早发生 |
| 样本量不够 | 12 万步 ≈ 半小时 | 同类任务一般要 50 万–200 万步；先跑 `--steps 500000` 看曲线有没有抬头 |

## 5. 几个必须知道的坑（都踩过了）

1. **Stonefish 世界系 z 向下为正**：`odometry.z = 5.5` 对应 `pressure ≈ 49.6 kPa ≈ 5 m` 水深。
   你之前 README 里写"z 向上为正"是错的，写论文/画图前务必统一。
2. **`rclpy` 只在 `/usr/bin/python3` 里**：conda 的 `python3` 会报
   `ModuleNotFoundError: No module named 'rclpy._rclpy_pybind11'`。ROS 节点一律用系统 python。
3. **横向误差的符号**：`e > 0` 表示艇在**航线右侧**（y 向东、ψ 自北顺时针）。
   LOS 用 `ψ_d = ψ_path + atan2(−(e + k_i∫e), Δ)`，策略侧用 `a_N ∝ +e_ψ − e`，符号错一个就会越跑越偏。
4. **控制器必须有测量低通**：DVL/罗盘噪声直接进 PID，推力会在 ±0.5 N 上抖，
   指标里的"控制平滑性"会很难看（`ControlGains.fc_meas`）。
5. **`conda activate rl-sf` 在本机不生效**（conda 装在 `~/anaconda3`，不是 `~/miniconda3`），
   直接用绝对路径的解释器。
6. **训练时限制 torch 线程数**：默认会开满所有核（实测 2327% CPU、只有 6 步/s），
   `AUV_NUM_THREADS=2` 后提升到 150 步/s。
7. **rl-sf 环境里没有 matplotlib**：画图脚本（`plot_training.py`、`plot_stonefish_track.py`）用系统 `python3` 跑。
8. **Stonefish 的位姿是右手系（yaw 逆时针）、机体 +x 朝舱尾**，和 `auvsim` 的罗盘系差一个镜像，
   `ros2/path_follower_node.py` 里做了换算，详见 `ros2/README.md` 第 4.5 节。

## 6. 下一步

看 `docs/roadmap.md`：从"今天先把三条航线跑通"到"最后两周写对比实验"，每个阶段都给了命令和验收标准。
