# `scripts/` 使用说明

这里每个脚本都对应**一件具体的事**，而且都只调用 `auvsim/` 里的东西，脚本本身不含仿真逻辑。
建议按下面的顺序跑一遍，正好对应论文的三个层次：

```
① 模型对不对        →  run_openloop.py
② 传统方法能做到多好 →  run_demo.py  /  run_quality_grid.py
③ 强化学习怎么接     →  check_env.py → train_sac.py → eval_policy.py → plot_training.py
（可选）Stonefish 复核 →  ros2/path_follower_node.py（在 ros2/ 目录）→ plot_stonefish_track.py
```

## 0. 先搞清楚用哪个 Python

这台机器上**两个解释器各有各的用途**，混用是最常见的报错来源：

| 用途 | 解释器 | 说明 |
|---|---|---|
| 跑仿真、画图（①②） | `python3` | 系统自带，有 numpy + matplotlib |
| 跑强化学习（③） | `/home/jay-wang/anaconda3/envs/rl-sf/bin/python` | 有 gymnasium + torch |
| 跑 ROS 2 节点 | `/usr/bin/python3` | 只有它 import 得到 `rclpy` |

`conda activate rl-sf` 在这台机器上**不生效**（conda 装在 `~/anaconda3`，而 shell 初始化的是 `~/miniconda3`），
所以下面一律写绝对路径。

---

## 1. `run_openloop.py` —— 开环校验（先跑这个）

**目的**：在做任何闭环之前，确认"模型物理上说得通"。
它给三个阶跃工况各跑 80 s：`T=15N`、`T=15N + N=2N·m`、`T=-5N`（倒车），画出速度/角速度/航向/侧滑的响应。

```bash
python3 scripts/run_openloop.py
```

**输出**

- 图：`figures/openloop_response.png`（2×2：surge / yaw rate / heading / sway）
- 终端：稳态速度表 + 两个关键数字

```
T [N]   u_ss [m/s]
  -5.0     -0.744
   0.0      0.000
   5.0      0.744
  10.0      1.146
  15.0      1.458
  20.0      1.722
  25.0      1.956
  30.0      2.168

trim thrust for u=1.2 m/s: 10.80 N
trim thrust for u=1.5 m/s: 15.75 N
```

**怎么读**

- 速度在一两秒内收敛、没有超调 → 阻尼系数合理。
- `N=2 N·m` 时 `r ≈ 0.178 rad/s`、回转半径约 6.7 m；满舵 `N=3` 时 `r ≈ 0.26 rad/s`、半径 4.6 m。
- 侧滑 `v` 在转向后收敛到约 -0.23 m/s，且**不发散** → 风标稳定性（`N_uv`）起效了。
  如果 `v` 一直增长、航向一直转圈，说明 `AUVParams.N_uv` 不够大或符号错了。

**实现细节**：`steady_speed()` 用二分法反解阻尼方程 `T = -(X_u + X_uu|u|)u`，
负推力走递归（`-steady_speed(-T)`），所以倒车也能算。

---

## 2. `run_demo.py` —— 闭环演示（论文第一张结果表）

**目的**：用 9 状态 EKF 的估计值驱动 LOS 制导 + 级联 PID，跟踪三种航线，出指标和四张图。

```bash
python3 scripts/run_demo.py                    # 三条路径全跑（约 20 s）
python3 scripts/run_demo.py --only line        # 只跑直线，看完整报告
python3 scripts/run_demo.py --truth            # 控制器拿真值（理想感知上界，对照用）
python3 scripts/run_demo.py --seed 3 --speed 1.5
```

**参数**

| 参数 | 默认 | 作用 |
|---|---|---|
| `--truth` | 关 | 控制器直接用真值，跳过 EKF。用来回答"如果感知完美能好多少" |
| `--seed` | 0 | 传感器噪声种子，换一个就是"另一台艇的另一套噪声" |
| `--t` | 150 | 仿真时长 [s] |
| `--speed` | 1.2 | 期望巡航速度 [m/s] |
| `--offset` | 3.0 | 初始横向偏差 [m]（正 = 航线左侧） |
| `--heading-offset` | 8.0 | 初始航向偏差 [°] |
| `--only` | 无 | 只跑 `line` / `arc` / `sine` |

**三条航线的定义**（`build_paths()`）

| 名字 | 几何 | 长度 |
|---|---|---|
| `line` | (0,0) → (150,0) 直线 | 150 m |
| `arc` | 圆心 (0,20)、R=20，θ 从 -90° 到 0°（右转 90°） | 31.4 m |
| `sine` | 沿 +x 走 140 m，横向正弦摆幅 8 m、波长 70 m | ≈150 m |

**输出**

- 每条路径 `figures/demo_<name>.png`：2×2（俯视轨迹含 EKF 估计 / 横向误差 / 航向 / 控制量）
- 每条路径 `figures/est_<name>.png`：3×1（位置误差与 3σ / 航向误差与 3σ / 速度误差）
- 终端：`format_report` 的完整报告 + 最后一张汇总表

```
路径           横向RMS     横向max     航向RMS      完成度    位置RMSE
line         0.891     2.998      2.50   100.0%     0.818
arc          0.913     2.998      3.58   100.0%     0.814
sine         0.861     2.998      4.41   100.0%     0.790
```

**怎么读这些数**

- `横向max` 三条都是 2.998 m —— 那不是发散，就是**初始 3 m 横向偏差本身**（控制器的任务就是把它收掉）。
  所以一定同时看"稳态"那一列（`--only line` 的详细报告里，稳态 max 是 1.115 m）。
- `位置RMSE ≈ 0.81 m` 里有约 0.8 m 来自 USBL 1.5 m 噪声——**这就是论文的核心论据**：
  定位精度限制了跟踪精度，而 RL 的价值就在于"感知差的时候还能不能飞好"。
- 加 `--truth` 再跑一次，横向误差会降到 0.02 m 量级，两条曲线的差就是"感知损失"。

---

## 3. `run_quality_grid.py` —— 四档观测质量对比（论文第二张结果表）

**目的**：只改传感器质量（模型、路径、控制器全不动），看跟踪和估计怎么一步步变差。
这是论文里"两类观测质量工况对比"最直接的证据。

```bash
python3 scripts/run_quality_grid.py                # 直线
python3 scripts/run_quality_grid.py --path sine    # S 形
```

**四档条件**（`quality_conditions()`，注意 seed 都是 1，保证同一条噪声序列）

| 档位 | 改动 |
|---|---|
| `high` | 陀螺 0.003、罗盘 0.5°(偏置 0.5°)、DVL 0.005、USBL 0.8 m |
| `baseline` | 全默认 |
| `degraded` | 陀螺 0.02、罗盘 3.5°+6° 偏置、DVL 0.06 / 15% 丢帧 / 5 Hz、USBL 4 m / 0.2 Hz / 30–60 s 中断 |
| `severe` | 陀螺 0.04、罗盘 6°+10° 偏置、DVL 0.10 / 40% 丢帧 / 4 Hz、USBL 6 m / 0.1 Hz / 20–100 s 中断 |

**输出**

```
工况             横向RMS     横向max     航向RMS      完成度    位置RMSE     3σ覆盖  NIS_pos
high           0.443     2.998      4.71   100.0%     0.307   100.0%     1.92
baseline       0.883     2.998      5.62   100.0%     0.826    89.3%     2.19
degraded       6.813    10.160      7.49   100.0%     6.699    40.0%     4.54
severe        16.787    27.213     10.91   100.0%    16.777    23.2%     6.84
```

- 图 1 `figures/quality_<path>_traj.png`：四条轨迹叠在一起 + 横向误差随时间
- 图 2 `figures/quality_<path>_bars.png`：三个柱状图（横向 RMS / 位置 RMSE / 3σ 覆盖率）

**怎么读**

- 横向误差单调变差 0.44 → 0.88 → 6.8 → 16.8 m，**这就是"感知质量决定控制精度"的定量证据**。
- `3σ覆盖` 从 100% 掉到 23%：说明在严苛工况下滤波器已经"过度自信"——它自己以为准，实际不准。
  这一点在论文里值得单独讨论（也是"不确定性特征"要喂给策略的理由）。
- `NIS_pos` 从 1.92 涨到 6.84：同上，位置通道的 `R` 相对实际误差偏小。

> 注意：这里没有改控制器增益。有人会问"把 PID 调猛一点能不能救回来"——可以试，
> 但 degraded 下误差已经 6.8 m，靠调增益顶多改善 20–30%，救不回来。

---

## 4. `check_env.py` —— 环境自检（跑 RL 之前必做）

**目的**：确认 gymnasium 环境的接口、观测维度、动作量纲、奖励符号都对。
用"随机策略"和"手写 P 控制"各跑 5 个种子，对比成功率和终止原因。

```bash
/home/jay-wang/anaconda3/envs/rl-sf/bin/python scripts/check_env.py
```

**输出**（每档质量两行）

```
=== 观测质量 = baseline ===
obs dim = (13,), act = (2,)
  random 回报= -1279.0  成功 0/5  步数≈559  终止原因={'off_track': 5}
  P控制    回报=  -698.6  成功 5/5  步数≈802  终止原因={'ok': 5}
```

**怎么读**

- **P 控制必须 5/5 成功**。如果它都跑不完，说明环境本身（奖励/终止/观测符号）有问题，
  这时候去调 SAC 是浪费时间。
- 随机策略应该大部分失败（`off_track`）。如果随机都能成功，说明任务太简单，没有训练价值。
- `obs dim` 应该是 13（含不确定性特征）或 10（`use_uncertainty_features=False`）。

**里面那个 P 控制器**（`p_controller`）值得抄下来当 baseline：

```python
e      = obs[0] * 10.0                 # 反归一化
e_psi  = arctan2(obs[1], obs[2])       # 从 sin/cos 还原
a_T    = 0.2 - 0.5 * min(|e_psi|, 1)   # 有航向误差就减速
a_N    = clip(1.2*e_psi - 0.12*e, -1, 1)   # 注意 e 前面是负号！
```

`-0.12*e` 这个负号是符号约定的直接后果（`e>0` 在右侧，要左转）。写成 `+` 会让艇越跑越偏，
这个坑我踩过，`check_env.py` 就是为了把它钉死。

---

## 5. `train_sac.py` —— SAC 训练

**目的**：在 `AUVPathEnv` 上训练 SAC。**不依赖 CleanRL**，但结构（双 Q、target、自动熵、tanh 高斯）和
CleanRL 的 `sac_continuous_action.py` 一一对应，方便你对照着读。

```bash
# 后台训练（推荐，10 万步约 11 分钟）
cd /home/jay-wang/文档/deepseek-harness/default-workspace/auv_thesis
AUV_NUM_THREADS=2 /home/jay-wang/anaconda3/envs/rl-sf/bin/python -u \
    scripts/train_sac.py --quality baseline --steps 100000 --seed 0 \
    > runs/train_baseline.log 2>&1 &

tail -f runs/train_baseline.log      # 看进度
```

**参数**

| 参数 | 默认 | 说明 |
|---|---|---|
| `--quality` | baseline | `high` / `baseline` / `degraded` |
| `--steps` | 100000 | 总环境步数 |
| `--seed` | 0 | 随机种子（网络初始化 + 环境） |
| `--batch` | 256 | 每次梯度更新的批大小 |
| `--buffer` | 300000 | 经验池容量 |
| `--lr` | 3e-4 | actor / critic / alpha 共用 |
| `--gamma` | 0.99 | 折扣因子（10 Hz 决策下约 10 s 视野） |
| `--tau` | 0.01 | target 网络软更新系数 |
| `--learn_start` | 2000 | 前 2000 步纯随机探索，不训练 |
| `--train_freq` | 1 | 每步都做一次梯度更新 |
| `--eval_every` | 20000 | 每 2 万步用确定性策略评估 2 个种子 |
| `--outdir` | `runs/sac_<quality>_s<seed>` | 产物目录 |

**产物**

```
runs/sac_baseline_s0/
├── agent.pt          # 评估回报最高的那一版（eval_policy.py 读这个）
├── agent_final.pt    # 最后一版
└── train_log.csv     # 每回合一行：step, ret, len, success, fail
```

**关键实现点**（读代码时对照）

- `torch.set_num_threads(AUV_NUM_THREADS or 2)`：小网络多线程会**互相拖慢**。
  实测开满 23 核只有 6 步/s，限制到 2 线程后 150 步/s。
- 动作直接 `tanh` 到 `[-1,1]`，和环境动作空间对齐，不用额外缩放。
- 熵目标 `target_entropy = -act_dim = -2`，`alpha` 初值 0.2，`log_alpha` 夹在 `[-10, 2]`。
- `done = term or trunc`，但经验池里存的是 `float(term)`：**超时不算"真终止"**，
  否则策略会学到"拖到超时也没关系"。

**现状（诚实版）**：10–12 万步只能学会速度控制，横向误差 4.8–5.6 m，成功率 0–20%
（传统控制器是 0.45–0.89 m、100%）。原因和改进清单见 `README.md` 4.5 节，
最有效的一步已经把 `env.trim_bias` 打开了（`a_T=0` 就是巡航）。

---

## 6. `eval_policy.py` —— SAC 与传统控制器同台对比

**目的**：在**同一组观测质量、同一条航线**下，把训练好的策略和 EKF+LOS+PID 放在一起比。

```bash
/home/jay-wang/anaconda3/envs/rl-sf/bin/python scripts/eval_policy.py \
    --agent runs/sac_trim_s0/agent.pt \
    --qualities high baseline degraded \
    --paths line
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--agent` | `runs/sac_baseline_s0/agent.pt` | 相对路径按项目根目录解析 |
| `--qualities` | high baseline degraded | 可多选 |
| `--paths` | line arc sine | 可多选（每多一项就多一倍时间） |

**输出**

```
工况        路径     方法           横向RMS     成功      均速
high      line   SAC          4.821     0%    1.21
                 EKF+PID      0.446   100%    1.19
```

**口径必须说清楚（论文里要写明）**

- SAC 的横向误差来自环境每步的 `info["e"]`（**真值投影**）；
- 传统控制器用 `tracking_metrics(log)["xtrack_rmse"]`（也是**真值投影**）；
- 两边都是真值口径，可以直接比。**不要**一边用估计值一边用真值，那样结论会反。

`eval_classical()` 里显式构造了 `EKF.for_sensors(sc)`，保证两边用的是同一套传感器参数。

---

## 7. `plot_training.py` —— 训练曲线

```bash
python3 scripts/plot_training.py                        # 自动扫 runs/*/train_log.csv
python3 scripts/plot_training.py --logs runs/sac_trim_s0/train_log.csv
```

- 必须用**系统 `python3`**（rl-sf 环境里没装 matplotlib）。
- 输出 `figures/sac_training.png`，三个子图：回报（原始 + 20 点滑动平均）/ 成功率 / 回合长度。
- 多个 run 会画在同一张图上（图例是目录名），方便比较"加了 trim_bias 和没加"。

**怎么读**

- 回报曲线长期贴在 0 附近不动，说明策略在"苟着"（贴边慢速）；
- 回合长度突然涨到上限（1800 步）而成功率还是 0，说明它在跑但跑不完——通常是**超时**而不是跑偏；
- 成功率曲线抬头的位置，就是"值得多训 3 倍步数"的信号。

---

## 8. `plot_stonefish_track.py` —— Stonefish 闭环复核图

**目的**：把 `ros2/path_follower_node.py --record` 记下来的 CSV 画成图，证明"同一套算法在物理引擎里也成立"。

```bash
python3 scripts/plot_stonefish_track.py                       # 用 data/stonefish_track.csv
python3 scripts/plot_stonefish_track.py --csv /tmp/sf_track.csv
```

**输出**：`figures/stonefish_track.png`，三个子图（俯视轨迹 / 横向误差 / 速度与深度），并打印

```
cross-track RMS = 0.218 m, max |e| = 0.716 m
mean speed = 0.483 m/s, depth = 8.12 ± 0.58 m
```

**怎么读**

- 最大误差出现在**跑过航线终点之后**（`s` 卡在 40 m，艇还在往前冲），属于正常超调，不是控制发散；
- 平均速度 0.48 m/s 是被 Stonefish 里的推进器饱和限制住的（指令 1.2 也上不去），
  这一点在论文里要说明："仿真平台的执行机构模型与纯 Python 模型不同"；
- 深度从 10 m 收敛到 8 m 并保持，说明定深回路（两台垂推同号）也是对的。

CSV 的列：`t, x, y, course_deg, psi_d_deg, e, s, u, r, depth, port, starboard, heave`。

---

## 8.5 `plot_shapes.py` —— 多种航线并排对比

**目的**：把多次 Stonefish 实验（直线 / 圆弧 / 整圆 / S 形）画成一张四联图，
一眼看出"曲率越大，跟踪误差越大"，这张图适合当答辩 PPT 的一页。

```bash
python3 scripts/plot_shapes.py                    # 默认画 data/ 下的四条记录
python3 scripts/plot_shapes.py data/arc_track.csv data/sine_track.csv   # 只画指定文件
```

**输出**：`figures/stonefish_shapes.png`（每个子图标题里带横向 RMS 与平均航速）。

**怎么读**

- 四个子图的**坐标轴比例是 1:1**（`set_aspect("equal")`），所以能直接看航线几何对不对；
- 只统计到航线终点（`s ≤ 总弧长`），跑过终点后的超调不算进去；
- 实测：直线 0.218、圆弧 0.247、整圆 0.195、S 形 0.313 m —— 曲率变化越快越难，
  S 形的误差主要来自"前馈按 s∓1.5 m 估曲率"带来的相位滞后。

---

## 8.6 `plot_3d.py` —— 把一次实验画成三维轨迹图

```bash
ls data/                                                 # 看你有哪些实验记录
python3 scripts/plot_3d.py data/circle_track.csv --seabed 30 --downsample 15
python3 scripts/plot_3d.py data/demo_line_track.csv --out figures/track_3d_line.png
```

CSV 是 `ros2/path_follower_node.py --record <文件>` 写出来的（`./ros2/start_demo.sh <shape> <dist>`
会自动存成 `data/demo_<shape>_track.csv`）。没有就先跑一次，几秒钟的事。

路径写错不会抛裸的 `FileNotFoundError`：脚本会先试 `data/<同名文件>`，
实在找不到就把 `data/` 里现有的 CSV 全列出来。

| 参数 | 默认 | 作用 |
|---|---|---|
| `csv` | `data/circle_track.csv` | 任意 `path_follower_node.py --record` 出的 CSV |
| `--seabed` | `30` | 海底深度，只影响那条参照平面与虚线 |
| `--downsample` | `20` | 每隔几个点画一个（CSV 有几千行，全画会很慢） |
| `--out` | `figures/track_3d.png` | 输出文件 |

左图是三维轨迹：水面板（半透明蓝）、海底板（半透明棕）、艇走过的曲线，
外加每隔一段一根"水面→艇体"的青色竖线（就是深度）；右图是深度-时间曲线。
**不需要开仿真器**——只读 CSV，所以论文里想反复换视角重画很快。

为什么要它：RViz 的顶视图会把深度投影掉，三维图能把"定深"这件事画出来。

## 8.7 `run_ekf_batch.py` + `eval_ekf_closed_loop.py` —— 真值定位 vs EKF 定位

这两个是一对：前者负责**跑实验**（要起仿真器），后者负责**算表出图**（只读 CSV）。

```bash
/usr/bin/python3 scripts/run_ekf_batch.py                 # 4 航线 × 2 定位源，约 20 min
/usr/bin/python3 scripts/run_ekf_batch.py --shapes circle --modes ekf --attempts 3
/usr/bin/python3 scripts/eval_ekf_closed_loop.py          # → figures/ekf_closed_loop{,_bars}.png
```

`run_ekf_batch.py` 除了循环调用 `ros2/run_ekf_eval.sh`，还做一件很重要的事：
**判断这条记录能不能用**。仿真器偶尔会被系统调度卡住几百毫秒，然后把攒下的步数一次追完，
这时 odometry 的时间戳和真实仿真时刻对不上（实测真值位置 0.5 s 内跳 7 m、隐含速度 14 m/s）。
判据三条：隐含速度 p99 > 3 m/s、峰值 > 5 m/s、单组超时——任一命中就重跑（`--attempts` 次）。
实测 10 次里有 3 次会撞上，所以手工跑出来的数很可能混进了坏记录。

`eval_ekf_closed_loop.py` 的关键在那个"重建航线"：跟踪节点 CSV 里的 `e` 是**它自己以为**的
横向误差（EKF 模式下用的是估计位置），直接平均会把定位误差算成控制误差。所以它用每次实验的
起点与航迹向把同一条几何航线重建出来，再把 EKF 日志里的**真值轨迹**投影上去，得到真值口径的
横向误差；顺带算 2D 3σ 覆盖率（用滤波器自己报的 σ 归一化误差，正常应接近 98.9%）。

| 参数 | 默认 | 作用 |
|---|---|---|
| `--shapes` | 全部四条 | 要跑的航线 |
| `--modes` | `truth ekf` | 定位源 |
| `--attempts` | `3` | 单组最多尝试次数 |
| `--timeout` | `420` | 单组超时（秒），超时算作废 |
| `--speed-limit` | `3.0` | 隐含速度 p99 上限 [m/s] |

## 9. 一次性全跑（推荐给答辩前）

```bash
cd /home/jay-wang/文档/deepseek-harness/default-workspace/auv_thesis
python3 scripts/run_openloop.py                          # ~2 s
python3 scripts/run_demo.py                              # ~20 s
python3 scripts/run_quality_grid.py                      # ~10 s
python3 scripts/plot_stonefish_track.py                  # <1 s
/home/jay-wang/anaconda3/envs/rl-sf/bin/python scripts/check_env.py       # ~60 s
# 训练（可选，约 11 min）
AUV_NUM_THREADS=2 /home/jay-wang/anaconda3/envs/rl-sf/bin/python -u \
    scripts/train_sac.py --steps 100000 > runs/train_baseline.log 2>&1
python3 scripts/plot_training.py
/home/jay-wang/anaconda3/envs/rl-sf/bin/python scripts/eval_policy.py --paths line

# 需要 ROS 2 + 仿真器，约 20 min，可选
/usr/bin/python3 scripts/run_ekf_batch.py
/usr/bin/python3 scripts/eval_ekf_closed_loop.py
```

产物都在 `figures/`（图）和 `runs/`（模型与训练日志）。

---

## 10. 报错速查

| 报错 | 原因 | 解决 |
|---|---|---|
| `ModuleNotFoundError: gymnasium` | 用了系统 `python3` | 换 rl-sf 的解释器 |
| `ModuleNotFoundError: matplotlib` | 用了 rl-sf 的解释器画图 | 换系统 `python3` |
| `ModuleNotFoundError: rclpy` | 同上，或用了 conda 的 python | 用 `/usr/bin/python3` |
| `AttributeError: module 'numpy' has no attribute 'trapz'` | numpy 2.x 改名 | `metrics.py` 已兼容；自己的脚本用 `np.trapezoid` |
| 训练只有 6 步/s，风扇狂转 | torch 开满所有核 | `AUV_NUM_THREADS=2` |
| `SAC 成功率一直 0%` | 步数不够 / 动作空间太大 | 见 `README.md` 4.5；先确认 `check_env.py` 里 P 控制能 5/5 |
| 图里中文变方块 | matplotlib 没配中文字体 | 本项目图全用英文标签，自己加图时也照做 |
