# `auvsim/` 代码说明

这是整个项目里**唯一一份"真东西"**：一个三自由度欠驱动 AUV 的仿真 + 传感器 + 卡尔曼滤波 + 传统控制器 + 强化学习环境。
`scripts/` 里的脚本都只是调用它，`ros2/` 里的节点复用了其中的滤波器。

目标是让下面这条链完整跑通，且每一步都可检查：

```
真值动力学 → 传感器（加噪/丢帧） → EKF（融合/估计） → 制导 + 控制 → 推力/力矩 → 回到动力学
```

**建议的阅读顺序**：`model.py` → `sensors.py` → `ekf.py` → `guidance.py` → `control.py` → `sim.py`，最后看 `env.py`。
`metrics.py` 和 `plotting.py` 是"打分和画图"，随时可看。

| 文件 | 行数 | 一句话作用 | 什么时候会改它 |
|---|---|---|---|
| `model.py` | 200 | 三自由度动力学（RK4 积分） | 换艇型、改水动力系数 |
| `sensors.py` | 139 | IMU/DVL/罗盘/深度/USBL 的噪声与失效 | 改噪声大小、模拟丢包 |
| `ekf.py` | 193 | 9 状态扩展卡尔曼滤波 | 加传感器、调 R/Q |
| `guidance.py` | 166 | 直线/圆弧/S 形路径 + LOS 制导 | 加新航线 |
| `control.py` | 122 | 速度 PI + 航向级联 PID + 侧滑补偿 | 调参 |
| `sim.py` | 193 | 把上面几层串成闭环 | 改变仿真设置 |
| `metrics.py` | 96 | 跟踪/估计/一致性指标 | 加指标 |
| `plotting.py` | 106 | 出图（全英文标签） | 换图样式 |
| `env.py` | 266 | gymnasium 强化学习环境 | 改观测/奖励/训练设置 |
| `__init__.py` | 28 | 把所有类导出，`from auvsim import ...` | 加新类时 |

---

## 1. 数据流：一次仿真里发生了什么

以 `sim.py` 的一个时间步（`dt = 0.01 s`）为例：

```
        ┌──────────────────────────── 每 5 步（20 Hz）才算一次控制 ───────────────────────────┐
        │                                                                                     │
   z ──► 传感器 ──► EKF.predict/update ──► 估计值 est ──► LOS 制导 ──► 控制器 ──► (T, N) ──┤
   ▲                                                                                        │
   │                                                                                        │
   └──────────────────────────── 模型 RK4 积分（100 Hz）◄───────────────────────────────────┘
```

三条重要规则：

1. **物理 100 Hz，控制 20 Hz**。控制器不是每步都算，中间保持上一拍的 `T/N`（零阶保持），这样才接近真实艇载计算机。
2. **控制器只能看到 `est`（EKF 估计）**，看不到真值 `z`——除了 `SimConfig.use_truth=True` 这个"作弊模式"，用来给出"如果感知完美，能好到什么程度"的上界。
3. **误差分两套记**：`log["e"]` 是拿真值投影算的横向误差（写论文用这个），`log["e_est"]` 是控制器当时看到的估计误差。混用会导致"传感器越差、指标越好"的假象（详见第 5 节）。

---

## 2. 十分钟上手

```bash
cd /home/jay-wang/文档/deepseek-harness/default-workspace/auv_thesis

# 1) 最小验证：模型能不能正常加减速、转弯
python3 scripts/run_openloop.py

# 2) 闭环：EKF + LOS/PID 跟着三条航线走
python3 scripts/run_demo.py

# 3) 自己写脚本调用这个库
python3 - <<'PY'
import sys; sys.path.insert(0, ".")
from auvsim import line_path, ClosedLoopSim, SimConfig, tracking_metrics

log = ClosedLoopSim(line_path((0, 0), (120, 0)), cfg=SimConfig(T_task=120)).run()
m = tracking_metrics(log)
print("横向误差 RMS = %.3f m" % m["xtrack_rmse"])
print("完成度 = %.1f%%" % (m["progress"] * 100))
PY
```

依赖：`numpy` + `matplotlib`（系统 `python3` 就够）。只有 `env.py`（强化学习）需要 `gymnasium`，用
`/home/jay-wang/anaconda3/envs/rl-sf/bin/python` 跑。

---

## 3. 逐文件详解

### 3.1 `model.py` —— 动力学

**这是全项目的"物理真相"**，其他所有模块都在围着它转。

#### 状态向量

```python
z = [x, y, psi, u, v, r, T, Nm]     # 长度 NX = 8
IDX = dict(x=0, y=1, psi=2, u=3, v=4, r=5, T=6, Nm=7)
```

| 符号     | 含义            | 单位    | 说明                             |
| ------ | ------------- | ----- | ------------------------------ |
| `x, y` | 世界系位置         | m     | x 向北、y 向东                      |
| `psi`  | 航向            | rad   | **自北顺时针**，`wrap_pi` 折到 (-π, π] |
| `u, v` | 机体系纵向/横向速度    | m/s   | `u` 前进、`v` 向右为正                |
| `r`    | 偏航角速度         | rad/s | 右转为正                           |
| `T`    | **实际**推力（有滞后） | N     | 不是指令值                          |
| `Nm`   | **实际**偏航力矩    | N·m   | 不是指令值                          |


注意 `T / Nm` 也是状态：执行器有一阶滞后（`tau_thrust = 0.2 s`），指令发下去不会立刻到位。这是仿真"像真的"的关键细节之一。

#### 动力学方程

$$M\dot\nu + C(\nu)\nu + D(\nu)\nu = \tau,\qquad \dot\eta = R(\psi)\nu$$

矩阵在 `AUVParams` 里由参数算出来：

- `m11 = m - X_udot = 31.41`（附加质量，因为 `X_udot` 是负数所以是加）
- `m22 = m - Y_vdot = 65.98`
- `m33 = Iz - N_rdot = 8.33`

`f()` 里三行核心代码（`model.py:130-143`）：

```python
Cv = [-m22*vr*r,  m11*ur*r,  m22*vr*ur - m11*ur*vr]          # 科氏力/向心力
Dv = [-(X_u + X_uu|ur|)ur,
      -(Y_v + Y_vv|vr|)vr - Y_uv*ur*vr,                       # 横向阻尼 + 交叉流
      -(N_r + N_rr|r|)r  - N_uv*ur*vr]                        # 转艏阻尼 + 风标力矩
nu_dot = (tau - Cv - Dv) / [m11, m22, m33]
```

**为什么有 `Y_uv` 和 `N_uv`（很容易被忽略，但没有它就发散）**：
科氏项里 `m22*vr*ur - m11*ur*vr = (m22-m11)·u·v = 34.57·u·v` 是 Munk 力矩，会把艇往侧滑方向"甩"。
真实艇靠尾部的风标稳定性抵消它，所以必须补一个 `N_uv·u·v`，且 `N_uv > m22 - m11 = 34.57` 才能收敛。
本项目取 `N_uv = 50`（正值 = 恢复力矩）。**如果把它写成负的，艇会以 1.5 rad/s 一直转圈**——这是我实际踩过的坑。

#### 主要函数

| 函数 | 作用 |
|---|---|
| `AUVModel(params).f(z, T_cmd, N_cmd, current=None)` | 连续时间导数 `dz/dt` |
| `.step(z, T_cmd, N_cmd, dt=None, current=None)` | 一步 RK4，内部会 `wrap_pi` 并把 `T/Nm` 卡到物理限幅 |
| `.neutral_state(x, y, psi, u)` | 构造一个"干净"的初始状态 |
| `.trim_thrust(u_des)` | **稳态匀速所需的推力**，`= -(X_u + X_uu·u)·u`；u=1.2 时是 10.8 N |
| `simulate_open_loop(...)` | 模块级函数（**不是**类方法），先直线加速再满舵，返回 dict 时间序列 |

`trim_thrust` 很重要：控制器前馈、环境初始化、推力偏置都靠它，能省掉一大段"从 0 加速"的过渡。

#### 物理数字（用来判断模型是否合理）

| 输入 | 结果 |
|---|---|
| `T = 10.8 N` | 稳态 1.2 m/s |
| `T = 30 N`（满推） | 稳态约 2.17 m/s |
| `N = 3 N·m`（满舵）+ 1.2 m/s | `r ≈ 0.26 rad/s`，回转半径约 4.6 m |
| 侧滑扰动 1 m/s | 约 1 s 收敛（风标稳定性起效） |

如果换艇型，改 `AUVParams` 的系数后**先跑 `scripts/run_openloop.py`**，确认这几条还对得上，再进闭环。

#### 环境（海流）

`current_speed` / `current_dir` 打开后，流速会转到机体系从 `ν` 里减掉（`ur = u - uc`），所以阻尼和科氏项都按**相对流速**算——这是正确的做法（艇随流漂时不受阻力）。

---

### 3.2 `sensors.py` —— 传感器

作用：把真值 `z` 变成"带噪声、带偏置、会丢帧"的观测量。**没有这一层，EKF 就没有存在的意义。**

#### `SensorConfig`（全部默认值）

| 分组   | 参数                                         | 默认          | 单位       | 含义                                   |
| ---- | ------------------------------------------ | ----------- | -------- | ------------------------------------ |
| IMU  | `imu_rate`                                 | 100         | Hz       | 采样率                                  |
|      | `gyro_noise`                               | 0.008       | rad/s    | 角速度白噪声（≈0.5°/s）                      |
|      | `gyro_bias0`                               | 0.01        | rad/s    | 初始零偏（≈0.6°/s）                        |
|      | `gyro_bias_walk`                           | 2e-5        | rad/s/√s | 零偏随机游走                               |
|      | `accel_noise` / `accel_bias`               | 0.05 / 0.02 | m/s²     | 加速度计（目前只记录，不进 EKF）                   |
| DVL  | `dvl_rate`                                 | 8           | Hz       |                                      |
|      | `dvl_noise`                                | 0.01        | m/s      | 单轴速度噪声                               |
|      | `dvl_scale`                                | 0.005       | —        | 标度因数误差（乘性，0.5%）                      |
|      | `dvl_dropout`                              | 0.03        | —        | 单帧丢失概率                               |
|      | `dvl_min_alt` / `dvl_max_alt`              | 0.5 / 50    | m        | 超出这个离底高度就**测不到**（底跟踪失效）              |
| 罗盘   | `compass_rate`                             | 10          | Hz       |                                      |
|      | `compass_noise_deg`                        | 1.5         | °        | 白噪声                                  |
|      | `compass_bias_deg`                         | 2.0         | °        | 硬磁/安装偏差（常值）                          |
| 深度   | `depth_rate`                               | 5           | Hz       |                                      |
|      | `depth_noise` / `depth_bias`               | 0.08 / 0.1  | m        |                                      |
| USBL | `usbl_rate`                                | 1.0         | Hz       | 稀疏位置修正（相当于水面 USBL/GPS）               |
|      | `usbl_noise`                               | 1.5         | m        | 单轴，**这是位置误差的主要来源**                   |
|      | `usbl_outlier_prob` / `usbl_outlier_scale` | 0 / 8       | —        | 野值                                   |
|      | `usbl_blackout`                            | `()`        | —        | 中断区间，如 `((30, 60),)` 表示 30–60 s 没有定位 |
|      | `seed`                                     | 0           | —        | 随机种子，决定所有噪声实现                        |

#### `SensorModel`

```python
sm = SensorModel(SensorConfig(seed=1))
sm.altitude = 10.0        # 离底高度，影响 DVL 是否有效，需要外部设置
sm.true_depth = 20.0      # 真实深度，水平面模型里深度是"给定值"，不参与动力学
```

| 方法                    | 返回                        | 说明                                                  |
| --------------------- | ------------------------- | --------------------------------------------------- |
| `imu(z, nu_dot=None)` | `{gyro_r, accel}`         | 陀螺 = 真实 r + 零偏 + 白噪声；零偏每次调用都随机游走一点                  |
| `dvl(z)`              | `{u, v, valid, altitude}` | `u,v` 已经乘了 `(1+scale)` 并加了固定偏差；`valid` 由高度窗口和丢帧共同决定 |
| `compass(z)`          | `{psi}`                   |                                                     |
| `depth(z)`            | `{depth}`                 | 注意：**用的是 `self.true_depth`，不是 `z`**（水平面模型没有 z 状态）   |
| `usbl(t, z)`          | `{x, y, valid}`           | `valid=False` 表示处于中断区间                              |

**偏置在构造时抽一次**（`gyro_bias`、`dvl_bias`、`compass_bias`、`depth_bias`），之后保持不变；
只有陀螺零偏会缓慢游走。所以换 `seed` 等于换一套"这台传感器的个体差异"，同一 `seed` 结果可复现。

---

### 3.3 `ekf.py` —— 九状态扩展卡尔曼滤波

**这是论文的技术核心之一，值得花时间吃透。**

#### 为什么是这 9 个状态

```python
x = [x, y, psi, u, v, r, bg, bu, bv]
```

| 状态          | 为什么要估它                                   |
| ----------- | ---------------------------------------- |
| `x, y, psi` | 航迹跟踪直接用                                  |
| `u, v, r`   | 控制器算推力、做侧滑补偿要用                           |
| `bg`        | **陀螺零偏**：不估出来，航向会随时间线性漂                  |
| `bu, bv`    | **DVL 速度偏差**：主要来自标度因数误差和底跟踪失锁，不估出来位置会持续偏 |

#### 预测模型（`predict(dt)`）

采用"匀速 + 匀角速度"（CV/CT）近似：

$$\dot\psi = r,\quad \dot x = u\cos\psi - v\sin\psi,\quad \dot y = u\sin\psi + v\cos\psi,\quad \dot u = \dot v = \dot r = 0$$

速度和角速度本身不建模加速度，只靠过程噪声 `Q` 允许它们变化，再由 DVL/陀螺的观测"拉住"。
雅可比 `F = I + A·dt` 在 `ekf.py:101-108` 显式写出来（只有 4 个非零块，不用自动微分）。

**为什么不用加速度计积分**（论文里必须交代的建模假设）：
低成本 MEMS 加速度计零偏是 mg 量级，二次积分后位置误差按 $t^3$ 增长，3 分钟就能漂几百米，
比"陀螺 + DVL 航位推算"差得多。所以这里只用陀螺传播姿态、DVL 观测速度，加速度计暂时不用。

#### 更新（`_update`）

```python
y = z - H @ x                    # 新息
S = H P Hᵀ + R
nis = yᵀ S⁻¹ y                   # 归一化新息平方
if nis > χ²(0.999) 门限: 丢弃       # 野值抑制
K = P Hᵀ S⁻¹
x += K y
P = (I-KH) P (I-KH)ᵀ + K R Kᵀ    # Joseph 形式，保证对称正定
```

χ² 门限：1 维 10.83，2 维 13.82（`_CHI2_999`）。门限存在的意义：USBL 偶尔会给出离谱的野值，
不拦一下滤波器会被带偏；但门限太严会把正常量测也丢掉，所以要配合 NIS 统计一起看。

四个更新接口（`H` 的第二块就是对应的偏置状态，这是"能估出零偏"的关键）：

| 方法 | 观测 | `H` 非零列 | 频率 |
|---|---|---|---|
| `update_gyro(r_meas)` | 角速度 | `r` 和 `bg` | 100 Hz |
| `update_compass(psi)` | 航向 | `psi` | 10 Hz |
| `update_dvl(u, v)` | 机体系速度 | `u,bu` 与 `v,bv` | 8 Hz |
| `update_position(x, y)` | 位置 | `x, y` | 1 Hz |

#### 参数标定

```python
EKF.for_sensors(sensor_cfg)   # 按仿真用的噪声自动填 R
```

`R` 直接取传感器噪声的平方（真实系统里这一步对应查 datasheet 或做标定）。
`Q` 默认 `q = [2e-4, 2e-4, 1e-8, 0.05, 0.05, 0.02, 1e-9, 1e-7, 1e-7]`：

- `q_xy = 2e-4` 比"纯匀速"该有的大得多。原因：艇会转弯，CV 模型在转弯时是错的，必须留出模型误差余量。
  实测把它从 `1e-6` 提到 `2e-4`，3σ 覆盖率从 92.5% 升到 97.6%（理想 99.7%）。
- `q_psi = 1e-8` 很小，因为航向主要由陀螺 + 罗盘决定。

#### 输出

| 接口 | 内容 |
|---|---|
| `.state` | `{x, y, psi, u, v, r, bg, bu, bv}`（dict，方便控制器用） |
| `.sigma` | `{x, y, psi, u, v, r}`，即协方差对角线的平方根（1σ） |
| `.nis` / `.rejected` / `.n_updates` | 每个传感器的 NIS 序列、被拒帧数、更新次数 |
| `.uncertainty_features(t, t_last_fix)` | 8 维不确定性特征（6 个 σ + 距上次定位时长 + 位置 σ 范数），留给策略用 |

> 注：`env.py` 目前只取其中 3 个（`σ_x`、`σ_psi`、DVL 有效位）自己拼观测，`uncertainty_features` 是现成的备用接口。

**NIS 怎么读**：理论上 NIS 的均值应该 ≈ 1。如果某传感器 NIS 远大于 1，说明 `R` 给得太小（滤波器过于自信）；
远小于 1 说明 `R` 给得太大（浪费了信息）。实测基线工况下 `gyro=0.32, compass=0.55, dvl=0.05, pos=1.95`，
位置通道 1.95 偏大，提示 USBL 的实际误差比 1.5 m 略大（因为中断期间只能靠推算）。

---

### 3.4 `guidance.py` —— 路径与 LOS 制导

#### 路径的表示方式

不用"直线方程 + 圆弧方程"分别处理，而是统一成**稠密折线 + 弧长参数 `s`**：

```python
path = line_path((0, 0), (150, 0))     # 或 arc_path / sine_path
path.length      # 总长 [m]
path.pts         # (N, 2) 采样点
path.s           # (N,) 每个点的累计弧长
path.tan         # (N, 2) 每段单位切线
```

好处：三种路径共用同一套投影/切线/法向代码；`s` 可以直接当"走了多远"的观测给强化学习。

#### `project()` —— 把位置投影到路径上（最常用的函数）

```python
pr = path.project((x, y), s_prev, window=6.0)
# pr = {s, point, tangent, normal, e, psi_path}
```

- `s_prev` 给定时只在 `[s_prev - 6, s_prev + 12]` 的窗口内搜索：既快，又避免 S 形航线"串线"（跳到另一条分支）。
- 先找最近采样点，再在相邻两段上做**精确的线段投影**，得到亚采样精度的 `s`。
- `e = normal · (p - point)`，**`e > 0` 表示艇在航线右侧**（因为 y 向东、ψ 顺时针）。
- `psi_path = atan2(tan_y, tan_x)` 是路径方向的航向。

#### `LOSGuidance` —— 视线制导

```python
los = LOSGuidance(delta=1.5, k_i=0.02, int_limit=5.0, e_limit=20.0)
out = los.heading_command(path, (x, y), s_prev, dt)
```

$$\psi_d = \psi_{path} + \operatorname{atan2}\!\big(-(e + k_i\!\int\! e\,dt),\ \Delta\big)$$

| 参数 | 默认 | 作用 |
|---|---|---|
| `delta` | 1.5 | 前视距离：越小越"贴线"，但容易振荡；`SimConfig` 里实际用的是 **4.0** |
| `k_i` | 0.02 | 积分项，吃掉恒定侧向流（海流）造成的稳态偏差；`SimConfig` 里用 **0.01** |
| `e_limit` | 20 | 误差限幅，防止跑到天边后 `atan2` 给出极端指令 |
| `int_limit` | 5 | 积分限幅，防饱和 |

符号为什么是 `-e`：`e > 0`（在右边）时，要往左转才能回到航线，而左转 = 减小 ψ，所以修正项取负。
**这一条写反了，艇会越跑越偏**——`env.py` 里手写的 P 控制策略就踩过这个坑。

---

### 3.5 `control.py` —— 控制器

#### 为什么用"级联"而不是单层 PID

欠驱动 AUV 没有横向推力，转弯必然侧滑（`v ≠ 0`），导致"艏向 ≠ 航迹向"。
如果直接让艏向去追 LOS 给的期望航迹角，稳态会留下一个固定横向偏差；再叠加执行器滞后，
单层 PID 在误差大时很容易饱和振荡（**实测确实会：横向误差跑飞、航向 RMS 115°**）。

所以分两级：

```
外环（运动学）：e_ψ = ψ_ref - ψ  →  r_cmd = clip(k_psi·e_ψ, ±r_max)
内环（动力学）：N = N_hold(r_cmd) + k_r·(r_cmd - r)
```

`N_hold(r) = (|N_r| + |N_rr|·|r|)·r` 是模型里"维持这个角速度所需力矩"的直接反解，作为**前馈**，
让内环 PID 只需要修残差，积分负担大大减轻。`r` 由陀螺直接测得，比差分航向干净得多。

#### `ControlGains` 全部参数

| 参数 | 默认 | 单位 | 作用 |
|---|---|---|---|
| `kp_u` | 12 | N/(m/s) | 速度环比例 |
| `ki_u` | 2 | N/(m/s·s) | 速度环积分 |
| `k_psi` | 0.9 | 1/s | 航向误差 → 期望角速度 |
| `r_max` | 0.25 | rad/s | 期望角速度限幅（满舵约 0.26） |
| `k_r` | 4.0 | N·m/(rad/s) | 角速度误差 → 力矩 |
| `k_beta` | 1.0 | — | 侧滑补偿强度 |
| `k_slow` | 0.3 | — | 转弯减速强度 |
| `i_u_limit` | 4.0 | — | 速度积分限幅 |
| `fc_meas` | 1.2 | Hz | **测量低通截止频率** |
| `slew_T` | 12 | N/s | 推力变化率限制 |
| `slew_N` | 2.5 | N·m/s | 力矩变化率限制 |

#### 一次调用的完整流程（`__call__`）

1. **测量低通**：对 `u, v, r` 做一阶滤波（`fc_meas = 1.2 Hz`）。
   *不加这一层，DVL/陀螺的噪声会直接进 PID，推力在 ±0.5 N 高频抖动*——这是实测出来的，不是猜的。
2. **侧滑补偿**：`beta = atan2(v, u)`，`psi_ref = psi_d - k_beta·beta`。把"期望航迹角"换算成"期望艏向"。
3. **转弯减速**：航向误差大时把期望速度降下来（`u_d = u_cruise·(1 - k_slow·|e_ψ|)`），减小转弯半径。
4. **速度 PI**：`T = trim(u_d) + kp_u·e_u + ki_u·∫e_u`，前馈项让稳态几乎不需要积分。
5. **航向级联**：见上。
6. **速率限制**：`T/N` 每步最多变 `slew·dt`，模拟推进器/舵机惯性。
7. **饱和 + 抗积分饱和**：卡到 `[T_min, T_max]` / `±N_max`，并把被削掉的部分从积分里扣回一半。

返回 `(T, N)`；同时把内部量写进 `self.last`（`psi_d, psi_ref, beta, u_d, r_cmd, ...`），调试时很有用。

---

### 3.6 `sim.py` —— 闭环仿真

#### `SimConfig`

| 参数                        | 默认         | 说明                          |
| ------------------------- | ---------- | --------------------------- |
| `T_task`                  | 150        | 仿真时长 [s]                    |
| `dt`                      | 0.01       | 物理/滤波步长 [s]                 |
| `control_rate`            | 20         | 控制器频率 [Hz]                  |
| `init_lateral_offset`     | 3.0        | 初始横向偏差 [m]，**正 = 路径左侧**     |
| `init_heading_offset_deg` | 8.0        | 初始航向偏差 [°]                  |
| `u_cruise`                | 1.2        | 期望巡航速度 [m/s]                |
| `use_truth`               | False      | True = 控制器直接拿真值（理想感知上界）     |
| `depth` / `seabed_depth`  | 20 / 30    | 航行深度 / 海底深度，决定 DVL 离底高度     |
| `los_delta` / `los_ki`    | 4.0 / 0.01 | 传给 `LOSGuidance` 的前视距离和积分增益 |

#### 用法

```python
sim = ClosedLoopSim(path, params=None, sensor_cfg=None, gains=None, cfg=None, ekf=None)
log = sim.run()      # 返回 dict of numpy arrays
```

注意 `ekf=None` 时用的是**默认 R 的 EKF**，而不是按 `sensor_cfg` 标定的。
做"观测质量对比"实验时要显式传 `ekf=EKF.for_sensors(sensor_cfg)`（`run_quality_grid.py` 就是这么做的）。

#### `run()` 内部的顺序（很重要）

```
1) 用上一拍的 T/N 推进真值（RK4）
2) 采样传感器 → EKF.predict → update_gyro / (dvl) / (compass) / (usbl)
3) 每 ctrl_every 步：LOS 制导 → 控制器 → 新的 T/N
4) 记录
```

先推进再估计，会造成一步（10 ms）的延迟——但这正是真实系统的样子，不用"修"。

#### `log` 里的关键字段

| 字段 | 含义 | 陷阱 |
|---|---|---|
| `t, x, y, psi, u, v, r` | **真值** | |
| `T_act, N_act` | 实际执行（含滞后） | |
| `T_cmd, N_cmd` | 指令（20 Hz，其余步保持） | 算变化率要按 `ctrl_dt` 差分 |
| `ex, ey, epsi, eu, ev, er` | 估计误差 = 估计 − 真值 | |
| `px, py, ppsi` | EKF 估计轨迹 | 画图用这个 |
| `sx, sy, spsi, su` | 1σ | |
| **`e`** | **真值投影的横向误差** | 评估/写论文用这个 |
| **`e_est`** | **控制器看到的横向误差** | 别拿它算指标 |
| `s, psi_d` | 弧长进度 / 期望航向 | |
| `dvl_valid, fix_valid` | 本步 DVL / 定位是否有效 | |

以及 `path_pts, path_len, nis, nis_count, rejected, n_updates, sensor_cfg, params, sim_cfg, ctrl_dt`。

**为什么 `T_cmd` 是 20 Hz 而 `t` 是 100 Hz**：`metrics.py` 里算"推力变化率"时如果直接
`np.diff(T)/dt`，会把"零阶保持"误当成"抖动"，指标虚高 5 倍。正确做法是按 `ctrl_dt` 抽取再差分
（`n_ctrl = round(ctrl_dt/dt)`），`metrics.py` 已经处理好了。

---

### 3.7 `metrics.py` —— 指标

#### `tracking_metrics(log, t_settle=20.0)`

| 键                                          | 含义                                   |
| ------------------------------------------ | ------------------------------------ |
| `xtrack_rmse` / `xtrack_rmse_ss`           | 横向误差 RMS（全程 / 稳态 t>20 s）             |
| `xtrack_max` / `xtrack_max_ss`             | 最大横向误差                               |
| `xtrack_p95`                               | 95 分位（比 max 更能反映"常态最差"）              |
| `heading_rmse` / `_ss` / `heading_max_deg` | 航向误差                                 |
| `progress`                                 | 完成度 = `s_max / path_len`，卡在 [0,1.2]  |
| `thrust_rate` / `moment_rate`              | 控制量变化率 RMS（按 `ctrl_dt` 差分），**越小越平滑** |
| `thrust_rms` / `moment_rms`                | 控制量 RMS                              |
| `energy`                                   | 推进能耗 `∫ abs(T*u) dt` [J]，粗略估计        |
| `mean_speed`                               | 平均航速                                 |

为什么要分"全程 / 稳态"：初始 3 m 横向偏差和 8° 航向偏差的收敛过程会污染指标，
所以 `t > 20 s` 单独给一列。论文里两个都要报（一个说明"多快收回来"，一个说明"稳态有多准"）。

#### `estimation_metrics(log)`

| 键 | 含义 |
|---|---|
| `pos_rmse` / `pos_max` | 位置误差 |
| `yaw_rmse_deg` | 航向误差 |
| `vel_rmse` | 速度误差（u、v 合成） |
| `within_3sigma` | **3σ 覆盖率**：误差落在 3 倍标准差内的比例，理想 99.7% |
| `mean_sigma_pos` | 平均位置 1σ |

`within_3sigma` 是判断滤波器"诚实不诚实"的指标：覆盖率远低于 99.7% 说明滤波器过于自信（`R` 太小或 `Q` 太小），
反之过于保守。它和 NIS 是一对，一起看。

#### `format_report(tm, em, nis)`

把上面两组指标 + NIS 排成一段中文文本，直接 `print` 到终端。`scripts/run_demo.py` 用的就是它。

---

### 3.8 `plotting.py` —— 出图

```python
plot_overview(log, "figures/x.png", title="...")   # 2×2：轨迹 / 横向误差 / 航向 / 控制量
plot_estimation(log, "figures/y.png")              # 3×1：位置误差+3σ / 航向误差+3σ / 速度误差
plot_quality_grid(results, "figures/z.png")        # 多工况轨迹并排（目前没被脚本调用）
```

三个约定：

1. **全部英文标签**。matplotlib 默认字体没有中文，写中文会变成方块（除非手动配字体）。
2. `matplotlib.use("Agg")`：无显示器也能存图。
3. `dpi=140`、`savefig.bbox="tight"`：直接能贴进论文。

---

### 3.9 `env.py` —— 强化学习环境

**这一层是"把控制器换成策略网络"的接口。** 模型、传感器、EKF 完全复用上面几层，只有决策者变了。

#### 观测（13 维，全部归一化到大致 [-10, 10]）

| 索引 | 量 | 缩放 | 为什么给 |
|---|---|---|---|
| 0 | 横向误差 `e` | `/10` | 最直接的误差信号 |
| 1, 2 | `sin(e_ψ), cos(e_ψ)` | — | 用 sin/cos 避免 ±π 处不连续 |
| 3 | `u` | `/2` | 当前速度 |
| 4 | `v` | `/0.5` | 侧滑（欠驱动的特征量） |
| 5 | `r` | `/0.5` | 角速度 |
| 6 | `s / L` | — | 航线进度 |
| 7 | 距上次定位的时长 | `min(·,20)/20` | **感知退化的直接信号** |
| 8, 9 | 上一步动作 | — | 让策略知道自己刚做了什么（利于平滑） |
| 10 | `σ_x` | `/5` | **不确定性特征** |
| 11 | `σ_ψ` | `/20°` | **不确定性特征** |
| 12 | DVL 是否有效 | 0/1 | **不确定性特征** |

> 观测里的**误差、速度、航向、协方差全部来自 EKF 估计**，不是真值；上一帧动作是策略自己产生的。
> 真值只在 `info` 里（`info["e"]` 供评估用）——这是保证"训练时不作弊"的关键。

#### 动作（2 维，`[-1, 1]`）

```python
# trim_bias=True（默认）：以巡航推力为基准做残差控制
t0 = model.trim_thrust(u_cruise)          # ≈ 10.8 N
T = t0 + a[0]*(T_max - t0)   if a[0] >= 0 else  t0 + a[0]*(t0 - T_min)
N = a[1] * N_max                           # ±3 N·m
```

`a[0] = 0` 就是"保持巡航"，这是**训练能否学起来的分水岭**：早期版本用线性映射
`T = T_min + (a+1)/2·(T_max-T_min)`，随机探索出来的动作几乎都是"停车"，10 万步都学不会速度控制。
改成残差后 6 万步内就学会了巡航（详见 `README.md` 4.5 节）。

#### 奖励

```python
reward =  +1.0 · ds / (u_cruise · dt_ctrl)     # 沿航线前进的进度
          -2.0 · |e| / 10                       # 横向误差（用估计值）
          -0.5 · |e_ψ|                          # 航向误差
          -0.05 · Σ(a - a_prev)²                # 控制平滑（抑制抖舵）
        + 终局项：越界 -50 / 到终点 +100
```

- `ds` 用**真值投影**算（`pr_true`），因为进度是客观事实，不是感知量。
- 越界判定也用真值 `|e_true| > off_track`（默认 10 m），否则"估计偏差大"会被误判成"跑偏"。
- 到终点：`s >= L - 2`。
- 超时：`max_time`（默认 180 s）到点，`truncated=True`（不是失败，但也没完成）。

#### 观测质量四档（`QUALITY` 字典）

| 档位 | 关键改动 |
|---|---|
| `high` | 陀螺 0.003、罗盘 0.5°、DVL 0.005、USBL 0.8 m |
| `baseline` | 全部默认 |
| `degraded` | 陀螺 0.02、罗盘 3.5°+6° 偏置、DVL 0.06 且 15% 丢帧、USBL 4 m + 0.2 Hz |
| `severe` | 陀螺 0.04、罗盘 6°+10° 偏置、DVL 0.10 且 40% 丢帧、USBL 6 m + 0.1 Hz + 20–100 s 中断 |

**这四档只换 `SensorConfig`，模型/路径/奖励完全不动**——这样"高质量 vs 退化"才是干净的单变量对比，
这也是论文里"两类观测质量工况"最省事的实现方式。

#### 其他细节

- `_build_contact()` 每次 `reset` 都**重新抽一组噪声实现**（`seed` 来自 `self.rng`），避免策略过拟合某一组噪声。
- `reset(seed=...)` 会重建 `self.rng`，所以同一个 seed 的回合完全可复现。
- gymnasium 没装时自动降级为 shim（`Box` + `Env` 的极简替代），所以普通 `python3` 也能 `import auvsim.env`。

---

## 4. 符号与约定（最容易搞混的地方，建议先记这四条）

1. **世界系**：x 向北（前），y 向东（右），ψ 自北**顺时针**为正（右转为正）。
2. **`e > 0` 表示艇在航线右侧**。LOS 的修正项因此是 `atan2(-e, Δ)`。
3. **欠驱动**：只有 `T`（纵向）和 `N`（偏航力矩）两个输入，没有横向推力，横向只能靠转向产生的侧滑。
4. **单位**：长度 m、速度 m/s、角度内部一律 rad（打印报告时才转 deg）、力矩 N·m、推力 N。

---

## 5. 五个"看起来像 bug 但其实是设计"的地方

| 现象 | 原因 |
|---|---|
| 用估计值算出来的横向误差比真值小很多 | EKF 在"相信自己"时会把轨迹平滑掉。**评估必须用 `log["e"]`（真值投影）** |
| 推力曲线看起来抖 | 早期版本没加测量低通；现在 1.2 Hz 低通 + 速率限制后已明显平滑 |
| `T=0` 时艇还在慢慢滑行 | 阻尼是速度的函数，没有"刹车"，只有反向推力才减速 |
| 深度始终是常数 | 水平面 3-DOF 模型里深度不参与动力学；`true_depth` 只是给深度计和 DVL 高度用的 |
| `np.trapz` 在新 numpy 上报错 | numpy 2.x 改名 `trapezoid`，`metrics.py` 顶部做了兼容 |

---

## 6. 常见改法（配方）

**换艇型**：改 `AUVParams` 的系数 → 跑 `run_openloop.py` 看稳态速度和回转半径是否合理 → 再跑 `run_demo.py`。
若闭环发散，先查 `N_uv` 是否 `> m22 - m11`。

**加一条新航线**：用 `Path(pts)` 直接塞一组点（必须稠密，间距 0.05 m 量级），或照着 `sine_path` 写一个采样函数。

**改传感器质量**：只改 `SensorConfig` 的字段，不要在 `SensorModel` 里加 `if`。

**EKF 调参**：先看 `within_3sigma` 和 NIS。覆盖率低 → 调大 `Q` 或 `R`；NIS 某个通道常年 >>1 → 该通道 `R` 给小了。

**接真实 ROS 2 数据**：不用改 `ekf.py`，照着 `ros2/stonefish_ekf_node.py` 的写法，把话题回调喂给
`update_gyro/update_dvl/update_compass/update_position` 即可。
