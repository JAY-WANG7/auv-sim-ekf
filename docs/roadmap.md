# 分阶段路线：从"装了但不会用"到"能出论文图表"

> 这份文档回答两个问题：
> **① 怎么把 cleanrl / ROS 2 / stonefish / marine-gym 串起来，拿到航行器传感器数据并训练？**
> **② 怎么先抛开强化学习，用 EKF 融合 IMU/DVL 做航线跟踪，并且仿真出来？**
>
> 顺序很重要：**先做 ②，再做 ①**。因为 EKF + 传统控制是"标尺"——没有它，
> 你无法判断 SAC 学出来的东西是好是坏；而且它产出的数据（噪声、失效模式、指标口径）
> 直接决定强化学习环境怎么设计。

---

## 阶段 0：环境自检（半天）

目标：确认每条链路都不缺依赖，避免后面把时间浪费在环境问题上。

```bash
cd auv_thesis
python3 scripts/run_openloop.py          # 模型能跑 → 出阶跃响应图
python3 scripts/run_demo.py              # 闭环能跑 → 出三条航线图
python3 scripts/run_quality_grid.py      # 传感器/指标能跑
/home/jay-wang/anaconda3/envs/rl-sf/bin/python scripts/check_env.py   # gymnasium 环境能跑
```

验收：四条命令都不报错，`figures/` 下有图。

---

## 阶段 1：把纯 Python 仿真吃透（1 周）——"传感器数据到底长什么样"

**为什么先做这个**：Stonefish 里你只能看到话题名和数字，不知道"这数字为什么是这样"。
纯 Python 版本每一行都能打断点，最适合建立直觉。

这一周要做的事：

1. **看开环响应**：`figures/openloop_response.png`。看懂四件事：
   - 推力 15 N → 稳态速度 1.458 m/s；巡航 1.2 m/s 需要 10.8 N（这是后面控制器的前馈值）；
   - 力矩 2 N·m → 稳态艏摇角速度 0.178 rad/s，回转半径 6.7 m；
   - 航向角会一直累加（ψ 不 wrap 就会看到锯齿，这是正常的，评估时才 wrap）；
   - 倒车（T=−5 N）速度 −0.744 m/s：阻尼是二次的，所以正反向对称。
2. **看传感器模型**：`auvsim/sensors.py` 里每个 `SensorConfig` 字段都对应一个物理量，
   改一个值跑一次 `run_demo.py`，看指标怎么变。这是最快建立"噪声 → 估计 → 控制"因果链的方法。
3. **看 EKF**：`auvsim/ekf.py` 的 `predict`/`update_*`。重点理解为什么**不用加速度计积分位置**
   （MEMS 零偏二次积分，误差按 t³ 涨），以及 NIS 卡方检验是干什么的（判断滤波器自洽）。

验收：能对着 `figures/est_line.png` 讲清楚"罗盘噪声大时，航向误差怎么被 DVL 救回来"。

---

## 阶段 2：Stonefish 拿真实传感器数据（1–2 周）

**你的现状**：stonefish 1.6.0 + stonefish_ros2 都装好了，`girona500auv_ros.scn` 能跑，
但**原场景没有 DVL、没有海底**——DVL 靠底跟踪测速，没有海底就没有速度。

### 2.1 用带 DVL 的场景

```bash
# 场景是脚本生成的，改参数后重跑即可
python3 scenarios/make_dvl_scenario.py       # 生成 scenarios/girona500auv_dvl.scn

source /opt/ros/jazzy/setup.bash && source ~/ros2_sf/install/setup.bash
ros2 run stonefish_ros2 stonefish_simulator_nogpu /usr/local/share/Stonefish \
    $PWD/scenarios/girona500auv_dvl.scn 100
```

同时开另一个终端看话题：

```bash
ros2 topic list | grep girona500
ros2 topic hz /girona500/dvl          # 应该 ~8 Hz
ros2 topic echo /girona500/dvl --once # 看 velocity / altitude / velocity_covariance
```

**关键点**：`altitude ≈ 17.8 m` 说明底跟踪有效（DVL 的 `dvl_max_alt` 默认 50 m）。
把艇坐底或者开太深，altitude 掉到 0 附近，DVL 就该判失效——这正是"观测质量退化"的物理来源。

### 2.2 把话题喂进同一个 EKF（这是"仿真复核"的核心）

```bash
/usr/bin/python3 ros2/stonefish_ekf_node.py --record ekf_log.csv
```

它订阅 `/girona500/{imu,dvl,pressure,odometry}`，用**和离线仿真完全同一份** `auvsim/ekf.py`
做实时滤波，发布 `/auv/ekf/odometry` 和 `/auv/ekf/sigma`，并写 CSV。

验收：
- CSV 里 `err_x/err_y` 收敛到 1 m 量级（取决于 `--fix-noise`）；
- `ros2 topic echo /auv/ekf/sigma` 的 σ 在 DVL 丢帧时会涨、定位来了会掉——
  **这条曲线就是"不确定性特征"的物理来源**，后面要喂给策略。

### 2.3 （可选）闭环驱动

```bash
/usr/bin/python3 ros2/path_follower_node.py --speed 1.2 --length 60
```

它把 LOS+级联控制的结果拆成 5 个推进器的归一化指令发到 `/girona500/thruster_setpoints`。
**注意**：推进器/水动力是 Stonefish 自己的模型，和 Python 模型参数不同，
所以这里的增益是"指令域"的近似整定，看到艇沿直线走、横向误差收敛就算成功；
转向反了就把 `--yaw-sign` 改成 `-1`。

> 时间不够的话 2.3 可以不做，2.1+2.2 已经足够支撑"仿真复核"这一节。

---

## 阶段 3：EKF 深挖（1–2 周）——这是你论文的"感知"部分

现在你已经有一个能跑的滤波器，接下来是**让它可辩护**：

1. **Q/R 标定**：`EKF.for_sensors()` 按传感器 datasheet 噪声给 R；Q 靠 NIS 调
   （NIS 均值应≈量测维数，见 `metrics.py` 输出）。写一节"滤波参数整定"。
2. **失效场景**：`run_quality_grid.py` 已经给了 4 档。再补两个更极端的：
   - 只有 IMU（纯航位推算）→ 展示漂移；
   - DVL 长时间丢帧 + 罗盘偏置 → 展示"航向误差如何变成横向误差"。
3. **画出 3σ 包络**：`figures/est_*.png` 已经有；论文里写成"滤波器自洽性检验"。
4. **对比一个基线**：比如"只用 DVL 积分"或"互补滤波"，证明 EKF 的价值（一张表就够）。

**已经能直接用的东西**（2026-11-25 跑完）：`./ros2/run_ekf_eval.sh <shape> <size> truth|ekf`
把定位源从真值换成 EKF 做闭环对照，`scripts/run_ekf_batch.py` 批量跑、`scripts/eval_ekf_closed_loop.py`
出表出图。结果见主 README 第 4 节：曲线上横向误差从 0.12–0.28 m 涨到 0.81–0.88 m，
**几乎等于定位误差本身**——这条就是阶段 3 的主线论据。另外那次实验顺带暴露了两个真实问题
（可以直接写成论文的"工程实现"小节）：`--q-xy` 不标定时滤波器过自信（3σ 覆盖率 35%），
NIS 门限会让滤波器自锁（已加 `--gate-recover` 恢复）。

验收：能回答"为什么你的 EKF 在 USBL 中断 80 s 后还能把横向误差压在 X m"。

---

## 阶段 4：强化学习（3–4 周）

### 4.1 先想清楚"为什么用 RL"

传统控制器在**高质量观测**下已经很好了（0.44 m）。RL 的价值要在**退化观测**下体现：
策略可以直接看 σ、看"上次定位多久之前"，从而决定"现在该不该继续按航线走 / 该不该减速"。
这就是任务书里"融合感知不确定性"的落点，也是你论文的创新点。

### 4.2 环境已经写好了

`auvsim/env.py`：
- 10 Hz 决策，观测 13 维（前 10 维是几何/运动，后 3 维是 σx、σψ、上次定位时间、DVL 有效位）；
- 动作 2 维（推力、力矩），直接对应欠驱动（没有横向推力）；
- 奖励 = 沿航线进度 − 横向误差 − 航向误差 − 控制抖动，越界 −50 终止、到终点 +100。

### 4.3 两条训练路线，选一条

**路线 A（推荐，已经能用）**：`scripts/train_sac.py`
```bash
/home/jay-wang/anaconda3/envs/rl-sf/bin/python scripts/train_sac.py \
    --quality baseline --steps 150000 --seed 0
```
产物在 `runs/sac_baseline_s0/`，`agent.pt` 给 `eval_policy.py` 直接用。

**路线 B（用 CleanRL，你已经装了）**：CleanRL 的 `sac_continuous_action.py` 只认 `gym.make(env_id)`，
所以先把环境注册进去：

```python
# 在你自己的 runner 里（或直接改 cleanrl 的入口）
import gymnasium as gym
from auvsim.env import AUVPathEnv

gym.register(id="AUVPath-v0", entry_point="auvsim.env:AUVPathEnv",
             kwargs=dict(sensor_quality="baseline"))

# 然后按 cleanrl 的方式跑：
# python cleanrl/sac_continuous_action.py --env-id AUVPath-v0 --total-timesteps 150000
```

CleanRL 的好处是日志/曲线更全（TensorBoard、W&B），坏处是它的 wrapper 假设观测是图像/向量，
需要确认 `envs` 的 `VectorEnv` 能正确 reset（我们的 env 是标准 gymnasium API，一般没问题）。

> **不要**一上来就上 MarineGym / UUV-simulator：它们把场景、任务、控制器都封装好了，
> 你改不动里面的传感器噪声模型，也就没法做"观测质量"这个自变量。
> 等 4.4 的对比做完了，再拿它们做"泛化性验证"才有意义。

> **现状提醒（重要）**：仓库里已经跑过两轮训练（12 万步），**策略还没训好**：
> 速度控制学会了，横向误差 4.8–5.6 m，成功率 0–20%。原因和改进清单写在 `README.md` 第 4.5 节
> （`trim_bias` 残差动作、缩短回合、降低越界阈值、把步数提到 50 万以上）。
> 这恰好说明：**先把传统控制器做成标尺，再谈 RL** —— 否则你连"没学会"和"环境写错了"都分不清。

### 4.4 必须做的三组实验（论文的主体）

| 实验 | 自变量 | 要固定 | 期望结论 |
|---|---|---|---|
| A. 观测质量 | high / baseline / degraded | 同一策略、同一航线集 | 退化时 RL 相对传统控制的优势变大 |
| B. 不确定性特征消融 | 有 / 无 σ 那 3 维 | 其他全同 | 有特征时退化工况下的成功率更高 |
| C. 航线泛化 | 训练 line+arc+sine，测试未见过的 sine 参数 | 策略不变 | 不崩、误差可控 |

每组至少 3 个 seed，报均值±标准差。**单 seed 的结论在答辩时会被问死。**

验收：`scripts/eval_policy.py` 能一次性打出上面三张表的数字。

---

## 阶段 5：收尾（1–2 周）

- 把 `figures/` 里的图按论文章节重排；
- 用 `metrics.py` 的指标写"结果与分析"；
- 把"感知不确定性 → 控制精度"这条主线贯穿全文（这是你相对纯 RL 论文的差异点）。

---

## 附：你老师给的学习清单，怎么取舍

| 清单条目 | 现在要不要看 | 说明 |
|---|---|---|
| 强化学习数学原理（赵世钰） | **要，但只看前 6 讲** | MDP、值函数、策略梯度、Actor-Critic 四条够了；收敛性证明跳过 |
| 台湾大学李宏毅、吴恩达 | 当参考书查 | 卡住时查某一讲，不要从头刷 |
| HuggingFace deep RL course | **要，unit 1–4** | 和 CleanRL 配套最好，unit 5+ 的 PPO 细节可以跳 |
| Stable-Baselines3 | 选看 | 想快速验证"这个环境能不能学"时用，代码比 CleanRL 短 |
| CleanRL | **要** | 单文件实现，`sac_continuous_action.py` 逐行读一遍，比任何教程都值 |
| Gym / Gymnasium | **要**（半天） | 只要看懂 `reset/step/observation_space/action_space` 四件套 |
| ROS 2 | **要**（1 周） | 你已经有 stonefish_ros2 跑起来了，够用；重点学 topic/QoS/`ros2 bag` |
| Gazebo | **不用** | Stonefish 已经覆盖水下场景，Gazebo 的水下插件生态反而更差 |
| Stonefish | **要** | 重点看 `.scn` 里的 sensor/actuator 定义，你已有 DVL 场景 |
| UUV-simulator | 不用 | 老项目，ROS 1 生态，和你的 Jazzy 不兼容 |
| MarineGym | 最后再看 | 见 4.3 的说明 |
| W&B | 选看 | 本地训练用 CSV + matplotlib 就够；要对比多条曲线时再上 |
| 机器人硬件 | 不用 | 毕设是仿真 |

---

## 一句话总结

**先把"EKF + LOS/PID 在三种航线和四种观测质量下跑出可信的数字"做完（阶段 1–3），
再用同一个环境把控制器换成 SAC（阶段 4），最后用"观测质量 × 有无不确定性特征"两组对比把创新点讲出来（阶段 5）。**
