"""对比评估：SAC 策略 vs 传统 EKF+LOS+PID，在同一组观测质量/同一条航线上比。

指标口径
--------
* 横向误差：策略评估用环境每步 info["e"]（真值投影），传统控制器用 tracking_metrics 的 xtrack_rmse；
  两者都是“真值横向误差”，可以直接比。
* 成功率：跑到航线终点算成功；偏离 >15 m 或超时算失败。
* 能耗/平滑性：这里只给横向误差与速度，够论文里做一张对比表。

用法
----
    /home/jay-wang/anaconda3/envs/rl-sf/bin/python scripts/eval_policy.py \
        --agent runs/sac_baseline_s0/agent.pt --qualities high baseline degraded
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from auvsim.env import AUVPathEnv, QUALITY             # noqa: E402
from auvsim.ekf import EKF                             # noqa: E402
from auvsim.guidance import arc_path, line_path, sine_path  # noqa: E402
from auvsim.metrics import estimation_metrics, tracking_metrics  # noqa: E402
from auvsim.sensors import SensorConfig                # noqa: E402
from auvsim.sim import ClosedLoopSim, SimConfig        # noqa: E402
from train_sac import Actor                            # noqa: E402

PATHS = {
    "line": lambda: line_path((0.0, 0.0), (150.0, 0.0)),
    "arc": lambda: arc_path((0.0, 20.0), 20.0, -np.pi / 2, 0.0, ccw=True),
    "sine": lambda: sine_path((0.0, 0.0), 0.0, 140.0, 8.0, 70.0),
}


def load_actor(path):
    ck = torch.load(path, map_location="cpu")
    actor = Actor(int(ck["obs_dim"]), int(ck["act_dim"]), float(ck.get("act_limit", 1.0)))
    actor.load_state_dict(ck["actor"])
    actor.eval()
    return actor


def eval_rl(actor, quality, kind, seeds=(0, 1)):
    env = AUVPathEnv(path_kind=kind, sensor_quality=quality, random_start=False)
    rows = []
    for sd in seeds:
        obs, _ = env.reset(seed=sd)
        errs, rets, speeds = [], 0.0, []
        done = False
        while not done:
            with torch.no_grad():
                a = actor.deterministic(torch.as_tensor(obs).unsqueeze(0)).squeeze(0).numpy()
            obs, r, term, trunc, info = env.step(a)
            errs.append(info["e"])
            rets += r
            speeds.append(abs(env.z[3]))
            done = term or trunc
        rows.append(dict(ret=rets, rmse=float(np.sqrt(np.mean(np.square(errs)))),
                         success=bool(info.get("success", False)), speed=float(np.mean(speeds))))
    return {k: float(np.mean([r[k] for r in rows])) if k != "success"
            else float(np.mean([r[k] for r in rows])) for k in rows[0]}


def eval_classical(quality, kind):
    sc = SensorConfig(seed=0, **QUALITY[quality])
    cfg = SimConfig(T_task=150.0)
    log = ClosedLoopSim(PATHS[kind](), sensor_cfg=sc, cfg=cfg, ekf=EKF.for_sensors(sc)).run()
    tm, em = tracking_metrics(log), estimation_metrics(log)
    return dict(rmse=tm["xtrack_rmse"], success=float(tm["progress"] > 0.98),
                speed=float(np.mean(log["u"])), pos_rmse=em["pos_rmse"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="runs/sac_baseline_s0/agent.pt")
    ap.add_argument("--qualities", nargs="+", default=["high", "baseline", "degraded"])
    ap.add_argument("--paths", nargs="+", default=["line", "arc", "sine"])
    args = ap.parse_args()

    agent_path = args.agent if os.path.isabs(args.agent) else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), args.agent)
    actor = load_actor(agent_path)

    print(f"{'工况':<10}{'路径':<7}{'方法':<8}{'横向RMS':>10}{'成功':>7}{'均速':>8}")
    for q in args.qualities:
        for kind in args.paths:
            rl = eval_rl(actor, q, kind)
            cl = eval_classical(q, kind)
            print(f"{q:<10}{kind:<7}{'SAC':<8}{rl['rmse']:>10.3f}"
                  f"{rl['success'] * 100:>6.0f}%{rl['speed']:>8.2f}")
            print(f"{'':<10}{'':<7}{'EKF+PID':<8}{cl['rmse']:>10.3f}"
                  f"{cl['success'] * 100:>6.0f}%{cl['speed']:>8.2f}")


if __name__ == "__main__":
    main()
