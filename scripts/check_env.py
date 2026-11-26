"""环境自检：随机策略 + 一个简单的“直线控制器”策略，确认接口和量纲都对。

跑法（必须用装了 gymnasium 的环境）：
    /home/jay-wang/anaconda3/envs/rl-sf/bin/python scripts/check_env.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from auvsim.env import AUVPathEnv  # noqa: E402


def run_episode(env, policy, seed):
    obs, info = env.reset(seed=seed)
    total, steps = 0.0, 0
    while True:
        a = policy(env, obs)
        obs, r, term, trunc, info = env.step(a)
        total += r
        steps += 1
        if term or trunc:
            break
    return total, steps, info


def random_policy(env, obs):
    return env.action_space.sample()


def p_controller(env, obs):
    """用观测里的 e、e_psi 直接拼一个 P 控制器，验证动作量纲合理。"""
    e = obs[0] * 10.0
    e_psi = np.arctan2(obs[1], obs[2])
    a_T = 0.2 - 0.5 * min(abs(e_psi), 1.0)          # 有航向误差就减速
    a_N = np.clip(1.2 * e_psi - 0.12 * e, -1, 1)
    return np.array([a_T, a_N], np.float32)


def main():
    for quality in ("high", "baseline", "degraded"):
        env = AUVPathEnv(sensor_quality=quality)
        print(f"\n=== 观测质量 = {quality} ===")
        print(f"obs dim = {env.observation_space.shape}, act = {env.action_space.shape}")
        for name, pol in (("random", random_policy), ("P控制", p_controller)):
            rets, succ, fails = [], 0, {}
            for seed in range(5):
                R, steps, info = run_episode(env, pol, seed)
                rets.append(R)
                succ += int(info.get("success", False))
                fails[info.get("fail", "ok")] = fails.get(info.get("fail", "ok"), 0) + 1
            print(f"  {name:<6} 回报={np.mean(rets):8.1f}  成功 {succ}/5  "
                  f"步数≈{steps}  终止原因={fails}")


if __name__ == "__main__":
    main()
