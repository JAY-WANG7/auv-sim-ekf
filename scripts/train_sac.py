"""单文件 SAC 训练脚本（不依赖 CleanRL，但结构对齐 CleanRL 的 sac_continuous_action.py）。

为什么自己写一份
----------------
CleanRL 的 SAC 是面向 gym 的通用实现，这里只需要“能跑通我们自己的环境、能出曲线”：
* 环境是我们的 AUVPathEnv（10 Hz 决策，观测已归一化）；
* 训练完要能直接切到退化观测工况做对比（--quality）；
* 不需要 vector env、不需要 Atari 包装，代码越短越容易读懂和改。

用法：
    # 高质量观测
    python scripts/train_sac.py --quality high --steps 200000
    # 退化观测（对比实验）
    python scripts/train_sac.py --quality degraded --steps 200000
    # 试跑（几分钟出结果）
    python scripts/train_sac.py --steps 20000

产物：
    runs/sac_<quality>_<seed>/agent.pt        策略权重（eval_policy.py 直接读）
    runs/sac_<quality>_<seed>/train_log.csv   每回合的回报/成功率
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

# 小网络 + 小 batch，多线程反而拖慢（实测 23 线程时只有 6 步/s）
torch.set_num_threads(int(os.environ.get("AUV_NUM_THREADS", "2")))
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from auvsim.env import AUVPathEnv  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------- #
# 网络
# ---------------------------------------------------------------------- #
def mlp(inp, out, hidden=256, act=nn.ReLU):
    return nn.Sequential(
        nn.Linear(inp, hidden), act(),
        nn.Linear(hidden, hidden), act(),
        nn.Linear(hidden, out),
    )


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, act_limit, log_std_min=-5.0, log_std_max=1.0):
        super().__init__()
        self.net = mlp(obs_dim, act_dim * 2, act=nn.Tanh)
        self.act_limit = act_limit
        self.log_std_min, self.log_std_max = log_std_min, log_std_max

    def forward(self, obs):
        mu, log_std = self.net(obs).chunk(2, dim=-1)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        return mu, log_std

    def sample(self, obs):
        mu, log_std = self.forward(obs)
        std = log_std.exp()
        eps = torch.randn_like(mu)
        u = mu + std * eps
        a = torch.tanh(u)
        # tanh 采样的对数概率修正
        logp = (-0.5 * eps ** 2 - log_std - 0.5 * np.log(2 * np.pi)
                - torch.log(1 - a ** 2 + 1e-6)).sum(-1)
        return a, logp          # 动作已在 [-1,1]，与 env.action_space 一致

    def deterministic(self, obs):
        mu, _ = self.forward(obs)
        return torch.tanh(mu)


class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.q = mlp(obs_dim + act_dim, 1, act=nn.ReLU)

    def forward(self, obs, act):
        return self.q(torch.cat([obs, act], dim=-1)).squeeze(-1)


# ---------------------------------------------------------------------- #
# 经验池
# ---------------------------------------------------------------------- #
class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, size):
        self.o = np.zeros((size, obs_dim), np.float32)
        self.a = np.zeros((size, act_dim), np.float32)
        self.r = np.zeros((size, 1), np.float32)
        self.no = np.zeros((size, obs_dim), np.float32)
        self.d = np.zeros((size, 1), np.float32)
        self.size, self.i = size, 0

    def add(self, o, a, r, no, d):
        self.o[self.i], self.a[self.i], self.r[self.i] = o, a, r
        self.no[self.i], self.d[self.i] = no, d
        self.i = (self.i + 1) % self.size

    def __len__(self):
        return self.i if self.i < self.size else self.size

    def sample(self, bs):
        idx = np.random.randint(0, len(self), bs)
        return (torch.from_numpy(self.o[idx]), torch.from_numpy(self.a[idx]),
                torch.from_numpy(self.r[idx]), torch.from_numpy(self.no[idx]),
                torch.from_numpy(self.d[idx]))


# ---------------------------------------------------------------------- #
def evaluate(env, actor, seeds=(0, 1)):
    rets, succ = [], 0
    for sd in seeds:
        obs, _ = env.reset(seed=sd)
        done = False
        R = 0.0
        while not done:
            with torch.no_grad():
                a = actor.deterministic(torch.as_tensor(obs).unsqueeze(0)).squeeze(0)
            obs, r, term, trunc, info = env.step(a.numpy())
            R += r
            done = term or trunc
        rets.append(R)
        succ += int(info.get("success", False))
    return float(np.mean(rets)), succ / len(seeds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", default="baseline", choices=["high", "baseline", "degraded"])
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--buffer", type=int, default=300_000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--tau", type=float, default=0.01)
    ap.add_argument("--learn_start", type=int, default=2_000)
    ap.add_argument("--train_freq", type=int, default=1)
    ap.add_argument("--eval_every", type=int, default=20_000)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    run = args.outdir or f"runs/sac_{args.quality}_s{args.seed}"
    run = os.path.join(ROOT, run)
    os.makedirs(run, exist_ok=True)

    env = AUVPathEnv(sensor_quality=args.quality, seed=args.seed)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    act_limit = float(env.action_space.high[0])

    actor = Actor(obs_dim, act_dim, act_limit).to(args.device)
    q1, q2 = Critic(obs_dim, act_dim).to(args.device), Critic(obs_dim, act_dim).to(args.device)
    q1t, q2t = Critic(obs_dim, act_dim).to(args.device), Critic(obs_dim, act_dim).to(args.device)
    q1t.load_state_dict(q1.state_dict()); q2t.load_state_dict(q2.state_dict())

    q_opt = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=args.lr)
    a_opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    log_alpha = torch.tensor(np.log(0.2), requires_grad=True, device=args.device)
    alpha_opt = torch.optim.Adam([log_alpha], lr=args.lr)
    target_entropy = -float(act_dim)

    rb = ReplayBuffer(obs_dim, act_dim, args.buffer)

    obs, _ = env.reset(seed=args.seed)
    ep_ret, ep_len, ep_success = 0.0, 0, 0
    ep_log = []
    t0 = time.time()
    best = -1e9

    for global_step in range(1, args.steps + 1):
        if global_step < args.learn_start:
            a = env.action_space.sample()
        else:
            with torch.no_grad():
                a, _ = actor.sample(torch.as_tensor(obs).unsqueeze(0))
            a = a.squeeze(0).numpy()
        a_env = np.clip(a, -1.0, 1.0)
        nobs, r, term, trunc, info = env.step(a_env)
        done = term or trunc
        rb.add(obs, a_env, r, nobs, float(term))
        obs = nobs
        ep_ret += r
        ep_len += 1
        ep_success = int(info.get("success", False))

        if done:
            ep_log.append(dict(step=global_step, ret=ep_ret, len=ep_len,
                               success=ep_success, fail=info.get("fail", "ok")))
            if global_step % 2000 < ep_len and done:
                print(f"step={global_step:7d} ret={ep_ret:8.1f} len={ep_len:5d} "
                      f"succ={ep_success} t={time.time() - t0:6.0f}s")
            obs, _ = env.reset()
            ep_ret, ep_len = 0.0, 0

        if global_step >= args.learn_start and global_step % args.train_freq == 0:
            o, a_b, r_b, no, d_b = rb.sample(args.batch)
            o, a_b, r_b, no, d_b = (x.to(args.device) for x in (o, a_b, r_b, no, d_b))

            with torch.no_grad():
                na, nlogp = actor.sample(no)
                qn = torch.min(q1t(no, na), q2t(no, na)) - log_alpha.exp() * nlogp
                y = r_b + args.gamma * (1 - d_b) * qn.unsqueeze(-1)

            q1v, q2v = q1(o, a_b).unsqueeze(-1), q2(o, a_b).unsqueeze(-1)
            q_loss = F.mse_loss(q1v, y) + F.mse_loss(q2v, y)
            q_opt.zero_grad(); q_loss.backward(); q_opt.step()

            na2, logp = actor.sample(o)
            q_pi = torch.min(q1(o, na2), q2(o, na2))
            a_loss = (log_alpha.exp().detach() * logp - q_pi).mean()
            a_opt.zero_grad(); a_loss.backward(); a_opt.step()

            alpha_loss = -(log_alpha * (logp + target_entropy).detach()).mean()
            alpha_opt.zero_grad(); alpha_loss.backward(); alpha_opt.step()
            with torch.no_grad():
                log_alpha.clamp_(-10.0, 2.0)

            with torch.no_grad():
                for p, pt in zip(q1.parameters(), q1t.parameters()):
                    pt.data.mul_(1 - args.tau).add_(args.tau * p.data)
                for p, pt in zip(q2.parameters(), q2t.parameters()):
                    pt.data.mul_(1 - args.tau).add_(args.tau * p.data)

        if global_step % args.eval_every == 0:
            mret, msucc = evaluate(env, actor)
            print(f"[eval] step={global_step:7d} ret={mret:8.1f} success={msucc * 100:.0f}% "
                  f"alpha={log_alpha.exp().item():.3f}")
            if mret > best:
                best = mret
                torch.save({"actor": actor.state_dict(), "obs_dim": obs_dim,
                            "act_dim": act_dim, "act_limit": act_limit,
                            "quality": args.quality, "step": global_step},
                           os.path.join(run, "agent.pt"))

    torch.save({"actor": actor.state_dict(), "obs_dim": obs_dim, "act_dim": act_dim,
                "act_limit": act_limit, "quality": args.quality, "step": args.steps},
               os.path.join(run, "agent_final.pt"))
    with open(os.path.join(run, "train_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ep_log[0].keys()) if ep_log else ["step"])
        w.writeheader(); w.writerows(ep_log)
    print(f"训练结束，产物在 {run}")


if __name__ == "__main__":
    main()
