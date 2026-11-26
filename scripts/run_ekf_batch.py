#!/usr/bin/env python3
"""批量跑"真值定位 vs EKF 定位"四航线对照，自带卡顿检测与自动重跑。

为什么需要它：`ros2/run_ekf_eval.sh` 一次只跑一条航线，手工连跑 8 次很烦；
更麻烦的是仿真器偶尔会被系统调度卡住几百毫秒，随后把攒下的步数一次性追上来，
这时 odometry 的**墙钟时间戳**和真实仿真时刻就对不上了（实测真值位置 0.5 s 内
跳 7 m，隐含速度 12 m/s）。这种记录不能进论文表格，必须识别出来重跑。

用法（在 `auv_thesis/` 下）：
    /usr/bin/python3 scripts/run_ekf_batch.py                 # 8 组全跑
    /usr/bin/python3 scripts/run_ekf_batch.py --shapes sine   # 只跑 sine 的两种模式
    /usr/bin/python3 scripts/run_ekf_batch.py --attempts 1    # 不重跑

判定标准：EKF 日志里真值轨迹的隐含速度 p99 > 3 m/s 判为卡顿作废（正常巡航 0.45 m/s）；
另外跟踪节点必须几乎走完航线（进度 < 85% 也重跑）。
"""
from __future__ import annotations

import argparse
import csv
import math
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHAPES = {"line": 40, "arc": 12, "circle": 15, "sine": 70}


def implied_speed(p: pathlib.Path) -> tuple[float, float, int]:
    """真值轨迹的隐含速度：返回 (p99, max, 重复时间戳行数)。"""
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    sp, dup, prev = [], 0, None
    for r in rows:
        t, x, y = float(r["t"]), float(r["x_true"]), float(r["y_true"])
        if prev is not None:
            dt = t - prev[0]
            if dt <= 1e-6:
                dup += 1
            else:
                sp.append(math.hypot(x - prev[1], y - prev[2]) / dt)
        prev = (t, x, y)
    if not sp:
        return float("inf"), float("inf"), dup
    sp.sort()
    return sp[int(0.99 * (len(sp) - 1))], sp[-1], dup


def path_length(shape: str, size: int) -> float:
    """按航线类型算总弧长（与跟踪节点构造的航线一致，但起点/朝向无关）。"""
    sys.path.insert(0, str(ROOT))
    from auvsim.guidance import arc_path, line_path, sine_path
    if shape == "line":
        path = line_path((0.0, 0.0), (float(size), 0.0))
    elif shape == "arc":
        path = arc_path((0.0, float(size)), size, -math.pi / 2, -math.pi / 2 + math.radians(120))
    elif shape == "circle":
        path = arc_path((0.0, float(size)), size, -math.pi / 2, -math.pi / 2 + 2 * math.pi)
    else:
        path = sine_path((0.0, 0.0), 0.0, float(size), 6.0, 40.0)
    return float(path.s[-1])


def progress(p: pathlib.Path, shape: str, size: int) -> float:
    """真值轨迹走了多远 / 航线总长。"""
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    if len(rows) < 2:
        return 0.0
    pts = [(float(r["x_true"]), float(r["y_true"])) for r in rows]
    dist = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
    return dist / max(path_length(shape, size), 1e-9)


def run_once(shape: str, size: int, mode: str, timeout: float) -> int:
    cmd = [str(ROOT / "ros2" / "run_ekf_eval.sh"), shape, str(size), mode]
    t0 = time.time()
    try:
        return subprocess.run(cmd, cwd=ROOT, timeout=timeout,
                              stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL).returncode
    except subprocess.TimeoutExpired:
        print(f"      超时 {timeout:.0f} s，强杀仿真器")
        subprocess.run(["pkill", "-f", "stonefish_simulator_[n]ogpu"])
        subprocess.run(["pkill", "-f", "path_follower_[n]ode"])
        subprocess.run(["pkill", "-f", "stonefish_ekf_[n]ode"])
        time.sleep(3)
        return 124
    finally:
        print(f"      耗时 {time.time() - t0:.0f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description="批量跑真值 vs EKF 四航线对照")
    ap.add_argument("--shapes", nargs="*", default=list(SHAPES),
                    help="要跑的航线（默认全跑）")
    ap.add_argument("--modes", nargs="*", default=["truth", "ekf"])
    ap.add_argument("--attempts", type=int, default=3, help="单组最多尝试次数")
    ap.add_argument("--timeout", type=float, default=420.0)
    ap.add_argument("--speed-limit", type=float, default=3.0,
                    help="隐含速度 p99 超过它判为卡顿作废 [m/s]")
    ap.add_argument("--progress-min", type=float, default=0.85)
    args = ap.parse_args()

    results = []
    for mode in args.modes:
        for shape in args.shapes:
            size = SHAPES[shape]
            ekf_csv = ROOT / "data" / f"ekf_{shape}_{mode}.csv"
            trk_csv = ROOT / "data" / f"{shape}_{mode}_track.csv"
            ok = False
            for i in range(args.attempts):
                print(f"### {shape:6s} {mode:5s} 第 {i + 1} 次", flush=True)
                rc = run_once(shape, size, mode, args.timeout)
                if not ekf_csv.exists():
                    print(f"      没生成 {ekf_csv.name}，重跑")
                    continue
                p99, mx, dup = implied_speed(ekf_csv)
                prog = progress(ekf_csv, shape, size) if ekf_csv.exists() else 0.0
                bad = []
                if rc == 124:
                    bad.append("跑超时（仿真器卡住，跟踪节点没走完）")
                if p99 > args.speed_limit:
                    bad.append(f"隐含速度 p99 {p99:.1f} m/s（卡顿）")
                if mx > 5.0:
                    bad.append(f"隐含速度峰值 {mx:.1f} m/s（卡顿瞬跳）")
                if prog < args.progress_min:
                    bad.append(f"航线进度 {prog:.0%}")
                print(f"      rc={rc} 速度 p99 {p99:.2f} max {mx:.2f} 重复戳 {dup} 进度 {prog:.0%}")
                if not bad:
                    ok = True
                    break
                print(f"      作废：{'；'.join(bad)}")
            results.append((shape, mode, ok, p99 if ekf_csv.exists() else float("nan")))
            time.sleep(3)

    print("\n=== 汇总 ===")
    for shape, mode, ok, p99 in results:
        print(f"{shape:6s} {mode:5s} {'OK  ' if ok else '作废'} 速度p99 {p99:.2f} m/s")
    n_bad = sum(1 for *_, ok, _ in [(a, b, c, d) for a, b, c, d in results] if not ok)
    if n_bad:
        print(f"{n_bad} 组作废；先别急着算表，检查是不是背景里有别的进程在抢 CPU")
        sys.exit(1)


if __name__ == "__main__":
    main()
