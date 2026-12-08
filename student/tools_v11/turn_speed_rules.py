"""선회 중 속도 조절 규칙 겨루기 (12-01 사용자 "선회율을 적절하게 유지하는 방법 · 빠르게 도는 방법") -- 교수님 환경 (JSBSim F-16), CPU 만.

    python turn_speed_rules.py [--t 40]

20,000 ft 수평, 출발 400 ~ 650 kt 에서 기수 명령은 계속 +30 도 (최대 선회), 속도 명령만 규칙으로 (지금 속도를 보고 결정마다):
  plus      계속 + (가속)                       zero      계속 0 (출발 속도 목표 그대로)
  corner    500 kt 넘으면 - , 아니면 +         corner0   505 넘으면 - · 495 아래면 + · 사이면 0 (유지)
  dump      코너 (500) 까지 - , 닿은 뒤부터 +   minus     계속 - (감속)
속도 명령 규약: 0 이 아니면 목표 = 지금 속도 + 명령 (결정마다 다시), 0 이면 마지막 목표를 얼림.  명령 크기는 상관없다 (+-20 만 쓴다).
잰다: 90 · 180 · 360 · 720 도를 도는 데 걸린 시간 [초], 30 초 평균 선회율, 끝 속도.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDENT = HERE.parent
sys.path.insert(0, str(STUDENT / "viewer"))
sys.path.insert(0, str(STUDENT))
os.chdir(STUDENT)
os.environ.setdefault("AIRCOMBAT_SIM_DEVICE", "cpu")
import numpy as np  # noqa: E402

import sim_worker as W  # noqa: E402

DT, KT = 0.05, 0.514444
V0S = (400.0, 450.0, 500.0, 550.0, 600.0, 650.0)
CORNER = 500.0


def rule(name):
    state = {"reached": False}

    def f(v, t):
        if name == "plus":
            return 20.0
        if name == "zero":
            return 0.0
        if name == "minus":
            return -20.0
        if name == "corner":
            return -20.0 if v > CORNER else 20.0
        if name == "corner0":
            return -20.0 if v > CORNER + 5 else 20.0 if v < CORNER - 5 else 0.0
        if name == "dump":
            if v <= CORNER:
                state["reached"] = True
            return 20.0 if state["reached"] else -20.0
        raise ValueError(name)
    return f


RULES = ("plus", "zero", "corner", "corner0", "dump", "minus")
KO = {"plus": "계속 +", "zero": "계속 0", "corner": "코너 찾기 (+/-)", "corner0": "코너 찾기 + 유지 (0)", "dump": "코너까지 - 뒤 +", "minus": "계속 -"}


class _Straight:
    name = "straight"

    def reset(self):
        pass

    def act(self, info=None, obs=None):
        return (0.0, 0.0, 0.0)


def run(v0, rname, T):
    from my_env_config import Task
    from aircombat_gym.wvr.envs.base import Initial
    ic = Initial("lab", ((0.0, 0.0), (30000.0, 30000.0)), (0.0, 90.0), (v0, 450.0), (20000.0, 20000.0))
    blue = _Straight()

    class Lab(Task):
        swap_seats = False

        def sample(self, rng):
            return ic, blue

    env = Lab(action_mode="continuous", seed=0, selfplay=True, t_max=T + 1.0)
    env.reset(seed=0)
    c = env._combat
    f = rule(rname)
    psi, vs = [], []
    for k in range(int(T / DT) + 1):
        s = W._s9(c.ac["red"].state)
        v = math.sqrt(s[6] ** 2 + s[7] ** 2 + s[8] ** 2) / KT
        psi.append(s[5]); vs.append(v)
        _o, _r, term, trunc, _i = env.step(env.encode_action((30.0, f(v, k * DT), 0.0)))
        if term or trunc:
            break
    hd = np.degrees(np.unwrap(np.array(psi)))
    hd -= hd[0]
    times = {}
    for target in (90, 180, 360, 720):
        idx = np.where(hd >= target)[0]
        times[target] = idx[0] * DT if len(idx) else float("nan")
    i30 = min(len(hd) - 1, int(30 / DT))
    return times, hd[i30] / (i30 * DT), vs[i30], min(vs)


def main():
    T = float(sys.argv[sys.argv.index("--t") + 1]) if "--t" in sys.argv else 80.0
    print("## 규칙별 -- 90 · 180 · 360 · 720 도 도는 시간 [초], 30 초 평균 선회율 [도/초], 30 초 속도 · 최저 속도 [kt]")
    print("| 출발 | 규칙 | 90 도 | 180 도 | 360 도 | 720 도 | 30 초 평균 | 30 초 속도 · 최저 |")
    print("|---|---|---|---|---|---|---|---|")
    for v0 in V0S:
        res = {r: run(v0, r, T) for r in RULES}
        best = min(RULES, key=lambda r: (np.nan_to_num(res[r][0][360], nan=1e9), np.nan_to_num(res[r][0][720], nan=1e9)))
        for r in RULES:
            t_, avg, v30, vmin = res[r]
            mk = " **최고**" if r == best else ""
            print(f"| {v0:.0f} | {KO[r]}{mk} | " + " | ".join(f"{t_[a]:.1f}" for a in (90, 180, 360, 720)) + f" | {avg:.2f} | {v30:.0f} · {vmin:.0f} |", flush=True)


if __name__ == "__main__":
    main()
