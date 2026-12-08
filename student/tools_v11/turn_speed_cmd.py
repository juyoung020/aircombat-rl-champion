"""선회 중 속도 명령이 선회율을 바꾸나 (12-01 사용자 "선회할 때 - 출력을 하면 선회율이 더 높아지나") -- CPU 만.

    python turn_speed_cmd.py [--t 30]

출발 속도 400 ~ 650 kt (20,000 ft 수평) 에서 기수 명령을 계속 +30 도 (최대 선회) 로 주고 속도 명령만 +20 · +10 · 0 · -10 · -20 kt 로 바꿔
시간대별 선회율 · 속도 · 고도를 잰다.  속도 명령 규약: 0 이 아니면 목표 = 지금 속도 + 명령 (결정마다 다시), 0 이면 목표를 얼림 (출발 속도 유지).
1. 교수님 환경 (JSBSim F-16, `aircombat_gym`) -- 대회가 도는 진짜
2. 학습 시뮬 (`gpu/combat.BatchEngine`, CPU 장치) -- 같은 결과인지
상대는 30 km 밖에서 곧게 (교전 없음).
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
import torch  # noqa: E402

import sim_worker as W  # noqa: E402  (행동 격자 환경 변수 -- 학습과 같은 121 x 81, _s9 · _st9)

V0S = (400.0, 450.0, 500.0, 550.0, 600.0, 650.0)
DVS = (20.0, 10.0, 0.0, -10.0, -20.0)
WIN = ((0.0, 5.0), (5.0, 15.0), (15.0, 30.0))
DT, KT, FT = 0.05, 0.514444, 0.3048


def summarize(psi, v_kt, h_ft, T):
    """프레임 (0.05 초) 마다 기수 [rad] · 속도 · 고도 -> 구간별 평균 선회율 [도/초] · 구간 끝 속도 · 고도 범위."""
    hd = np.degrees(np.unwrap(np.asarray(psi)))
    out = []
    for a, b in WIN:
        i0, i1 = int(a / DT), min(len(hd) - 1, int(b / DT))
        out.append(((hd[i1] - hd[i0]) / ((i1 - i0) * DT), v_kt[i1]))
    return out, float(np.min(h_ft)), float(np.max(h_ft))


class _Straight:
    name = "straight"

    def reset(self):
        pass

    def act(self, info=None, obs=None):
        return (0.0, 0.0, 0.0)


def run_jsbsim(v0, dv, T):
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
    psi, v, h = [], [], []
    for _ in range(int(T / DT) + 1):
        s = W._s9(c.ac["red"].state)
        psi.append(s[5]); v.append(math.sqrt(s[6] ** 2 + s[7] ** 2 + s[8] ** 2) / KT); h.append(s[2] / FT)
        _o, _r, term, trunc, _i = env.step(env.encode_action((30.0, dv, 0.0)))
        if term or trunc:
            break
    return summarize(psi, np.array(v), np.array(h), T)


@torch.no_grad()
def run_gpu_engine(T):
    from gpu import combat as C
    cases = [(v0, dv) for v0 in V0S for dv in DVS]
    n = len(cases)
    S0 = torch.tensor([[W._st9(dict(x=0.0, y=0.0, hdg=0.0, kt=v0)), W._st9(dict(x=30000.0, y=30000.0, hdg=90.0, kt=450.0))]
                       for v0, _ in cases], dtype=torch.float32)
    eng = C.BatchEngine(n, device="cpu", t_max=T + 1.0, auto_reset=False, spawn="arena")
    orig = eng._spawn
    eng._spawn = lambda k: S0.clone() if k == n else orig(k)
    eng.reset(seed=0)
    eng._spawn = orig
    acts = torch.zeros(n, 2, 3)
    acts[:, 0, 0] = 30.0
    acts[:, 0, 1] = torch.tensor([dv for _, dv in cases])
    rec = []
    for _ in range(int(T / DT) + 1):
        rec.append(eng.S.clone())
        eng.step(None, acts.to(eng.S.dtype))
    R = torch.stack(rec).numpy()                                     # (T, n, 2, 9)
    out = {}
    for i, case in enumerate(cases):
        v = np.sqrt((R[:, i, 0, 6:9] ** 2).sum(-1)) / KT
        out[case] = summarize(R[:, i, 0, 5], v, R[:, i, 0, 2] / FT, T)
    return out


def table(title, res):
    print(f"\n## {title} -- 선회율 도/초 (구간 끝 속도 kt), 고도 범위 ft")
    print("| 출발 | 속도 명령 | 0 ~ 5 초 | 5 ~ 15 초 | 15 ~ 30 초 | 고도 |")
    print("|---|---|---|---|---|---|")
    for v0 in V0S:
        best = max(DVS, key=lambda dv: res[(v0, dv)][0][1][0] + res[(v0, dv)][0][2][0])
        for dv in DVS:
            w, lo, hi = res[(v0, dv)]
            mark = " **최고**" if dv == best else ""
            print(f"| {v0:.0f} | {dv:+.0f}{mark} | " + " | ".join(f"{tr:.2f} ({vk:.0f})" for tr, vk in w) + f" | {lo:,.0f} ~ {hi:,.0f} |")


def main():
    T = float(sys.argv[sys.argv.index("--t") + 1]) if "--t" in sys.argv else 30.0
    res = {}
    for v0 in V0S:
        for dv in DVS:
            res[(v0, dv)] = run_jsbsim(v0, dv, T)
    table("교수님 환경 (JSBSim)", res)
    table("학습 시뮬 (GPU 엔진, CPU 장치)", run_gpu_engine(T))


if __name__ == "__main__":
    main()
