"""대회 피해 (조준 x 후방, 12-01 밤) 대조 -- GPU torch 판 · CUDA 교전 커널 · CPU 교수님 `arena.aim_aspect_rate` 셋이 같은 값을 내나.

    python gpu/aimaspect_verify.py [--n 20000]

1. 무작위 두 기체 상태 (사거리 근처에 몰아서) 로 torch `look_batch` 의 `damage_aa` 와 CPU `aim_aspect_rate(engagement.look(...))` 비교.
2. 같은 상태 · 잠금 넘긴 추적으로 CUDA `fused_combat.engage` 의 이번 스텝 피해 (`dealt`) 와 torch `BatchEngine` 식 (`damage_aa x DT`) 비교.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "templates" / "project_wvr"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import combat as C  # noqa: E402


def rand_states(n, g):
    """(n, 2, 9) [x, y, z, phi, theta, psi, vx, vy, vz] -- 두 번째 기체를 첫 번째 앞 0.1 ~ 1.7 km 에 몰아 사거리 안 판이 많게."""
    S = np.zeros((n, 2, 9))
    psi0 = g.uniform(-math.pi, math.pi, n)
    th0 = g.uniform(-0.15, 0.15, n)
    v0 = g.uniform(150, 330, n)
    off = g.uniform(-0.7, 0.7, n)                    # 시선이 기수에서 벗어난 각
    r = g.uniform(100, 1700, n)
    S[:, 0, 2] = 6096 + g.uniform(-100, 100, n)
    S[:, 0, 4], S[:, 0, 5] = th0, psi0
    S[:, 0, 3] = g.uniform(-1.2, 1.2, n)
    S[:, 0, 6] = v0 * np.sin(psi0) * np.cos(th0)
    S[:, 0, 7] = v0 * np.cos(psi0) * np.cos(th0)
    S[:, 0, 8] = v0 * np.sin(th0)
    los = psi0 + off
    S[:, 1, 0] = r * np.sin(los)
    S[:, 1, 1] = r * np.cos(los)
    S[:, 1, 2] = S[:, 0, 2] + g.uniform(-150, 150, n)
    psi1 = g.uniform(-math.pi, math.pi, n)
    th1 = g.uniform(-0.15, 0.15, n)
    v1 = g.uniform(150, 330, n)
    S[:, 1, 3] = g.uniform(-1.2, 1.2, n)
    S[:, 1, 4], S[:, 1, 5] = th1, psi1
    S[:, 1, 6] = v1 * np.sin(psi1) * np.cos(th1)
    S[:, 1, 7] = v1 * np.cos(psi1) * np.cos(th1)
    S[:, 1, 8] = v1 * np.sin(th1)
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    a = ap.parse_args()
    g = np.random.default_rng(0)
    S = rand_states(a.n, g)

    # 1. CPU 교수님 식
    from aircombat_gym.wvr import engagement as E
    from arena import aim_aspect_rate
    cpu = np.zeros((a.n, 2))
    for i in range(a.n):
        for k in (0, 1):
            me, foe = S[i, k], S[i, 1 - k]
            e = E.look(_Ac(me), _Ac(foe), cone_deg=C.WEZ_CONE_DEG)
            cpu[i, k] = aim_aspect_rate(e, C.WEZ_CONE_DEG)
    St = torch.tensor(S, dtype=torch.float64, device="cuda")
    tor = C.look_batch(St)["damage_aa"].cpu().numpy()
    d1 = np.abs(tor - cpu)
    print(f"1. torch damage_aa vs CPU aim_aspect_rate: 사거리 안 {int((cpu > 0).sum())} / {cpu.size}, 최대 차 {d1.max():.3g}")

    # 2. CUDA 교전 커널
    import fused_combat as FC
    out = {}
    for dt in (torch.float32, torch.float64):
        eng = C.BatchEngine(a.n, device="cuda", dtype=dt, aim_aspect=True, auto_reset=False)
        eng.S.copy_(torch.tensor(S, dtype=dt, device="cuda"))
        eng.track.fill_(5.0)
        eng.health.fill_(1.0)
        ref = C.look_batch(eng.S, eng.cone_deg)
        exp = torch.where(ref["in_wez"], ref["damage_aa"] * C.DT, torch.zeros_like(ref["damage_aa"]))
        _e, _done, _oc, _h, _t, dealt = FC.engage(eng)
        d2 = (dealt - exp).abs().max().item()
        same = torch.equal(dealt, exp)
        out[str(dt)] = (d2, same)
        print(f"2. {dt}: CUDA dealt vs torch damage_aa x DT -- 최대 차 {d2:.3g}, 비트 같음 {same}, 맞은 판 {int((dealt > 0).sum())}")
    ok = d1.max() < 1e-9 and all(v[0] < 1e-6 for v in out.values())
    print("통과" if ok else "불일치")
    return 0 if ok else 1


class _Ac:
    """`engagement.look` 이 읽는 기체 꼴 (state 9 개)."""

    def __init__(self, s):
        self.state = s
        x, y, z, phi, th, psi, vx, vy, vz = s
        self.x, self.y, self.h, self.phi, self.theta, self.psi = x, y, z, phi, th, psi
        self.vx, self.vy, self.vz = vx, vy, vz


if __name__ == "__main__":
    sys.exit(main())
