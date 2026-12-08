"""교수님 엔진 (CPU JSBSim) 에서 맞대결을 돌려 두 기체의 상태를 스텝마다 적는다 (보상 판별 검증용, docs/리워드_설계_판10.md 6 절).

    python record_traj.py <out.npz> <procs> <A 스펙>|<B 스펙>|<시드 시작>|<시드 수> [...]

판마다 (T, 24) = t, 빨강 9 (x y h phi theta psi vx vy vz), 파랑 9, 체력 2, 조준 유지 2, 사거리 2.  첫 줄은 출발 상태.
"""
import multiprocessing as mp
import os
import sys

import numpy as np

STUDENT = r"C:\aircombat-rl-private\student"
sys.path.insert(0, STUDENT)


def _one(job):
    seed, a, b, a_red = job
    import torch
    torch.set_num_threads(1)
    import my_h2h
    import my_weird_bots  # noqa: F401
    try:
        import my_bt  # noqa: F401
        import my_bt2  # noqa: F401
    except Exception:
        pass
    from aircombat_gym.wvr.envs import base
    from aircombat_gym.wvr.baselines import BY_NAME
    rows = []

    def row(c):
        out = [c.t]
        for s in ("red", "blue"):
            st = c.ac[s].state
            k = base._kin(st)
            out += [k.x, k.y, k.h, st.phi, k.theta, k.psi, k.vx, k.vy, k.vz]
        eng = getattr(c, "_eng", None)
        out += [c.health["red"], c.health["blue"], c.track["red"], c.track["blue"],
                float(eng["red"].in_wez) if eng else 0.0, float(eng["blue"].in_wez) if eng else 0.0]
        return out

    if not getattr(base.Combat, "_rv10", False):
        o_step, o_reset = base.Combat.step, base.Combat.reset

        def step(self, actions):
            r = o_step(self, actions)
            base.Combat._rows.append(row(self))
            return r

        def reset(self, ic):
            r = o_reset(self, ic)
            base.Combat._rows.clear()
            base.Combat._rows.append(row(self))
            return r

        base.Combat.step, base.Combat.reset, base.Combat._rv10 = step, reset, True
    base.Combat._rows = rows
    out, t, _ = my_h2h._play((seed, a, b, a_red, True))
    ext = lambda p: p in BY_NAME or p.startswith("team:")          # noqa: E731
    swapped = (not a_red) and ext(b) and not ext(a)
    a_is_red = a_red or swapped
    return dict(seed=seed, a=a, b=b, a_red=a_red, a_is_red=a_is_red, outcome=out, t=t,
                rows=np.asarray(rows, dtype=np.float32))


def main():
    out, procs = sys.argv[1], int(sys.argv[2])
    jobs = []
    for spec in sys.argv[3:]:
        a, b, s0, n = spec.split("|")
        jobs += [(int(s0) + i, a, b, ar) for i in range(int(n)) for ar in (True, False)]
    with mp.get_context("spawn").Pool(procs) as pool:
        res = []
        for k, r in enumerate(pool.imap_unordered(_one, jobs, chunksize=1)):
            res.append(r)
            if k % 10 == 0:
                print(k + 1, "/", len(jobs), r["a"][-28:], r["b"][-28:], r["outcome"], round(r["t"], 1), flush=True)
    np.savez_compressed(out, eps=np.array(res, dtype=object))
    print("저장", out, len(res), flush=True)


if __name__ == "__main__":
    main()
