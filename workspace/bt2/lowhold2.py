"""낮게 머물기 2: 강하 뒤 고도를 보고 뱅크를 조절 (위면 더 세우고, 아래면 편다).  python lowhold2.py"""
import math
import sys

sys.path.insert(0, "C:/aircombat-rl-private/student")
sys.path.insert(0, "C:/aircombat-rl-private")
sys.path.insert(0, "C:/aircombat-rl-private/student/test")


def run(job):
    tgt, kb, kd, v0 = job
    import measure_overbank as M
    import dive2
    from aircombat_gym.wvr.obs import _aircraft
    ac = M.fresh(25, v0)
    sp = lambda: 20.0 if ac.state.v_kt < v0 else -20.0          # noqa: E731
    for _ in range(40):
        ac.step(30.0, sp(), 0.0)
    d = dive2.Dive2(1.0, 118, 3.5)
    k, st = 0, "run"
    while st == "run" and k < 300:
        cmd, st = d.step(_aircraft(ac.state))
        ac.step(cmd, sp(), 0.0)
        k += 1
    if st != "done":
        return job, None
    hs, psi0 = [], ac.state.psi
    for j in range(400):
        s = ac.state
        hdot = s.vz if hasattr(s, "vz") else 0.0
        o = _aircraft(s)
        hdot = o[5] / 0.3048
        b = 78.0 + kb * (s.h_ft - tgt) / 100.0 + kd * hdot / 100.0
        b = max(0.0, min(88.0, b))
        ac.step((b + 0.6 * math.degrees(s.r)) / 20.0, sp(), 0.0)
        hs.append(ac.state.h_ft)
    seg = hs[100:]
    turned = math.degrees(ac.state.psi - psi0)
    out = []
    h_end = hs[-1]
    for j in range(80):
        ac.step(1e-3, sp(), 0.0)
        if j in (19, 39, 59, 79):
            out.append((math.degrees(ac.state.theta), ac.state.h_ft - h_end))
    return job, (min(hs) - 20000, min(seg) - 20000, max(seg) - 20000, turned / 20.0, out)


if __name__ == "__main__":
    import multiprocessing as mp
    jobs = [(t, kb, kd, 495) for t in (19300, 19450, 19600) for kb, kd in ((4, 4), (8, 8), (8, 15))]
    with mp.get_context("spawn").Pool(4) as pool:
        res = dict(pool.map(run, jobs))
    print("목표 고도 kb kd | 전체 최저 · 5 초 뒤 최저 · 최고 [ft-20000] | 선회율 [도/s] | 날개 편 뒤 1/2/3/4 초: 피치 오른 고도")
    for j in jobs:
        r = res[j]
        print(f"  {j[0]} {j[1]:2d} {j[2]:2d} | " + ("못 넘김" if r is None else f"{r[0]:+5.0f} {r[1]:+5.0f} {r[2]:+5.0f} | {r[3]:+5.1f} | " + "  ".join(f"{p:+5.1f} {h:+4.0f}" for p, h in r[4])))
