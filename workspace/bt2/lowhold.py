"""v4 아이디어 1 (낮게 머물기) 혼자 날기: 강하 뒤 뱅크 b 로 20 초 돌며 고도, 그 뒤 날개 펴 4 초 기수·고도.
    python lowhold.py"""
import math
import sys

sys.path.insert(0, "C:/aircombat-rl-private/student")
sys.path.insert(0, "C:/aircombat-rl-private")
sys.path.insert(0, "C:/aircombat-rl-private/student/test")


def run(job):
    b, v0 = job
    import measure_overbank as M
    import my_bt3
    from aircombat_gym.wvr.obs import _aircraft
    ac = M.fresh(25, v0)
    sp = lambda: 20.0 if ac.state.v_kt < v0 else -20.0          # noqa: E731
    for _ in range(40):
        ac.step(30.0, sp(), 0.0)
    import dive2
    d = dive2.Dive2(1.0, 118, 3.5)
    k, st = 0, "run"
    while st == "run" and k < 300:
        cmd, st = d.step(_aircraft(ac.state))
        ac.step(cmd, sp(), 0.0)
        k += 1
    if st != "done":
        return job, None
    hs = []
    for j in range(400):                                     # 뱅크 b 유지 20 초
        r = math.degrees(ac.state.r)
        ac.step((b + 0.6 * r) / 20.0, sp(), 0.0)
        hs.append((ac.state.h_ft, math.degrees(ac.state.phi), math.degrees(ac.state.theta)))
    seg = hs[60:]                                            # 3 초 뒤부터
    hmin, hmax = min(x[0] for x in hs), max(x[0] for x in seg)
    h_end = hs[-1][0]
    bank_med = sorted(x[1] for x in seg)[len(seg) // 2]
    out = []
    for j in range(80):                                      # 날개 펴기 4 초
        ac.step(1e-3, sp(), 0.0)
        if j in (19, 39, 59, 79):
            out.append((math.degrees(ac.state.theta), ac.state.h_ft - h_end))
    return job, (hmin - 20000, hmax - 20000, h_end - 20000, bank_med, out, ac.state.v_kt)


if __name__ == "__main__":
    import multiprocessing as mp
    jobs = [(b, v) for v in (495, 505) for b in (60, 68, 72, 76, 80, 84)]
    with mp.get_context("spawn").Pool(4) as pool:
        res = dict(pool.map(run, jobs))
    print("목표 뱅크 속도 | 최저 · (3 초 뒤) 최고 · 20 초 끝 고도 [ft-20000] | 실제 뱅크 중앙 | 날개 편 뒤 1/2/3/4 초: 피치 [도] 오른 고도 [ft]")
    for j in jobs:
        r = res[j]
        if r is None:
            print(f"  {j} 못 넘김")
            continue
        print(f"  {j[0]:3d} {j[1]} | {r[0]:+5.0f} {r[1]:+5.0f} {r[2]:+5.0f} | {r[3]:5.1f} | " + "  ".join(f"{p:+5.1f} {h:+4.0f}" for p, h in r[4]))
