"""판 초반 (18 ~ 30 초) 에 뱅크 100 도를 넘기는 조작 찾기 -- 무작위 탐색.

조작: [선행 선회 Tp] -> [반대로 감기 Tw] -> [되돌리기, 뱅크 th_sw 넘으면 반대 명령으로 밀기].
각 구간의 속도 명령, 감기 끝 뱅크, 시작 속도를 바꿔 가며 최대 뱅크를 잰다."""
import math
import multiprocessing as mp
import sys

import numpy as np

sys.path.insert(0, r"C:\aircombat-rl-private")
HZ = 20


def deg(a):
    return math.degrees(a)


def run(job):
    t0, v0, tp, tw, dv_pre, dv_wind, dv_flick, th_sw, v_hold = job
    from aircombat_gym.core.aircraft import Aircraft
    ac = Aircraft(h0_ft=20000.0)
    ac.reset(x=0.0, y=0.0, psi=0.0, v_kt=v0)
    for _ in range(int(t0 * HZ)):
        ac.step(1e-3, 20.0 if ac.state.v_kt < v_hold else -20.0, 0.0)
    for _ in range(int(tp * HZ)):
        ac.step(30.0, dv_pre, 0.0)
    for _ in range(int(round(tw * HZ))):
        ac.step(-30.0, dv_wind, 0.0)
    wound = deg(ac.state.phi)
    h0, v_at = ac.state.h_ft, ac.state.v_kt
    mx, pushed = -999.0, False
    for _ in range(50):
        phi = deg(ac.state.phi)
        pushed = pushed or phi > th_sw
        ac.step(-30.0 if pushed else 30.0, dv_flick, 0.0)
        mx = max(mx, deg(ac.state.phi))
        if mx > 125.0:
            break
    return job, wound, mx, h0, v_at


if __name__ == "__main__":
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    jobs = []
    for _ in range(n):
        t0 = float(rng.choice([16, 20, 24, 28]))
        v0 = float(rng.uniform(450, 520))                 # 판 시작 속도 범위 (405 ~ 495) 에서 가속해 온 값
        jobs.append((t0, v0, float(rng.uniform(0, 3.5)), float(rng.uniform(0.4, 2.2)), float(rng.choice([-20, 20])),
                     float(rng.choice([-20, 20])), float(rng.choice([-20, 20])), float(rng.uniform(70, 96)), float(rng.uniform(450, 600))))
    with mp.Pool(20) as p:
        res = p.map(run, jobs, chunksize=20)
    mx = np.array([r[2] for r in res])
    print(f"{n} 가지: 100 도 넘김 {np.mean(mx > 101):.1%}, 최대 {mx.max():.0f}")
    for key, idx, bins in (("t0", 0, None), ("dv_pre", 4, None), ("dv_wind", 5, None), ("dv_flick", 6, None)):
        for v in sorted({j[idx] for j, *_ in res}):
            sel = np.array([r[2] for r in res if r[0][idx] == v])
            print(f"  {key}={v:g}: 넘김 {np.mean(sel > 101):.1%} 평균 {sel.mean():.0f}")
    for key, idx, edges in (("v_hold", 8, [450, 480, 510, 540, 570, 600]), ("tp", 2, [0, 0.7, 1.4, 2.1, 2.8, 3.5]), ("tw", 3, [0.4, 0.8, 1.2, 1.6, 2.2]),
                            ("th_sw", 7, [70, 78, 84, 90, 96]), ("감은 끝 뱅크", None, [-90, -75, -60, -45, -30, 0]), ("그때 속도", None, [400, 470, 490, 510, 530, 560, 620])):
        for lo, hi in zip(edges[:-1], edges[1:]):
            if idx is None:
                vals = [(r[1] if key == "감은 끝 뱅크" else r[4]) for r in res]
            else:
                vals = [r[0][idx] for r in res]
            sel = np.array([r[2] for r, v in zip(res, vals) if lo <= v < hi])
            if len(sel):
                print(f"  {key} {lo}~{hi}: {len(sel)}개 넘김 {np.mean(sel > 101):.1%} 평균 {sel.mean():.0f}")
    top = sorted(res, key=lambda r: -r[2])[:15]
    print("위 15: t0 v0 tp tw dv_pre dv_wind dv_flick th_sw v_hold | 감은 끝 뱅크, 최대 뱅크, 감은 끝 고도, 속도")
    for j, wound, m, h, v in top:
        print("  " + " ".join(f"{x:.1f}" for x in j) + f" | {wound:.0f} {m:.0f} {h:.0f} {v:.0f}")
