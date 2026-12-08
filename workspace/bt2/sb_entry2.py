"""되먹임 진입 규칙 찾기: 선회해 뱅크가 한계에 붙은 뒤 hold 초 -> 반대로 감다가 뱅크가 phi_w 에 닿으면 되돌리기 -> th_sw 넘으면 밀기.
t0 · 속도 · hold · phi_w 별 성공률 (뱅크 101 도 넘김)."""
import math
import multiprocessing as mp
import sys

import numpy as np

sys.path.insert(0, r"C:\aircombat-rl-private")
HZ = 20


def deg(a):
    return math.degrees(a)


def run(job):
    t0, v, hold, phi_w, th_sw, dv = job
    from aircombat_gym.core.aircraft import Aircraft
    ac = Aircraft(h0_ft=20000.0)
    ac.reset(x=0.0, y=0.0, psi=0.0, v_kt=v)
    for _ in range(int(t0 * HZ)):
        ac.step(1e-3, 20.0 if ac.state.v_kt < v else -20.0, 0.0)
    k = 0
    while deg(ac.state.phi) < 76.0 and k < 60:          # 선회 들어가기
        ac.step(30.0, dv, 0.0); k += 1
    for _ in range(int(hold * HZ)):
        ac.step(30.0, dv, 0.0)
    k = 0
    while deg(ac.state.phi) > phi_w and k < 60:           # 반대로 감기
        ac.step(-30.0, dv, 0.0); k += 1
    v_at, h_at = ac.state.v_kt, ac.state.h_ft
    mx, pushed = -999.0, False
    for _ in range(50):
        phi = deg(ac.state.phi)
        pushed = pushed or phi > th_sw
        ac.step(-30.0 if pushed else 30.0, dv, 0.0)
        mx = max(mx, deg(ac.state.phi))
        if mx > 125.0:
            break
    return job, mx, v_at, h_at


if __name__ == "__main__":
    jobs = [(t0, v, hold, phi_w, 85.0, dv) for t0 in (14, 18, 22, 26, 30, 40) for v in (470, 480, 490, 500, 510, 520, 530)
            for hold in (0.0, 0.4, 0.8, 1.2, 1.6, 2.0) for phi_w in (-45, -55, -62, -68, -72, -76) for dv in (20.0, -20.0)]
    with mp.Pool(20) as p:
        res = p.map(run, jobs, chunksize=20)
    ok = lambda sel: np.mean([r[1] > 101 for r in sel])
    print("전체", len(res), f"성공 {ok(res):.1%}")
    for name, idx in (("t0", 0), ("속도", 1), ("hold", 2), ("phi_w", 3), ("dv", 5)):
        print(name, {v: f"{ok([r for r in res if r[0][idx] == v]):.0%}" for v in sorted({r[0][idx] for r in res})})
    print("\nphi_w x hold 성공률 (속도 480~510, dv +20, t0 14~30):")
    for phi_w in (-45, -55, -62, -68, -72, -76):
        print(f"  phi_w {phi_w}: " + "  ".join(f"hold {h}: {ok([r for r in res if r[0][3] == phi_w and r[0][2] == h and 480 <= r[0][1] <= 510 and r[0][5] > 0 and r[0][0] <= 30]):.0%}" for h in (0.0, 0.4, 0.8, 1.2, 1.6, 2.0)))
    print("\n속도 x t0 성공률 (가장 좋은 phi_w · hold 조합에서):")
    best = max(((pw, h) for pw in (-45, -55, -62, -68, -72, -76) for h in (0.0, 0.4, 0.8, 1.2, 1.6, 2.0)),
               key=lambda c: ok([r for r in res if r[0][3] == c[0] and r[0][2] == c[1] and r[0][5] > 0]))
    print("  가장 좋은 조합 phi_w, hold =", best)
    for v in (470, 480, 490, 500, 510, 520, 530):
        print(f"  {v} kt: " + "  ".join(f"t0 {t0}: {max(r[1] for r in res if r[0][:4] == (t0, v, best[1], best[0]) and r[0][5] > 0):.0f}" for t0 in (14, 18, 22, 26, 30, 40)))
