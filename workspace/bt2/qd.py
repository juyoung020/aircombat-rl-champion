"""빠른 강하 (감기 없이 뱅크를 풀었다가 바로 넘기기) 가 되는 조건: 단독 비행.
시작 상태 = s 쪽 최대 선회 2 초 (뱅크 약 78 도).  UNLOAD: 뱅크를 u 도로 (같은 쪽 +, 반대쪽 -) -> FLICK: 최대 명령 -> 85 도에서 PUSH -> phi_ret 에서 RETURN."""
import math
import multiprocessing as mp
import sys

sys.path.insert(0, r"C:\aircombat-rl-private\student")
sys.path.insert(0, r"C:\aircombat-rl-private")
sys.path.insert(0, r"C:\aircombat-rl-private\student\test")
HZ = 20


def run(job):
    t0, v0, u, phi_ret, start = job
    import measure_overbank as M
    ac = M.fresh(t0, v0)
    if start == "turn":
        for _ in range(40):
            ac.step(30.0, 20.0, 0.0)
    psi0 = ac.state.psi
    k = 0
    # UNLOAD
    while k < 40:
        phi = math.degrees(ac.state.phi)
        if abs(phi - u) < 8.0:
            break
        ac.step(u / 20.0 if abs(u) > 0.5 else 1e-3, 20.0, 0.0)
        k += 1
    k_un = k
    phase, over, pk, bmax = "FLICK", False, 0, 0.0
    while k < 400:
        phi = math.degrees(ac.state.phi)
        bmax = max(bmax, phi)
        if phase == "FLICK":
            if phi > 85.0:
                phase, pk = "PUSH", 0
                cmd = -30.0
            else:
                cmd = 30.0
                pk += 1
                if pk > 40:
                    return job, ("못 넘김", round(bmax))
        elif phase == "PUSH":
            pk += 1
            if phi > 101.0:
                over = True
            if not over and pk > 14:
                return job, ("못 넘김", round(bmax))
            if over and phi >= phi_ret:
                phase = "RETURN"
                cmd = 30.0
            else:
                cmd = -30.0
        elif phase == "RETURN":
            if phi <= 88.0:
                break
            cmd = 30.0
        ac.step(cmd, 20.0, 0.0)
        k += 1
    t_done = k / HZ
    hd = ac.state.h_dot / 0.3048
    hold, hmin, t_min = ac.state.psi, 1e9, 0.0
    for _ in range(8 * HZ):
        d = max(-30.0, min(30.0, math.degrees(M._wrap(hold - ac.state.psi))))
        ac.step(d if abs(d) > 1e-3 else 1e-3, 20.0, 0.0)
        k += 1
        if ac.state.h_ft < hmin:
            hmin, t_min = ac.state.h_ft, k / HZ
    return job, (k_un / HZ, t_done, round(hd), round(hmin - 20000.0), t_min, round(math.degrees(M._wrap(hold - psi0))), round(ac.state.v_kt))


if __name__ == "__main__":
    start = sys.argv[1] if len(sys.argv) > 1 else "turn"
    phi_ret = float(sys.argv[2]) if len(sys.argv) > 2 else 118.0
    us = (40.0, 20.0, 0.0, -20.0)
    vs = (470, 490, 510, 530, 550, 580)
    ts = (18, 22, 26, 30, 40, 60, 90)
    with mp.get_context("spawn").Pool(8) as pool:
        res = dict(pool.map(run, [(t0, v, u, phi_ret, start) for t0 in ts for v in vs for u in us]))
    print(f"시작 {start}, 되돌리는 뱅크 {phi_ret:.0f} -- 칸: 풀기 [s]/끝 [s]/바닥 [ft]/바닥 시각 [s]/기수 변화 [도]  (x = 못 넘김, 괄호 = 최대 뱅크)")
    for u in us:
        print(f"풀어 놓는 뱅크 {u:+.0f} 도")
        for t0 in ts:
            cells = []
            for v in vs:
                r = res[(t0, v, u, phi_ret, start)]
                cells.append(f"x({r[1]})".ljust(22) if r[0] == "못 넘김" else f"{r[0]:.1f}/{r[1]:.1f}/{r[3]:+d}/{r[4]:.1f}/{r[5]:d}".ljust(22))
            print(f"  경과 {t0:2d} s | " + " ".join(cells))
    print("속도 [kt]: " + " ".join(str(v) for v in vs))
