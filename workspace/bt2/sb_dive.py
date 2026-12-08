"""강하 조작 보정: 진입 -> phi_ret 까지 넘김 -> 되돌림 -> (선회 유지 hold_turn 초) -> 날개 펴기.  바닥 고도 · 걸린 시간 · 기수 변화,
그리고 '지금 펴면 어디서 멈추나' 예측의 오차."""
import math
import multiprocessing as mp
import sys

import numpy as np

sys.path.insert(0, r"C:\aircombat-rl-private")
sys.path.insert(0, r"C:\aircombat-ab\bt2")
HZ = 20


def obs15(s):
    vh = s.v * math.cos(s.gamma)
    return [s.x, s.y, s.h, math.sin(s.track) * vh, math.cos(s.track) * vh, s.h_dot, s.nx, s.ny, s.nz, s.phi, s.theta, s.psi, s.p, s.q, s.r]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def run(job):
    t0, v, phi_ret, hold_turn, log = job
    from aircombat_gym.core.aircraft import Aircraft
    import dive
    ac = Aircraft(h0_ft=20000.0)
    ac.reset(x=0.0, y=0.0, psi=0.0, v_kt=v)
    for _ in range(int(t0 * HZ)):
        ac.step(1e-3, 20.0 if ac.state.v_kt < v else -20.0, 0.0)
    d = dive.Dive(1.0, phi_ret=phi_ret, floor_ft=0.0)
    psi0 = ac.state.psi
    k, state = 0, "run"
    while state == "run" and k < 400:
        cmd, state = d.step(obs15(ac.state))
        ac.step(cmd, 20.0, 0.0)
        k += 1
    if state == "fail":
        return job, None
    t_done = k / HZ
    for _ in range(int(hold_turn * HZ)):                  # 뱅크 한계 선회 유지 (하강률이 남는다)
        ac.step(30.0, 20.0, 0.0)
        k += 1
    s = ac.state
    pred = dive.predict_bottom(s.h_ft, s.h_dot / 0.3048, math.degrees(s.phi))
    h_lvl, hd_lvl, phi_lvl, t_lvl = s.h_ft, s.h_dot / 0.3048, math.degrees(s.phi), k / HZ
    hold = s.psi
    hmin, tmin, pmax, th_at = 1e9, 0, -99, 0
    for _ in range(8 * HZ):
        st = ac.state
        e = math.degrees(wrap(hold - st.psi))
        ac.step(max(-30.0, min(30.0, e)) or 1e-3, 20.0, 0.0)
        k += 1
        st = ac.state
        if st.h_ft < hmin:
            hmin, tmin, th_at = st.h_ft, k / HZ, math.degrees(st.theta)
        pmax = max(pmax, math.degrees(st.theta))
        if log and k % 4 == 0:
            print(f"{k / HZ:5.2f} h {st.h_ft:7.0f} hdot {st.h_dot / 0.3048:6.0f} phi {math.degrees(st.phi):6.1f} th {math.degrees(st.theta):6.1f} v {st.v_kt:4.0f} nz {st.nz:4.1f}")
    return job, dict(t_done=t_done, t_lvl=t_lvl, h_lvl=h_lvl, hd_lvl=hd_lvl, phi_lvl=phi_lvl, pred=pred, hmin=hmin, tmin=tmin,
                     dpsi=math.degrees(wrap(hold - psi0)), v=ac.state.v_kt, pmax=pmax)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "log":
        print(run((float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), True)))
        sys.exit()
    jobs = [(t0, v, pr, ht, False) for t0 in (16, 22, 28, 45) for v in (470, 480, 490) for pr in (105, 115, 125, 140, 155) for ht in (0.0, 0.5, 1.0)]
    with mp.Pool(20) as p:
        res = p.map(run, jobs, chunksize=4)
    print("t0 속도 phi_ret 선회유지 | 되돌림 끝 [s]  펼 때: 고도 하강률 뱅크 | 바닥 고도 (예측)  바닥 시각 [s]  기수 변화 [도]  끝 속도  최대 피치")
    err = []
    for (t0, v, pr, ht, _), r in res:
        if r is None:
            print(f"{t0:3d} {v} {pr} {ht} | 못 넘김")
            continue
        err.append(r["hmin"] - r["pred"])
        print(f"{t0:3d} {v} {pr:3d} {ht:.1f} | {r['t_done']:4.2f}  {r['h_lvl']:6.0f} {r['hd_lvl']:5.0f} {r['phi_lvl']:4.0f} | {r['hmin']:6.0f} ({r['pred']:6.0f}, 오차 {r['hmin'] - r['pred']:+5.0f})  {r['tmin']:4.2f}  {r['dpsi']:5.1f}  {r['v']:.0f}  {r['pmax']:.0f}")
    if err:
        err = np.array(err)
        print(f"예측 오차 (실제 - 예측): 평균 {err.mean():+.0f} 표준편차 {err.std():.0f} 범위 {err.min():+.0f} ~ {err.max():+.0f}")
