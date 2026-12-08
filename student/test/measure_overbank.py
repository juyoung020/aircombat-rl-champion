"""과뱅크 · 고도 손실 실측 -- 기수 · 속도 명령만으로 뱅크가 어디까지 넘어가고 고도가 얼마나 빠지나.

    python student/test/measure_overbank.py turn     수평 최대 선회: 90 · 180 도 도는 시간
    python student/test/measure_overbank.py rlr      우 -> 좌 -> 우 급반전: 최대 뱅크와 최저 고도
    python student/test/measure_overbank.py flick    급반전 최대 뱅크 (경과 시간 · 속도 · 감는 시간 · 속도 명령별)
    python student/test/measure_overbank.py pump     되먹임 롤 펌프: 뱅크 103 도를 넘기는 시각
    python student/test/measure_overbank.py split    스플릿-S 진입 (85 도에서 반대 명령으로 밀기): 되는 조건
    python student/test/measure_overbank.py window   강하 조작 (`my_bt2.Dive`) 이 되는 속도 창 -- 경과 시간 · 시작 뱅크별
    python student/test/measure_overbank.py depth    강하 조작의 깊이: 되돌리는 뱅크별 바닥 고도 · 걸린 시간 · 기수 변화
    python student/test/measure_overbank.py all

단독 비행이다 (교수님 `core.aircraft.Aircraft` 직접, 정책 · 상대 · 무기 없음).  한 스텝 = 한 결정 (20 Hz).
"경과 t0 초" 는 그만큼 곧게 날아 **무게를 늘린 뒤** 조작을 시작한다는 뜻이다 -- 환경이 초당 약 91 lb 씩
급유해 109 초에 1.5 배가 된다 (`docs/환경_사실.md` 6 절), 과뱅크는 무게에 크게 달려 있다.
결과 표와 읽는 법은 `docs/과뱅크와_고도_실험.md`.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

ALT_FT = 20_000.0
HZ = 20
TURN, DV = 30.0, 20.0
HOLD = 1e-3            # 기수 델타 0 은 "지난 목표 유지" 라서, 지금 기수를 잡으려면 아주 작은 값을 준다


def _deg(a: float) -> float:
    return math.degrees(a)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def fresh(t0: float, v0: float):
    """v0 [kt] 로 t0 초 곧게 난 기체 (무게가 t0 만큼 늘어난 상태)."""
    from aircombat_gym.core.aircraft import Aircraft

    ac = Aircraft(h0_ft=ALT_FT)
    ac.reset(x=0.0, y=0.0, psi=0.0, v_kt=v0)
    for _ in range(int(t0 * HZ)):
        ac.step(HOLD, DV if ac.state.v_kt < v0 else -DV, 0.0)
    return ac


# --- turn: 수평 최대 선회 ---------------------------------------------------------------------------------------------

def _turn(job):
    t0, v0 = job
    ac = fresh(t0, v0)
    last, turned, t90, t180, hmin = ac.state.psi, 0.0, None, None, 1e9
    for k in range(22 * HZ):
        ac.step(TURN, DV, 0.0)
        s = ac.state
        turned += _wrap(s.psi - last)
        last = s.psi
        hmin = min(hmin, s.h_ft)
        if t90 is None and _deg(turned) >= 90.0:
            t90 = (k + 1) / HZ
        if t180 is None and _deg(turned) >= 180.0:
            t180 = (k + 1) / HZ
    return job, t90, t180, hmin - ALT_FT, ac.state.v_kt


def turn(pool) -> None:
    print("경과 t0 [s]  속도 [kt] | 90 도 [s]  180 도 [s]  최저 고도 [ft]  22 초 뒤 속도 [kt]")
    for (t0, v0), t90, t180, dh, v in pool.map(_turn, [(t0, v0) for t0 in (5, 28, 50, 80) for v0 in (450, 500, 550)]):
        print(f"  {t0:3d}  {v0} | {t90}  {t180}  {dh:+.0f}  {v:.0f}")


# --- rlr: 우 T1 -> 좌 T2 -> 우 4 초 -> 5 초 직진 -------------------------------------------------------------------------

def _rlr(job):
    t0, v0, t1, t2 = job
    ac = fresh(t0, v0)
    hmin, bmax = 1e9, 0.0
    hold = None
    for dur, cmd in ((t1, TURN), (t2, -TURN), (4.0, TURN), (5.0, None)):
        for _ in range(int(round(dur * HZ))):
            if cmd is None:
                hold = ac.state.psi if hold is None else hold
                d = max(-TURN, min(TURN, _deg(_wrap(hold - ac.state.psi))))
                ac.step(d if abs(d) > HOLD else HOLD, 0.0, 0.0)
            else:
                ac.step(cmd, DV, 0.0)
            hmin = min(hmin, ac.state.h_ft)
            bmax = max(bmax, abs(_deg(ac.state.phi)))
    return job, hmin - ALT_FT, bmax


def rlr(pool) -> None:
    jobs = [(t0, v0, t1, t2) for t0 in (15, 25, 50, 80) for v0 in (450, 500, 550) for t1 in (1.0, 1.5, 2.0) for t2 in (0.5, 0.8, 1.2)]
    res = pool.map(_rlr, jobs)
    print("경과 t0 [s]  속도 [kt] | 9 조합 (우 1.0 · 1.5 · 2.0 초 x 좌 0.5 · 0.8 · 1.2 초) 의 최대 뱅크 범위 [도]  가장 깊은 고도 손실 [ft]")
    for t0 in (15, 25, 50, 80):
        for v0 in (450, 500, 550):
            r = [x for x in res if x[0][0] == t0 and x[0][1] == v0]
            print(f"  {t0:3d}  {v0} | {min(x[2] for x in r):.0f} ~ {max(x[2] for x in r):.0f}   {min(x[1] for x in r):+.0f}")


# --- flick: s 쪽 선회 Tp 초 -> 반대로 Tw 초 감기 -> 다시 s 쪽 (2.5 초) -----------------------------------------------------

def _flick(job):
    t0, v0, tp, tw, dv = job
    ac = fresh(t0, v0)
    for _ in range(int(tp * HZ)):
        ac.step(TURN, dv, 0.0)
    for _ in range(int(round(tw * HZ))):
        ac.step(-TURN, dv, 0.0)
    wound = _deg(ac.state.phi)
    mx = -999.0
    for _ in range(50):
        ac.step(TURN, dv, 0.0)
        mx = max(mx, _deg(ac.state.phi))
    return job, wound, mx


def flick(pool) -> None:
    jobs = [(t0, v0, tp, tw, dv) for t0 in (20, 35, 60, 90) for v0 in (420, 470, 500, 540)
            for tp in (0.0, 3.0) for tw in (0.7, 1.0, 1.3, 1.6, 2.0) for dv in (DV, -DV)]
    res = pool.map(_flick, jobs)
    for label, idx in (("경과 t0 [s]", 0), ("속도 [kt]", 1), ("먼저 같은 쪽 선회 [s]", 2), ("반대로 감는 시간 [s]", 3), ("속도 명령 [kt]", 4)):
        print(f"{label} | 판 수  최대 뱅크 평균  최고  103 도 넘긴 수")
        for key in sorted({j[idx] for j, _, _ in res}):
            v = [mx for j, _, mx in res if j[idx] == key]
            print(f"  {key} | {len(v)}  {sum(v) / len(v):.0f}  {max(v):.0f}  {sum(x >= 103.0 for x in v)}")
    print("가장 크게 넘어간 12 가지: t0 · 속도 · 선행 선회 · 감기 · 속도 명령 | 감은 끝 뱅크 -> 최대 뱅크")
    for (t0, v0, tp, tw, dv), wound, mx in sorted(res, key=lambda r: -r[2])[:12]:
        print(f"  {t0:3d}  {v0}  {tp}  {tw}  {dv:+.0f} | {wound:.0f} -> {mx:.1f}")


# --- pump: 명령 쪽 뱅크가 문턱을 넘을 때마다 명령을 뒤집는다 -------------------------------------------------------------

def _pump(job):
    t0, v0, th = job
    ac = fresh(t0, v0)
    side, t_over, mx, hmin = 1.0, None, 0.0, 1e9
    for k in range(12 * HZ):
        if _deg(ac.state.phi) * side > th:
            side = -side
        ac.step(TURN * side, DV, 0.0)
        a = abs(_deg(ac.state.phi))
        mx = max(mx, a)
        hmin = min(hmin, ac.state.h_ft)
        if a > 103.0:
            t_over = (k + 1) / HZ
            break
    return job, t_over, mx, hmin - ALT_FT


def pump(pool) -> None:
    jobs = [(t0, v0, th) for t0 in (12, 20, 30, 50) for v0 in (450, 500, 550) for th in (30, 45, 55, 65, 75)]
    print("경과 t0 [s]  속도 [kt]  문턱 [도] | 103 도 넘긴 시각 [s] (None = 12 초 안에 못 넘김)  최대 뱅크 [도]  그때까지 고도 [ft]")
    for (t0, v0, th), t_over, mx, dh in pool.map(_pump, jobs):
        print(f"  {t0:3d}  {v0}  {th} | {t_over}  {mx:.0f}  {dh:+.0f}")


# --- split: 반대로 -70 도까지 감기 -> 되돌려 +85 도 -> 거기서부터 반대 명령으로 밀기 ----------------------------------------

def _split(job):
    t0, v0, pre = job
    ac = fresh(t0, v0)
    for _ in range(int(pre * HZ)):
        ac.step(TURN, DV, 0.0)
    for _ in range(30):                                   # 감기
        ac.step(-TURN, DV, 0.0)
        if _deg(ac.state.phi) < -70.0:
            break
    mx, pushed = -999.0, False
    for _ in range(40):                                   # 되돌리기, 85 도를 넘으면 반대 명령
        phi = _deg(ac.state.phi)
        pushed = pushed or phi > 85.0
        ac.step(-TURN if pushed else TURN, DV, 0.0)
        mx = max(mx, _deg(ac.state.phi))
        if mx > 120.0:
            break
    return job, mx


def split(pool) -> None:
    jobs = [(t0, v0, pre) for t0 in (10, 18, 25, 40, 70, 95) for v0 in (450, 500, 550) for pre in (0.0, 2.0)]
    print("경과 t0 [s]  속도 [kt]  선행 선회 [s] | 최대 뱅크 [도]  (120 = 넘어감)")
    for (t0, v0, pre), mx in pool.map(_split, jobs):
        print(f"  {t0:3d}  {v0}  {pre} | {min(mx, 120.0):.0f}{'  넘어감' if mx > 101.0 else ''}")


# --- window · depth: 봇이 쓰는 강하 조작 (`my_bt2.Dive`) ------------------------------------------------------------------

def _dive_until_done(ac, phi_ret: float):
    """`Dive` 를 끝날 때까지 돌린다.  (상태, 걸린 스텝)"""
    from aircombat_gym.wvr.obs import _aircraft
    from my_bt2 import Dive

    d = Dive(1.0, phi_ret, 0.0)
    state, k = "run", 0
    while state == "run" and k < 400:
        cmd, state = d.step(_aircraft(ac.state))
        ac.step(cmd, DV, 0.0)
        k += 1
    return state, k


def _window(job):
    t0, v0, pre_bank = job
    ac = fresh(t0, v0)
    if pre_bank:                                          # 접근 중에 이미 그만큼 기울어 돌던 상태
        for _ in range(30):
            ac.step(pre_bank / 20.0, DV if ac.state.v_kt < v0 else -DV, 0.0)
    return job, _dive_until_done(ac, 118.0)[0]


def window(pool) -> None:
    speeds = list(range(455, 506, 5))
    times = (8, 10, 12, 14, 16, 18, 20, 24, 30)
    for pre in (0.0, 40.0, -40.0):
        res = dict(pool.map(_window, [(t0, v, pre) for t0 in times for v in speeds]))
        print(f"시작 뱅크 {pre:+.0f} 도 (+ = 넘기는 쪽) -- 속도 [kt]: " + " ".join(str(v) for v in speeds) + "   (O = 넘어감)")
        for t0 in times:
            print(f"  경과 {t0:2d} s: " + "   ".join("O" if res[(t0, v, pre)] == "done" else "." for v in speeds))


def _depth(job):
    t0, v0, phi_ret = job
    ac = fresh(t0, v0)
    psi0 = ac.state.psi
    state, k = _dive_until_done(ac, phi_ret)
    if state != "done":
        return job, None
    t_done, hd = k / HZ, ac.state.h_dot / 0.3048
    hold, hmin, t_min, pitch = ac.state.psi, 1e9, 0.0, -99.0
    for _ in range(8 * HZ):                                # 날개를 펴고 그 기수를 붙든다 -- 오토파일럿이 당겨 올린다
        d = max(-TURN, min(TURN, _deg(_wrap(hold - ac.state.psi))))
        ac.step(d if abs(d) > HOLD else HOLD, DV, 0.0)
        k += 1
        if ac.state.h_ft < hmin:
            hmin, t_min = ac.state.h_ft, k / HZ
        pitch = max(pitch, _deg(ac.state.theta))
    return job, (t_done, hd, hmin - ALT_FT, t_min, _deg(_wrap(hold - psi0)), pitch)


def depth(pool) -> None:
    jobs = [(t0, v0, pr) for t0 in (16, 22, 28, 45) for v0 in (470, 480, 490) for pr in (105, 115, 120, 125, 140)]
    print("경과 t0 [s]  속도 [kt]  되돌리는 뱅크 [도] | 되돌림 끝 [s]  그때 하강률 [ft/s]  바닥 [ft]  바닥 시각 [s]  기수 변화 [도]  올라올 때 최대 피치 [도]")
    for (t0, v0, pr), r in pool.map(_depth, jobs):
        print(f"  {t0:3d}  {v0}  {pr} | " + ("못 넘김" if r is None else f"{r[0]:.2f}  {r[1]:+.0f}  {r[2]:+.0f}  {r[3]:.2f}  {r[4]:.0f}  {r[5]:.0f}"))


MODES = dict(turn=turn, rlr=rlr, flick=flick, pump=pump, split=split, window=window, depth=depth)

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which != "all" and which not in MODES:
        raise SystemExit(__doc__)
    with mp.Pool(12) as p:
        for name, fn in MODES.items():
            if which in ("all", name):
                print(f"== {name}")
                fn(p)
