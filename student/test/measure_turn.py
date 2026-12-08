"""선회 성능 곡선 -- 속도별로 실제로 나오는 선회율과 반경을 잰다.

    python student/test/measure_turn.py

**코너 속도를 찾는 것이 목적이다.**  선회율은 `omega = g sqrt(n^2-1) / V` 라 속도가
높을수록 떨어지고, 반경은 `R = V^2 / (g sqrt(n^2-1))` 로 커진다.  최고 속도로 도망가면
큰 원을 그리고, 그 안쪽을 상대가 파고든다.  이론값이 아니라 **이 시뮬의 F-16 과
오토파일럿이 실제로 내는 값**이 필요하다 -- 우리가 쓰는 것은 조종면이 아니라 오토파일럿
목표 델타(기수 +-30 도)이기 때문이다.

재는 방법: 고도 20,000 ft, 속도를 고정해 놓고 20 Hz 마다 기수 목표에 +30 도를 계속
더한다 (정책이 낼 수 있는 가장 빠른 선회 명령).  속도 명령은 세 가지로 나눠 본다.

    유지    속도 델타 0     -- 오토파일럿이 그 속도를 지키려 한다
    감속    -20 kt/결정     -- 속도를 버리며 도는 경우
    가속    +20 kt/결정     -- 최고 출력으로 도는 경우
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

SECONDS = 25.0
ALT_FT = 20_000.0


def run(v0_kt: float, dv_kt: float) -> dict:
    from aircombat_gym.core.aircraft import DECISION_HZ, Aircraft

    ac = Aircraft(h0_ft=ALT_FT)
    ac.reset(x=0.0, y=0.0, psi=0.0, v_kt=v0_kt)
    dt = 1.0 / DECISION_HZ
    n = int(SECONDS * DECISION_HZ)

    psi_prev = ac.state.psi
    rows = []
    for i in range(n):
        ac.step(delta_heading_deg=30.0, delta_speed_kt=dv_kt)
        s = ac.state
        d = (s.psi - psi_prev + math.pi) % (2 * math.pi) - math.pi
        psi_prev = s.psi
        rows.append((math.degrees(d) / dt, s.v, s.h_ft))

    # 앞 5 초는 오토파일럿이 뱅크를 세우는 과도구간이라 버린다.
    tail = rows[int(5.0 * DECISION_HZ):]
    rate = sum(r[0] for r in tail) / len(tail)
    v_end = tail[-1][1]
    v_mean = sum(r[1] for r in tail) / len(tail)
    radius = v_mean / math.radians(abs(rate)) if abs(rate) > 1e-6 else float("inf")
    return dict(v0=v0_kt, dv=dv_kt, rate=rate, v_end_kt=v_end / 0.514444,
                v_mean_kt=v_mean / 0.514444, radius=radius,
                alt_drop=ALT_FT - tail[-1][2])


def main() -> int:
    print(f"고도 {ALT_FT:,.0f} ft, {SECONDS:.0f} 초 연속 최대 선회 명령 (기수 +30 도/결정)")
    for dv, tag in ((0.0, "유지"), (-20.0, "감속"), (20.0, "가속")):
        print(f"\n  속도 명령 {tag} ({dv:+.0f} kt/결정)")
        print(f"    {'시작':>6}  {'평균속도':>8}  {'끝속도':>7}  {'선회율':>8}  "
              f"{'반경':>7}  {'고도손실':>8}")
        for v0 in (300, 350, 400, 450, 500, 550, 600):
            r = run(float(v0), dv)
            print(f"    {v0:>6}  {r['v_mean_kt']:>8.0f}  {r['v_end_kt']:>7.0f}  "
                  f"{r['rate']:>7.2f}/s  {r['radius']:>7.0f}m  {r['alt_drop']:>7.0f}ft")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
