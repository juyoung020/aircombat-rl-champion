"""기준 데이터 무결성 점검 + JSBSim 적분기 식별.

    python student/gpu/verify_reference.py

세 가지를 한다.

1. **적분기 식별** -- 살아 있는 JSBSim 을 float64 로 돌려, 어떤 양이 어떤 수치적분
   공식으로 갱신되는지 잔차로 판별한다.  torch 포팅이 여기를 틀리면 궤적이
   서서히 갈라진다.
2. **재현성** -- 같은 인스턴스를 재사용했을 때와 새로 만들었을 때가 같은가.
3. **저장된 npz 요약** -- 케이스 수·길이·조기종료·NaN, 그리고 채널별 범위.

혼자 돌아간다 (기준 데이터가 없어도 1, 2 는 된다).
"""
from __future__ import annotations

import sys as _sys
try:      # Windows 콘솔이 cp949 라 한글 출력이 깨진다
    _sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
OUT = HERE.parent / "reference"
DT = 1.0 / 120.0


def _excite(b, n=1200, v0=450.0):
    """세 축을 서로 다른 주파수로 흔든다 -- 모든 적분 경로를 깨운다."""
    b.reset(0.0, 0.0, 0.0, v0)
    fdm = b._fdm
    rows = []
    props = ["velocities/pi-rad_sec", "velocities/qi-rad_sec", "velocities/ri-rad_sec",
             "accelerations/pidot-rad_sec2", "accelerations/qidot-rad_sec2",
             "accelerations/ridot-rad_sec2",
             "velocities/eci-x-fps", "velocities/eci-y-fps", "velocities/eci-z-fps",
             "accelerations/uidot-ft_sec2", "accelerations/vidot-ft_sec2",
             "accelerations/widot-ft_sec2",
             "position/eci-x-ft", "position/eci-y-ft", "position/eci-z-ft",
             "velocities/u-fps", "accelerations/udot-ft_sec2",
             "inertia/weight-lbs", "propulsion/total-fuel-lbs"]
    for k in range(n):
        t = k * DT
        b.set_controls(0.5 * math.sin(2 * t), 0.4 * math.sin(1.3 * t + 1.0),
                       0.3 * math.sin(0.7 * t), 0.7)
        fdm.run()
        rows.append([fdm[p] for p in props])
    a = np.array(rows, dtype=np.float64)
    return {p: a[:, i] for i, p in enumerate(props)}


def _schemes(y, f, dt=DT):
    """y_{k+1} 을 여러 공식으로 예측했을 때의 평균 절대 잔차."""
    return {
        "euler": float(np.abs(y[3:] - (y[2:-1] + dt * f[2:-1])).mean()),
        "trapz": float(np.abs(y[3:] - (y[2:-1] + dt * 0.5 * (f[3:] + f[2:-1]))).mean()),
        "ab2": float(np.abs(y[3:] - (y[2:-1] + dt * (1.5 * f[2:-1] - 0.5 * f[1:-2]))).mean()),
        "ab3": float(np.abs(y[3:] - (y[2:-1] + dt * (23 * f[2:-1] - 16 * f[1:-2]
                                                     + 5 * f[:-3]) / 12)).mean()),
        "step": float(np.abs(np.diff(y)).mean()),
    }


def identify_integrators() -> None:
    from aircombat_gym.core.backends.jsbsim_f16 import JSBSimF16
    b = JSBSimF16(dt_physics=DT)
    A = _excite(b)
    fdm = b._fdm
    print("=== 1. 적분기 식별 (잔차 최소 = 그 공식) ===")
    print("    simulation/integrator/*  =",
          {k: fdm[f"simulation/integrator/{k}"] for k in
           ("rate/rotational", "rate/translational",
            "position/rotational", "position/translational")},
          " (1=RectEuler 2=Trapezoid 3=AdamsBashforth2 4=AdamsBashforth3)")
    tests = [
        ("각속도 pi (관성계)", A["velocities/pi-rad_sec"], A["accelerations/pidot-rad_sec2"]),
        ("각속도 qi", A["velocities/qi-rad_sec"], A["accelerations/qidot-rad_sec2"]),
        ("ECI 속도 x", A["velocities/eci-x-fps"], None),
        ("ECI 위치 x", A["position/eci-x-ft"], A["velocities/eci-x-fps"]),
        ("동체축 u (파생값)", A["velocities/u-fps"], A["accelerations/udot-ft_sec2"]),
    ]
    for label, y, f in tests:
        if f is None:
            continue
        r = _schemes(y, f)
        best = min(("euler", "trapz", "ab2", "ab3"), key=lambda k: r[k])
        print(f"  {label:22s} step={r['step']:11.4g}  "
              + "  ".join(f"{k}={r[k]:9.2e}" for k in ("euler", "trapz", "ab2", "ab3"))
              + f"   -> {best}")
    # ECI 속도는 body 축 가속도를 회전시켜 적분하므로 성분별로는 못 맞춘다.
    # 회전은 노름을 보존하니 |Δv| 로 본다.
    V = np.stack([A[f"velocities/eci-{c}-fps"] for c in "xyz"], 1)
    F = np.stack([A[f"accelerations/{c}idot-ft_sec2"] for c in "uvw"], 1)
    dV = np.linalg.norm(np.diff(V, axis=0), axis=1)
    e_eu = np.abs(dV[2:] - DT * np.linalg.norm(F[2:-1], axis=1)).mean()
    e_ab2 = np.abs(dV[2:] - DT * np.linalg.norm(1.5 * F[2:-1] - 0.5 * F[1:-2],
                                                axis=1)).mean()
    print(f"  {'ECI 속도 |Δv|':22s} step={dV.mean():11.4g}  "
          f"euler={e_eu:9.2e}  ab2={e_ab2:9.2e}   -> "
          f"{'ab2' if e_ab2 < e_eu else 'euler'}")
    print("  주: 동체축 u,v,w 는 적분 대상이 아니라 ECI 속도를 동체축으로 돌린 파생값이다.")

    print("\n=== 2. 질량 (propulsion/refuel 확인) ===")
    w = A["inertia/weight-lbs"]
    print(f"  10 초 동안 중량 {w[0]:.0f} -> {w[-1]:.0f} lb "
          f"({(w[-1]-w[0])/10:.1f} lb/s)")


def check_determinism() -> None:
    from aircombat_gym.core.backends.jsbsim_f16 import JSBSimF16
    print("\n=== 3. 재현성 ===")
    b1 = JSBSimF16(dt_physics=DT)
    a = _excite(b1, 600)["velocities/u-fps"]
    _excite(b1, 600, v0=300.0)                 # 사이에 다른 케이스를 끼운다
    c = _excite(b1, 600)["velocities/u-fps"]
    b2 = JSBSimF16(dt_physics=DT)
    d = _excite(b2, 600)["velocities/u-fps"]
    print(f"  같은 인스턴스 재사용 : max|Δu| = {np.abs(a - c).max():.3e} fps")
    print(f"  새 인스턴스          : max|Δu| = {np.abs(a - d).max():.3e} fps")


def summarise() -> None:
    print("\n=== 4. 저장된 기준 데이터 ===")
    if not OUT.exists():
        print("  (없음 -- collect_reference.py 를 먼저 돌려라)")
        return
    tot = 0
    for p in sorted(OUT.glob("*.npz")):
        z = np.load(p, allow_pickle=True)
        if "meta" not in z.files:       # 다른 작업이 넣어 둔 파일은 건너뛴다
            print(f"  {p.name:14s} (meta 없음 -- 이 스크립트가 만든 것이 아님, 건너뜀)")
            continue
        m = json.loads(str(z["meta"]))
        d = z["data"]          # (n_ch, n_rows) 로 저장되어 있다
        mb = p.stat().st_size / 1e6
        tot += mb
        nan = int(np.isnan(d).sum())
        trunc = sum(c["truncated"] for c in m["cases"])
        print(f"  {p.name:14s} {len(m['cases']):3d} cases  {d.shape[1]:7d} rows  "
              f"{d.shape[0]:3d} ch  {mb:6.1f} MB  NaN={nan}  조기종료={trunc}")
    print(f"  합계 {tot:.1f} MB")


def main() -> int:
    identify_integrators()
    check_determinism()
    summarise()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
